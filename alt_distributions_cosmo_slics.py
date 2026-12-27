"""Compare candidate magnitude-shift PDFs with the COSMO-SLICS histograms, fitted and predicted.

Every model describes x = -delta_mu. Bounded models put their lower endpoint at x = -D; the empty beam
gives D = E = 5 log10(1 + K). Each model is scored in up to four forms:

    free       all parameters fitted, including the endpoint (the GEV here is the usual free GEV);
    endpoint   endpoint fixed at the empty beam, the other parameters fitted;
    moments    endpoint, zero mean and first-order variance imposed, remaining parameters fitted
               (only the magnitude Levy has a parameter left over);
    predicted  nothing fitted: every parameter comes from K, Var(kappa) and the empty beam.

Scores use the saved quantile bins of the GEV fits (both infinite tail bins included), the binned
Hellinger distance (which every fit minimises) and Pearson chi-squared. Run on the cluster with
    sbatch alt_distributions_cosmo_slics.sh
or from alt_distributions-COSMO_SLICS.ipynb. Results are cached in SETTINGS['output_dir'].
"""

################################################ Imports ################################################

import csv
import json
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, least_squares
from scipy.special import gammainc, gammaincc, gammaln, kve, log_ndtr
from scipy.stats import genextreme, geninvgauss

from fit_cosmo_slics import binned_scores, first_order_std, gev_cdf, gev_mean_factor, gev_variance_factor, output_name
from fit_cosmo_slics_old import best_fit
from gev_shape_transfer import _zero_mean_from_distance, zero_mean_parameters

################################################ Settings ###############################################

# Edit these defaults before running the script or submitting the Slurm job.
SETTINGS = dict(
    models=('gev', 'shifted_gamma', 'shifted_lognormal', 'kappa_lognormal',
            'transformed_lognormal', 'levy', 'magnification_levy', 'gig'),
    forms=('free', 'endpoint', 'moments', 'predicted'),
    # Tail rate lambda for the transformed lognormal and predicted GIG (GIG also has a power-law factor):
    # 4 ln10/5 = 1.842 (source-plane point sources), 2 ln10/5 = 0.921 (image plane), ln10/5 = 0.461 (shear-free).
    tail_rate=4 * np.log(10) / 5,
    min_z=0.3,
    realisations=None,  # None for every cosmology in the saved histograms, or e.g. ('fid', '00').
    processes=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)),
    data_dir=Path('Data', 'COSMO-SLICS'),
    output_dir=Path('Data', 'COSMO-SLICS', 'alternative_distributions'),
)

forms = ('free', 'endpoint', 'moments', 'predicted')
labels = dict(gev='GEV', shifted_gamma='Shifted gamma', shifted_lognormal='Shifted lognormal',
              kappa_lognormal='Reduced-convergence lognormal', transformed_lognormal='Transformed lognormal',
              levy='Generalised Levy', magnification_levy='Magnification Levy (n=3)',
              gig='Generalised inverse Gaussian')
# Settings that change the scores; the cache is reused only if these match.
result_keys = ('models', 'forms', 'tail_rate', 'min_z', 'realisations', 'data_dir')
row_names = ('realisation', 'redshift_index', 'z', 'E', 's', 'K', 'v_eta', 'model', 'form', 'n_fit', 'status',
             'H', 'chi2', 'dof', 'chi2_dof', 'D_bin', 'lower', 'endpoint_offset', 'mean', 'sd', 'sd_ratio',
             'at_bound', 'n_solutions', 'params')
LN10 = np.log(10)

################################################ Helpers ################################################


def _ratio_ndtr(a, b):
    """Phi(a) / Phi(b), stable when both are tiny."""
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        return np.exp(log_ndtr(a) - log_ndtr(b))


def _histogram_stats(edges, counts):
    """Interpolated quantile function of the binned sample."""
    cumulative = np.cumsum(counts)[:-1] / counts.sum()
    return lambda p: float(np.interp(p, cumulative, edges[1:-1]))


def _levy_from_moments(mean_N, sd, m):
    """(a, n) of the Levy in N = x + D with the given mean and standard deviation for fixed m (needs n > 3)."""
    target = np.log1p((sd / mean_N)**2)

    def residual(t):
        n = 3 + np.exp(t)
        return gammaln((n - 3) / m) + gammaln((n - 1) / m) - 2 * gammaln((n - 2) / m) - target

    n = 3 + np.exp(brentq(residual, -30, 15, xtol=1e-14))
    return mean_N * np.exp(gammaln((n - 1) / m) - gammaln((n - 2) / m)), n


################################################ Models #################################################


class Model:
    """A distribution in x with parameters p; bounded models use p[0] = D (lower endpoint -D)."""
    names = ()
    transforms = ()  # Per parameter: 'log', 'lin', 'log-1' (log(p - 1)), or 's'-suffixed (in units of s).
    has_moments_form = False

    def __init__(self, key, settings):
        self.key, self.label, self.settings = key, labels[key], settings

    def cdf(self, x, p):
        x = np.asarray(x, dtype=float)
        N = x + p[0]
        out = np.zeros_like(N)
        positive = N > 0
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            out[positive] = self._cdf_N(N[positive], p)
        return out

    def lower(self, p):
        return -p[0]

    def from_moments(self, D, mean, sd):
        raise NotImplementedError

    def predict(self, plane):
        return self.from_moments(plane['E'], 0., plane['s']), 1

    def extra_starts(self, D, mean, sd):
        return []

    def encode(self, p, s):
        theta = []
        for value, kind in zip(p, self.transforms):
            value = value / s if kind.endswith('s') else value
            theta.append(np.log(value - 1) if kind.startswith('log-1') else
                         np.log(value) if kind.startswith('log') else value)
        return np.array(theta)

    def decode(self, theta, s):
        p = []
        for value, kind in zip(theta, self.transforms):
            value = (1 + np.exp(value) if kind.startswith('log-1') else
                     np.exp(value) if kind.startswith('log') else value)
            p.append(value * s if kind.endswith('s') else value)
        return np.array(p)

    def moments(self, p):
        """Mean and variance of x by integrating the survival function of N = x + D."""
        D = p[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', IntegrationWarning)
            try:
                def survival(N):
                    return self.sf(np.array([N - D]), p)[0]

                def integral(f, power):
                    tolerance = dict(epsabs=1e-13 * D**power, epsrel=1e-10, limit=400)
                    return (quad(f, 0, 8 * D, points=D * np.array([0.25, 0.5, 1, 2, 4]), **tolerance)[0]
                            + quad(f, 8 * D, np.inf, **tolerance)[0])

                m1 = integral(survival, 1)
                m2 = 2 * integral(lambda N: N * survival(N), 2)
            except (ValueError, ZeroDivisionError):
                return np.nan, np.nan
        # Round-off in the negligible far tail is harmless; divergence or non-convergence is not.
        if any(word in str(w.message) for w in caught for word in ('diverg', 'subdivisions', 'bad integrand')):
            return np.nan, np.nan
        return m1 - D, m2 - m1**2

    def sf(self, x, p):
        return 1 - self.cdf(x, p)

    def pdf(self, x, p):
        """Numerical density, for plotting only."""
        h = 1e-5
        return np.maximum(self.cdf(x + h, p) - self.cdf(x - h, p), 0) / (2 * h)


class GEV(Model):
    names = ('nu', 'sigma', 'xi')
    transforms = ('lins', 'logs', 'lin')

    def cdf(self, x, p):
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            return gev_cdf(np.asarray(x, dtype=float), *p)

    def lower(self, p):
        nu, sigma, xi = p
        return nu - sigma / xi if xi > 0 else -np.inf

    def from_moments(self, D, mean, sd):
        nu, sigma, xi = _zero_mean_from_distance([D + mean], [sd])[0]
        return np.array([nu + mean, sigma, xi])

    def predict(self, plane):
        return zero_mean_parameters([plane['K']], [plane['K']**2 * plane['v_eta']])[0], 1

    def moments(self, p):
        nu, sigma, xi = p
        return nu + sigma * float(gev_mean_factor(xi)), sigma**2 * float(gev_variance_factor(xi))

    def pdf(self, x, p):
        nu, sigma, xi = p
        return genextreme.pdf(x, -xi, loc=nu, scale=sigma)


class ShiftedGamma(Model):
    names = ('D', 'k', 'theta')
    transforms = ('log', 'log', 'log')

    def _cdf_N(self, N, p):
        return gammainc(p[1], N / p[2])

    def from_moments(self, D, mean, sd):
        mean_N = D + mean
        return np.array([D, mean_N**2 / sd**2, sd**2 / mean_N])


class ShiftedLognormal(Model):
    names = ('D', 'mu', 'w')
    transforms = ('log', 'lin', 'log')

    def _cdf_N(self, N, p):
        return _ratio_ndtr((np.log(N) - p[1]) / p[2], np.inf)

    def from_moments(self, D, mean, sd):
        mean_N = D + mean
        w2 = np.log1p((sd / mean_N)**2)
        return np.array([D, np.log(mean_N) - w2 / 2, np.sqrt(w2)])


class KappaLognormal(Model):
    """ln(1 + kappa/K') ~ Normal(m, w^2), truncated at kappa < 1, mapped by x = -5 log10(1 - kappa)."""
    names = ('D', 'm', 'w')
    transforms = ('log', 'lin', 'log')

    def _cdf_N(self, N, p):
        D, m, w = p
        K = np.expm1(D * LN10 / 5)
        kappa = -np.expm1(-(N - D) * LN10 / 5)
        return _ratio_ndtr((np.log1p(kappa / K) - m) / w, (np.log1p(1 / K) - m) / w)

    def from_moments(self, D, mean, sd):
        K = np.expm1(D * LN10 / 5)
        w2 = np.log1p((sd * LN10 / 5 / K)**2)
        return np.array([D, -w2 / 2, np.sqrt(w2)])

    def predict(self, plane):
        w2 = np.log1p(plane['v_eta'])
        return np.array([plane['E'], -w2 / 2, np.sqrt(w2)]), 1


class TransformedLognormal(Model):
    """u = 1 - exp(-lambda N), ln u ~ Normal(m, w^2) truncated at u < 1; the bright tail falls as exp(-lambda x)."""
    names = ('D', 'm', 'w')
    transforms = ('log', 'lin', 'log')

    def _cdf_N(self, N, p):
        D, m, w = p
        log_u = np.log(-np.expm1(-self.settings['tail_rate'] * N))
        return _ratio_ndtr((log_u - m) / w, -m / w)

    def from_moments(self, D, mean, sd):
        # Small-lambda N limit: a shifted lognormal with ln u = ln N + ln lambda.
        p = ShiftedLognormal.from_moments(self, D, mean, sd)
        return np.array([D, p[1] + np.log(self.settings['tail_rate']), p[2]])

    def predict(self, plane):
        D, s = plane['E'], plane['s']

        def residual(t):
            mean, var = self.moments((D, t[0], np.exp(t[1])))
            if not (np.isfinite(mean) and np.isfinite(var) and var > 0):
                return np.array([1e3, 1e3])
            return np.array([mean / s, 0.5 * np.log(var / s**2)])

        start = self.from_moments(D, 0., s)
        fit = least_squares(residual, [start[1], np.log(start[2])], xtol=1e-13, ftol=1e-13, gtol=1e-13)
        if not fit.success or np.max(np.abs(fit.fun)) > 1e-6:
            raise RuntimeError('No zero-mean, first-order-variance solution')
        return np.array([D, fit.x[0], np.exp(fit.x[1])]), 1


class Levy(Model):
    """Generalised Levy in N = x + D: CDF Q((n-1)/m, (a/N)^m), i.e. Q((n-1)/m, x0^2 / (2 N^m)) with a^m = x0^2/2."""
    names = ('D', 'a', 'n', 'm')
    transforms = ('log', 'log', 'log-1', 'log')
    has_moments_form = True

    def _cdf_N(self, N, p):
        D, a, n, m = p
        return gammaincc((n - 1) / m, np.exp(m * (np.log(a) - np.log(N))))

    def sf(self, x, p):
        D, a, n, m = p
        N = np.asarray(x, dtype=float) + D
        out = np.ones_like(N)
        positive = N > 0
        with np.errstate(over='ignore', under='ignore', divide='ignore'):
            out[positive] = gammainc((n - 1) / m, np.exp(m * (np.log(a) - np.log(N[positive]))))
        return out

    def from_moments(self, D, mean, sd, m=1.):
        mean_N = D + mean
        if m == 1:
            alpha = 2 + (mean_N / sd)**2  # Inverse gamma: alpha = n - 1, scale a.
            return np.array([D, mean_N * (alpha - 1), alpha + 1, 1.])
        a, n = _levy_from_moments(mean_N, sd, m)
        return np.array([D, a, n, m])

    def extra_starts(self, D, mean, sd):
        return [self.from_moments(D, mean, sd, m) for m in (0.5, 2.)]

    def moments(self, p):
        D, a, n, m = p
        if n <= 3:
            return (np.nan if n <= 2 else a * np.exp(gammaln((n - 2) / m) - gammaln((n - 1) / m)) - D), np.inf
        log_mean = np.log(a) + gammaln((n - 2) / m) - gammaln((n - 1) / m)
        ratio = np.expm1(gammaln((n - 3) / m) + gammaln((n - 1) / m) - 2 * gammaln((n - 2) / m))
        return np.exp(log_mean) - D, np.exp(2 * log_mean) * ratio


class GeneralisedInverseGaussian(Model):
    """N=x+D has density proportional to N**(p-1) exp(-(a/N+b*N)/2).

    Parameters are D, p, omega=sqrt(a*b), and scale=sqrt(a/b), matching
    scipy.stats.geninvgauss. Its exponential tail rate is omega/(2*scale).
    """
    names = ('D', 'p', 'omega', 'scale')
    transforms = ('log', 'lin', 'log', 'log')

    def _cdf_N(self, N, p):
        return geninvgauss.cdf(N, p[1], p[2], scale=p[3])

    def sf(self, x, p):
        N = np.asarray(x, dtype=float) + p[0]
        out = np.ones_like(N)
        positive = N > 0
        out[positive] = geninvgauss.sf(N[positive], p[1], p[2], scale=p[3])
        return out

    def pdf(self, x, p):
        return geninvgauss.pdf(np.asarray(x) + p[0], p[1], p[2], scale=p[3])

    def moments(self, p):
        D, shape, omega, scale = p
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            k = kve(np.array([shape, shape + 1, shape + 2]), omega)
            log_ratio = np.log(k[1:]) - np.log(k[0])
            mean_N = scale * np.exp(log_ratio[0])
            var = mean_N**2 * np.expm1(log_ratio[1] - 2 * log_ratio[0])
        return mean_N - D, var

    def from_moments(self, D, mean, sd):
        # An inverse Gaussian start: shape -1/2, a=mean_N**3/sd**2,
        # b=mean_N/sd**2. It matches the desired mean and variance.
        mu = D + mean
        omega = (mu / sd)**2
        return np.array([D, -0.5, omega, mu])

    def predict(self, plane):
        D, sd, rate = plane['E'], plane['s'], self.settings['tail_rate']
        if not (D > 0 and sd > 0 and rate > 0):
            raise ValueError('GIG prediction requires positive endpoint, standard deviation and tail rate')

        def parameters(t):
            # a = D*exp(t[1]), b = 2*rate; scale=sqrt(a/b).
            a = D * np.exp(t[1])
            return np.array([D, t[0], np.sqrt(a * 2 * rate), np.sqrt(a / (2 * rate))])

        def residual(t):
            mean, variance = self.moments(parameters(t))
            if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 0 or mean + D <= 0:
                return np.array([1e3, 1e3])
            return np.array([np.log((mean + D) / D), np.log(variance / sd**2)])

        start_a = np.clip(np.log((D / sd)**2), -9, 9)
        starts = [(-0.5, start_a), (-min(2 + (D / sd)**2, 180), start_a), (2., start_a)]
        solutions = []
        for start in starts:
            fit = least_squares(residual, start, bounds=([-200., -10.], [200., 10.]), max_nfev=300,
                                xtol=1e-11, ftol=1e-11, gtol=1e-11)
            if fit.success and np.max(np.abs(fit.fun)) < 1e-6 and not fit.active_mask.any():
                if not any(np.linalg.norm(fit.x - other) < 1e-4 for other in solutions):
                    solutions.append(fit.x)
        if not solutions:
            raise RuntimeError('No GIG moment solution found within the numerical search bounds')
        return parameters(solutions[0]), len(solutions)


class MagnificationLevy(Model):
    """Levy with n = 3 in Y = A - A_min, A = 10^(0.4 x), A_min = 10^(-0.4 D) = (1 + K')^-2."""
    names = ('D', 'a', 'm')
    transforms = ('log', 'log', 'log')

    def _cdf_N(self, N, p):
        D, a, m = p
        return gammaincc(2 / m, self._z(N, p))

    def _z(self, N, p):
        D, a, m = p
        Y = 10**(0.4 * (N - D)) - 10**(-0.4 * D)
        return np.exp(m * (np.log(a) - np.log(Y)))

    def sf(self, x, p):
        N = np.asarray(x, dtype=float) + p[0]
        out = np.ones_like(N)
        positive = N > 0
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            out[positive] = gammainc(2 / p[2], self._z(N[positive], p))
        return out

    def unit_mean_scale(self, D, m):
        return -np.expm1(-0.4 * LN10 * D) * np.exp(gammaln(2 / m) - gammaln(1 / m))

    def from_moments(self, D, mean, sd):
        return np.array([D, self.unit_mean_scale(D, 1.), 1.])

    def extra_starts(self, D, mean, sd):
        return [np.array([D, self.unit_mean_scale(D, m), m]) for m in (0.5, 2.)]

    def predict(self, plane):
        """Unit mean magnification fixes a; solve Var(x) = s^2 for m, reporting how many roots the scan finds."""
        D, target = plane['E'], 2 * np.log(plane['s'])

        def residual(log_m):
            m = np.exp(log_m)
            return np.log(self.moments((D, self.unit_mean_scale(D, m), m))[1]) - target

        grid = np.linspace(np.log(0.05), np.log(50), 41)
        values = np.array([residual(t) for t in grid])
        roots = [brentq(residual, a, b, xtol=1e-12) for a, b, fa, fb in
                 zip(grid[:-1], grid[1:], values[:-1], values[1:]) if np.isfinite([fa, fb]).all() and fa * fb < 0]
        if not roots:
            floor = np.exp(0.5 * (np.nanmin(values) + target))
            raise RuntimeError(f'No m gives the first-order variance with unit mean magnification '
                               f'(smallest sd {floor:.3g} vs s = {plane["s"]:.3g})')
        m = np.exp(roots[0])
        return np.array([D, self.unit_mean_scale(D, m), m]), len(roots)


model_classes = dict(gev=GEV, shifted_gamma=ShiftedGamma, shifted_lognormal=ShiftedLognormal,
                     kappa_lognormal=KappaLognormal, transformed_lognormal=TransformedLognormal,
                     levy=Levy, magnification_levy=MagnificationLevy, gig=GeneralisedInverseGaussian)


def make_models(settings=SETTINGS):
    unknown = set(settings['models']) - set(model_classes)
    if unknown:
        raise ValueError(f'Unknown models {sorted(unknown)}; choose from {list(model_classes)}')
    if not np.isfinite(settings['tail_rate']) or settings['tail_rate'] <= 0:
        raise ValueError('tail_rate must be positive')
    return {key: model_classes[key](key, settings) for key in settings['models']}


################################################ Fitting ################################################


def _fit(model, plane, form):
    """Least-squares Hellinger fit; returns (parameters, number fitted, at a bound, solution count)."""
    edges, counts, E, s = plane['edges'], plane['counts'], plane['E'], plane['s']
    observed = np.sqrt(counts / counts.sum())
    quantile = _histogram_stats(edges, counts)
    sd_data = (quantile(0.8413) - quantile(0.1587)) / 2
    moment_starts = [(E, 0., s), (E, 0., sd_data)]
    if form == 'free':
        moment_starts += [(0.7 * E, 0., sd_data), (1.4 * E, 0., sd_data)]
    full_starts = []
    for D, mean, sd in moment_starts:
        for make in (lambda: [model.from_moments(D, mean, sd)], lambda: model.extra_starts(D, mean, sd)):
            try:
                full_starts.extend(make())
            except (ValueError, RuntimeError, FloatingPointError):
                pass
    if isinstance(model, GEV) and form == 'free':
        q25, q50, q75 = (quantile(p) for p in (0.25, 0.5, 0.75))
        for xi in (0., -0.2, 0.2):
            a, median, b = genextreme.ppf([0.25, 0.5, 0.75], -xi)
            scale = (q75 - q25) / (b - a)
            full_starts.append(np.array([q50 - median * scale, scale, xi]))

    def residual_from_cdf(cdf):
        probability = np.diff(cdf)
        if not np.isfinite(probability).all():
            return np.ones_like(observed)
        return np.sqrt(np.maximum(probability, 0)) - observed

    if form == 'moments':
        if not isinstance(model, Levy):
            raise ValueError('Only the magnitude Levy has a moments form')

        def params(theta):
            return model.from_moments(E, 0., s, np.exp(theta[0]))
        starts = [[np.log(m)] for m in (0.5, 1., 2.)]
        bounds = ([np.log(0.02)], [np.log(50.)])
    elif isinstance(model, GEV) and form == 'endpoint':
        def params(theta):
            sigma, xi = s * np.exp(theta[0]), np.exp(theta[1])
            return np.array([-E + sigma / xi, sigma, xi])
        starts = [[np.log(p[1] / s), np.log(p[2])] for p in full_starts if p[2] > 0]
        bounds = ([-25, -25], [25, 25])
    else:
        if form == 'endpoint':
            def params(theta):
                return model.decode(np.r_[np.log(E), theta], s)
            starts = [model.encode(p, s)[1:] for p in full_starts]
        else:
            def params(theta):
                return model.decode(theta, s)
            starts = [model.encode(p, s) for p in full_starts]
        size = len(starts[0])
        low = np.array([-np.inf if kind.startswith('lin') else -25. for kind in model.transforms])[-size:]
        bounds = (low, -low)
        if form == 'free' and not isinstance(model, GEV):  # Keep the endpoint within 1/20 to 20 empty beams.
            bounds[0][0], bounds[1][0] = np.log(E / 20), np.log(20 * E)
        if isinstance(model, GeneralisedInverseGaussian):
            # Keep the Bessel functions and numerical CDF in their practical range.
            bounds[0][-3:], bounds[1][-3:] = [-200., -9., -15.], [200., 8., 10.]

    starts = [np.clip(t, np.array(bounds[0]) + 1e-9, np.array(bounds[1]) - 1e-9)
              for t in starts if np.isfinite(t).all()]
    if not starts:
        raise RuntimeError('No valid starting point')
    fit = best_fit(lambda theta: residual_from_cdf(model.cdf(edges, params(theta))), starts, bounds)
    return params(fit.x), len(fit.x), bool(fit.active_mask.any()), 1


def score_plane(plane, settings=SETTINGS):
    """All requested model and form scores for one source plane."""
    models = make_models(settings)
    rows = []
    base = {key: plane[key] for key in ('realisation', 'redshift_index', 'z', 'E', 's', 'K', 'v_eta')}
    for key, model in models.items():
        for form in settings['forms']:
            if form == 'moments' and not model.has_moments_form:
                continue
            row = dict(base, model=key, form=form, status='ok', n_fit=0, at_bound=False, n_solutions=1)
            try:
                if form == 'predicted':
                    p, row['n_solutions'] = model.predict(plane)
                else:
                    p, row['n_fit'], row['at_bound'], row['n_solutions'] = _fit(model, plane, form)
                p = np.asarray(p, dtype=float)
                if not np.isfinite(p).all():
                    raise RuntimeError('Non-finite parameters')
                cdf = model.cdf(plane['edges'], p)
                if (not np.isfinite(cdf).all() or np.any(np.diff(cdf) < -1e-8)
                        or np.any(cdf < -1e-8) or np.any(cdf > 1 + 1e-8)
                        or not np.isclose(cdf[0], 0, atol=1e-8) or not np.isclose(cdf[-1], 1, atol=1e-8)):
                    raise RuntimeError('Invalid model CDF at histogram edges')
                H, chi2 = binned_scores(plane['counts'], cdf)
            except (ValueError, RuntimeError, FloatingPointError, ZeroDivisionError) as error:
                row.update(status=f'failed: {error}'.replace('\n', ' '), params='[]')
                rows.append(row)
                continue
            dof = len(plane['counts']) - 1 - row['n_fit']
            mean, var = model.moments(p)
            lower = model.lower(p)
            row.update(H=H, chi2=chi2, dof=dof, chi2_dof=chi2 / dof if dof > 0 else np.nan,
                       D_bin=np.max(np.abs(np.cumsum(plane['counts']) / plane['counts'].sum() - cdf[1:])),
                       lower=lower, endpoint_offset=lower + plane['E'], mean=mean,
                       sd=np.sqrt(var) if var >= 0 else np.nan,
                       sd_ratio=np.sqrt(var) / plane['s'] if var >= 0 else np.nan, params=json.dumps(p.tolist()))
            rows.append(row)
    return rows


def _score_job(job):
    return score_plane(*job)


################################################ Data ###################################################


def _read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing')
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def load_planes(settings=SETTINGS):
    """Saved free-GEV histograms with the transfer-study K and Var(kappa)/K^2 for each selected plane."""
    data_dir = Path(settings['data_dir'])
    fit_dir = data_dir / output_name
    fits = {(r['realisation'], int(r['redshift_index'])): r for r in _read_csv(fit_dir / 'fit_parameters.csv')}
    theory = {(r['realisation'], int(r['redshift_index'])): r
              for r in _read_csv(data_dir / 'transfer_study_source_z' / 'training_summary.csv')}
    if fits.keys() != theory.keys():
        raise ValueError('Free fits and transfer summary cover different source planes')
    bins = {}
    for r in _read_csv(fit_dir / 'histograms.csv'):
        bins.setdefault((r['realisation'], int(r['redshift_index'])), []).append(
            (float(r['x_left']), float(r['x_right']), float(r['count'])))
    if bins.keys() != fits.keys():
        raise ValueError('Saved histograms and free fits cover different planes')
    wanted = settings['realisations']
    if wanted is not None:
        missing = set(wanted) - {key[0] for key in fits}
        if missing:
            raise ValueError(f'Unknown realisations {sorted(missing)}')
    planes = []
    for key in sorted(fits):
        fit, row = fits[key], theory[key]
        z = float(fit['redshift'])
        if z < settings['min_z'] or (wanted is not None and key[0] not in wanted):
            continue
        if not np.isclose(z, float(row['redshift']), rtol=1e-10, atol=1e-12):
            raise ValueError(f'{key}: free fits and transfer summary have different redshifts')
        left, right, counts = np.array(sorted(bins[key])).T
        if left[0] != -np.inf or right[-1] != np.inf or not np.array_equal(left[1:], right[:-1]):
            raise ValueError(f'{key}: histogram bins must be contiguous from -inf to inf')
        K, v_eta = float(row['K']), float(row['variance_eta'])
        E = 5 * np.log1p(K) / LN10
        if not np.isclose(E, float(fit['delta_mu_empty']), rtol=1e-7, atol=1e-8):
            raise ValueError(f'{key}: transfer K and the free-fit empty beam disagree')
        planes.append(dict(realisation=key[0], redshift_index=key[1], z=z, E=E, K=K, v_eta=v_eta,
                           s=float(first_order_std(K**2 * v_eta)), edges=np.r_[left, np.inf], counts=counts,
                           saved_gev=[float(fit[name]) for name in ('gev_nu', 'gev_sigma', 'gev_xi')],
                           saved_gev_H=float(fit['gev_hellinger'])))
    if not planes:
        raise ValueError('No source planes pass the redshift and realisation cuts')
    return planes


################################################ Running ################################################


def _settings_record(settings):
    record = {key: settings[key] for key in result_keys}
    record['data_dir'] = str(Path(record['data_dir']).as_posix())
    return json.loads(json.dumps(record, default=list))


def read_rows(path):
    rows = _read_csv(path)
    for row in rows:
        for key in ('redshift_index', 'n_fit', 'dof', 'n_solutions'):
            row[key] = int(float(row[key])) if row[key] not in ('', 'nan') else -1
        for key in ('z', 'E', 's', 'K', 'v_eta', 'H', 'chi2', 'chi2_dof', 'D_bin', 'lower', 'endpoint_offset',
                    'mean', 'sd', 'sd_ratio'):
            row[key] = float(row[key]) if row[key] != '' else np.nan
        row['at_bound'] = row['at_bound'] == 'True'
        row['params'] = np.array(json.loads(row['params'])) if row['params'] else np.array([])
    return rows


def run_comparison(settings=SETTINGS, *, recompute=False, planes=None):
    """Score every plane, reusing output_dir/scores.csv when it was made with the same settings."""
    for form in settings['forms']:
        if form not in forms:
            raise ValueError(f'Unknown form {form!r}; choose from {forms}')
    make_models(settings)
    output_dir = Path(settings['output_dir'])
    score_path, settings_path = output_dir / 'scores.csv', output_dir / 'settings.json'
    record = _settings_record(settings)
    cached_rows = []
    job_settings = settings
    if not recompute and score_path.is_file() and settings_path.is_file():
        old_record = json.loads(settings_path.read_text())
        if old_record == record:
            print(f'Loaded cached scores from {score_path}')
            return read_rows(score_path)
        old_models = set(old_record['models'])
        if (all(old_record.get(k) == record[k] for k in result_keys if k != 'models')
                and old_models < set(record['models'])):
            cached_rows = _read_csv(score_path)
            job_settings = dict(settings, models=tuple(k for k in settings['models'] if k not in old_models))
            print(f'Reusing cached models; calculating {job_settings["models"]}')
        else:
            print('Cached scores used different settings; recomputing')
    planes = load_planes(settings) if planes is None else planes
    if cached_rows:
        expected = {(p['realisation'], p['redshift_index'], model, form)
                    for p in planes for model in old_models for form in settings['forms']
                    if form != 'moments' or model_classes[model].has_moments_form}
        actual = [(r['realisation'], int(r['redshift_index']), r['model'], r['form']) for r in cached_rows]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError('Cached score rows do not match the requested planes and models; recompute explicitly')
    print(f'Scoring {len(planes)} planes x {len(job_settings["models"])} models', flush=True)
    jobs = [(plane, job_settings) for plane in planes]
    if settings['processes'] > 1:
        with Pool(settings['processes']) as pool:
            results = pool.map(_score_job, jobs, chunksize=1)
    else:
        results = [_score_job(job) for job in jobs]
    rows = cached_rows + [row for plane_rows in results for row in plane_rows]
    output_dir.mkdir(parents=True, exist_ok=True)
    with score_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=row_names, restval='')
        writer.writeheader()
        writer.writerows(rows)
    settings_path.write_text(json.dumps(record, indent=1))
    failed = sum(row['status'] != 'ok' for row in rows)
    print(f'Saved {len(rows)} scores ({failed} failed) to {score_path}')
    return read_rows(score_path)


if __name__ == '__main__':
    run_comparison(SETTINGS)
