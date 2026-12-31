"""Fit a fixed-rate exponentially tempered Levy PDF to saved COSMO-SLICS histograms.

Edit SETTINGS before running this file or submitting tempered_levy_cosmo_slics.sh.
The output directory is independent of the existing untempered Levy results.
"""

import json
import os
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, least_squares

from alt_distributions_cosmo_slics import SETTINGS as ALT_SETTINGS, Levy, load_planes
from fit_cosmo_slics import binned_scores


SETTINGS = dict(
    data_dir=Path('Data', 'COSMO-SLICS'),
    output_dir=Path('Data', 'COSMO-SLICS', 'tempered_levy_fixed_rate_second_order_mean'),
    min_z=0.3,
    realisations=None,  # None selects all cosmologies.
    # Source-plane point-source rate; this is an assumption, not fitted to the maps.
    tail_rate=4 * np.log(10) / 5,
    processes=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)),
)

M_BOUNDS = (0.25, 20.)
M_CALIBRATION_Z_RANGE = (0.3, 2.3)
N_BOUNDS = (-200., 1000.)
_NODES, _WEIGHTS = leggauss(48)
_UNTEMPERED = Levy('levy', ALT_SETTINGS)
MEAN_MODEL = 'second_order'


def second_order_mean(s):
    """Mean of x = -delta_mu to second order in kappa, for <kappa> = 0 and s = (5/ln 10) sd(kappa).

    It inherits the pixel window and k cuts used to predict s.
    """
    return np.log(10) / 10 * s**2


def check_mean_model(metadata, directory):
    """Reject fit caches made with a different mean condition."""
    if metadata.get('mean_model') != MEAN_MODEL:
        raise ValueError(f'{directory}: fits were not made with the {MEAN_MODEL} mean; '
                         'rerun tempered_levy_cosmo_slics.py')


def m_calibration_mask(redshifts):
    """Select source planes eligible to train the empirical tempered m law."""
    z = np.asarray(redshifts, dtype=float)
    low, high = M_CALIBRATION_Z_RANGE
    return (low <= z) & (z <= high)


class TemperedLevy:
    """Parameters (D, a, n, m); lambda is fixed by the caller."""

    def __init__(self, tail_rate):
        if not np.isfinite(tail_rate) or tail_rate <= 0:
            raise ValueError('tail_rate must be finite and positive')
        self.rate = float(tail_rate)

    def _geometry(self, p):
        D, a, n, m = np.asarray(p, dtype=float)
        if not np.isfinite([D, a, n, m]).all() or D <= 0 or a <= 0 or m <= 0:
            raise ValueError('Expected finite D, a, m > 0 and finite n')
        # t=ln(N/a); the Jacobian changes N**(-n) to exp((1-n)*t).
        def slope(t, order):
            with np.errstate(over='ignore', under='ignore'):
                return 1 - n + order + m * np.exp(-m * t) - self.rate * a * np.exp(t)

        def log_density(t):
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                return (1 - n) * t - np.exp(-m * t) - self.rate * a * np.exp(t)

        modes, lows, highs = [], [], []
        for order in range(3):
            lo, hi = -1., 1.
            while slope(lo, order) <= 0:
                lo *= 2
                if lo < -1024:
                    raise RuntimeError('Cannot bracket tempered Levy mode')
            while slope(hi, order) >= 0:
                hi *= 2
                if hi > 512:
                    raise RuntimeError('Cannot bracket tempered Levy mode')
            mode = brentq(lambda t: slope(t, order), lo, hi)
            maximum = log_density(mode) + order * mode

            def threshold(t):
                return log_density(t) + order * t - maximum + 55

            lo, hi = mode - 1, mode + 1
            while threshold(lo) > 0:
                lo = mode + 2 * (lo - mode)
            while threshold(hi) > 0:
                hi = mode + 2 * (hi - mode)
            modes.append(mode)
            lows.append(brentq(threshold, lo, mode))
            highs.append(brentq(threshold, mode, hi))
        return modes[0], min(lows), max(highs), log_density(modes[0])

    def _integrals(self, p, boundaries):
        """Integrate 1, N and N^2 in log N on each ordered interval."""
        D, a, n, m = p
        mode, lo, hi, peak = self._geometry(p)
        bounds = np.clip(np.asarray(boundaries, dtype=float), lo, hi)
        # Split long intervals and at the mode to resolve narrow distributions.
        pieces, owners = [], []
        for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
            if right <= left:
                continue
            cuts = [left]
            if left < mode < right:
                cuts.append(mode)
            cuts.append(right)
            for first, last in zip(cuts[:-1], cuts[1:]):
                points = np.linspace(first, last, max(1, int(np.ceil((last - first) / 1.0))) + 1)
                pieces.extend(zip(points[:-1], points[1:]))
                owners.extend([i] * (len(points) - 1))
        result = np.zeros((len(bounds) - 1, 3))
        if not pieces:
            return result
        pieces = np.asarray(pieces)
        mid = (pieces[:, 0] + pieces[:, 1]) / 2
        half = (pieces[:, 1] - pieces[:, 0]) / 2
        t = mid[:, None] + half[:, None] * _NODES
        with np.errstate(over='ignore', under='ignore'):
            density = np.exp((1 - n) * t - np.exp(-m * t) - self.rate * a * np.exp(t) - peak)
            N = a * np.exp(t)
        weighted = density * half[:, None] * _WEIGHTS
        for j in range(3):
            np.add.at(result[:, j], owners, np.sum(weighted * N**j, axis=1))
        return result

    def moments(self, p):
        integrals = self._integrals(p, [-np.inf, np.inf])[0]
        if not np.isfinite(integrals).all() or integrals[0] <= 0:
            raise RuntimeError('Failed to normalise tempered Levy')
        mean_N = integrals[1] / integrals[0]
        var = integrals[2] / integrals[0] - mean_N**2
        if not np.isfinite(var) or var <= 0:
            raise RuntimeError('Invalid tempered Levy variance')
        return mean_N - p[0], var

    def cdf(self, x, p):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or np.any(np.diff(x) < 0):
            raise ValueError('CDF input must be an ordered one-dimensional array')
        N = x + p[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(N > 0, np.log(N / p[1]), -np.inf)
        boundaries = np.r_[-np.inf, t, np.inf]
        mass = self._integrals(p, boundaries)[:, 0]
        total = mass.sum()
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError('Failed to normalise tempered Levy CDF')
        return np.cumsum(mass[:-1]) / total

    def pdf(self, x, p):
        x = np.asarray(x, dtype=float)
        N = x + p[0]
        out = np.zeros_like(N)
        good = N > 0
        _, _, _, peak = self._geometry(p)
        integral = self._integrals(p, [-np.inf, np.inf])[0, 0]
        t = np.log(N[good] / p[1])
        with np.errstate(over='ignore', under='ignore'):
            out[good] = np.exp((1 - p[2]) * t - np.exp(-p[3] * t)
                               - self.rate * N[good] - peak) / (integral * N[good])
        return out

    def from_moments(self, D, mean, sd, m):
        """Solve numerically for a,n given endpoint, mean, sd, m and fixed rate."""
        if not np.isfinite([D, mean, sd, m]).all() or D <= 0 or D + mean <= 0 or sd <= 0 or m <= 0:
            raise ValueError('Need positive endpoint distance, mean N, sd and m')
        base = _UNTEMPERED.from_moments(D, mean, sd, m)
        if not np.isfinite(base).all():
            raise RuntimeError('Untempered starting parameters are non-finite')
        start = [np.clip(np.log(base[1] / D), -19.9, 19.9),
                 np.clip(base[2], N_BOUNDS[0] + 1, N_BOUNDS[1] - 1)]

        def residual(v):
            p = (D, D * np.exp(v[0]), v[1], m)
            observed_mean, variance = self.moments(p)
            return [np.log((observed_mean + D) / (D + mean)), np.log(variance / sd**2)]

        fit = least_squares(residual, start, bounds=([-20., N_BOUNDS[0]], [20., N_BOUNDS[1]]),
                            max_nfev=120, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        if not fit.success or np.max(np.abs(fit.fun)) > 1e-6 or fit.active_mask.any():
            raise RuntimeError('No tempered Levy moment solution found within numerical bounds')
        return np.array([D, D * np.exp(fit.x[0]), fit.x[1], m])


def fit_plane(plane, tail_rate, forms=('free', 'moments')):
    """Fit requested free, endpoint-fixed or moment-constrained models to one histogram."""
    if not forms or any(form not in ('free', 'endpoint', 'moments') for form in forms):
        raise ValueError('Choose free, endpoint or moments fit forms')
    E, s = plane['E'], plane['s']
    edges, counts = plane['edges'], plane['counts']
    observed = np.sqrt(counts / counts.sum())
    model = TemperedLevy(tail_rate)
    rows = []

    for form in forms:
        row = dict(realisation=plane['realisation'], redshift_index=plane['redshift_index'], z=plane['z'],
                   E=E, s=s, K=plane['K'], v_eta=plane['v_eta'], model='tempered_levy', form=form,
                   status='ok', at_bound=False)
        try:
            if form in ('free', 'endpoint'):
                def params(v):
                    if form == 'endpoint':
                        return np.array([E, E * np.exp(v[0]), v[1], np.exp(v[2])])
                    return np.array([E * np.exp(v[0]), E * np.exp(v[1]), v[2], np.exp(v[3])])

                bounds = (np.array([np.log(1 / 20), -20., N_BOUNDS[0], np.log(M_BOUNDS[0])]),
                          np.array([np.log(20), 20., N_BOUNDS[1], np.log(M_BOUNDS[1])]))
                if form == 'endpoint':
                    bounds = (bounds[0][1:], bounds[1][1:])
                starts = []
                for m in (0.5, 1., 2.):
                    p = _UNTEMPERED.from_moments(E, 0., s, m)
                    start = [0., np.log(p[1] / E), p[2], np.log(m)]
                    if form == 'endpoint':
                        start = start[1:]
                    starts.append(np.clip(start,
                                          bounds[0] + 1e-8, bounds[1] - 1e-8))
            else:
                def params(v):
                    return model.from_moments(E, second_order_mean(s), s, np.exp(v[0]))

                bounds = ([np.log(M_BOUNDS[0])], [np.log(M_BOUNDS[1])])
                starts = [[np.log(m)] for m in (0.5, 1., 2.)]

            def residual(v):
                cdf = model.cdf(edges, params(v))
                return np.sqrt(np.maximum(np.diff(cdf), 0)) - observed

            fits, failed_starts = [], []
            for start in starts:
                try:
                    fit = least_squares(residual, start, bounds=bounds, max_nfev=300)
                    if fit.success:
                        fits.append(fit)
                    else:
                        failed_starts.append(str(fit.message))
                except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
                    failed_starts.append(str(error))
            if not fits:
                raise RuntimeError(f'No Hellinger fit converged: {failed_starts[0]}')
            fit = min(fits, key=lambda fit: fit.cost)
            p = params(fit.x)
            H, chi2 = binned_scores(counts, model.cdf(edges, p))
            mean, variance = model.moments(p)
            dof = len(counts) - 1 - len(fit.x)
            row.update(n_fit=len(fit.x), at_bound=bool(fit.active_mask.any()), H=H, chi2=chi2,
                       dof=dof, chi2_dof=chi2 / dof, mean=mean, sd=np.sqrt(variance),
                       params=json.dumps(p.tolist()), failed_starts=len(failed_starts),
                       fit_warning=failed_starts[0] if failed_starts else '')
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            row.update(status='failed: ' + str(error), params='[]')
        rows.append(row)
    return rows


def _job(args):
    return fit_plane(*args)


def run(settings=SETTINGS):
    import csv
    from multiprocessing import Pool

    TemperedLevy(settings['tail_rate'])
    output = Path(settings['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in settings.items() if k != 'processes'}
    metadata['mean_model'] = MEAN_MODEL
    metadata = json.loads(json.dumps(metadata))
    metadata_path, scores_path = output / 'settings.json', output / 'scores.csv'
    if metadata_path.exists() or scores_path.exists():
        if not metadata_path.exists() or not scores_path.exists():
            raise RuntimeError('Incomplete output; use a different output directory')
        if json.loads(metadata_path.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Existing results use different settings; choose another output directory')
        raise FileExistsError('Results already exist; use a new output directory to avoid overwriting them')
    planes = load_planes(dict(ALT_SETTINGS, data_dir=settings['data_dir'], min_z=settings['min_z'],
                              realisations=settings['realisations']))
    print(f'Fitting {len(planes)} planes with fixed lambda={settings["tail_rate"]:.6g}', flush=True)
    jobs = [(plane, settings['tail_rate']) for plane in planes]
    if settings['processes'] > 1:
        with Pool(settings['processes']) as pool:
            results = pool.map(_job, jobs, chunksize=1)
    else:
        results = [_job(job) for job in jobs]
    rows = [row for result in results for row in result]
    fields = ('realisation', 'redshift_index', 'z', 'E', 's', 'K', 'v_eta', 'model', 'form', 'status',
              'n_fit', 'at_bound', 'H', 'chi2', 'dof', 'chi2_dof', 'mean', 'sd', 'params',
              'failed_starts', 'fit_warning')
    with scores_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Saved {len(rows)} rows; {sum(r["status"] != "ok" for r in rows)} failed: {scores_path}')


if __name__ == '__main__':
    run()
