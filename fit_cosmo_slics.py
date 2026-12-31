"""Fit free and empty-beam-constrained GEVs to negated COSMO-SLICS magnitude shifts."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d
from scipy.special import gamma, gammaln, zeta
from scipy.stats import genextreme, invweibull

from convert_cosmo_slics_to_csv import default_z_planes_dir, load_all_redshifts, load_source_redshifts, realisations
from fit_cosmo_slics_old import best_fit, cosmo_names, empty_beam_delta_mu, load_cosmologies, load_distributions


coordinates = ('redshift', *cosmo_names)
fit_names = ('gev_nu', 'gev_sigma', 'gev_xi')
output_name = 'magnitude_fits_gev_negated_source_z'
constrained_output_name = 'magnitude_fits_gev_negated_constrained_source_z'
fit_variable = 'negative_delta_mu'
variance_xi_bounds = (1e-3, 0.499)


def gev_cdf(x, nu, sigma, xi):
    """GEV in x = -delta_mu; SciPy uses the opposite shape sign."""
    return genextreme.cdf(x, -xi, loc=nu, scale=sigma)


def _fit_constrained(edges, observed, scaled_median):
    # With xi > 0 and a fixed lower endpoint, the GEV is an inverse Weibull.
    def residuals(params):
        distance, xi = np.exp(params)
        cdf = invweibull.cdf(edges, 1 / xi, scale=distance)
        return np.sqrt(np.diff(cdf)) - observed

    starts = []
    for xi in (0.05, 0.2, 0.7):
        log_distance = np.log(scaled_median) + xi * np.log(np.log(2)) if scaled_median > 0 else 0
        starts.append((np.clip(log_distance, -29, 29), np.log(xi)))
    return best_fit(residuals, starts, ([-30, -30], [30, 30]))


def quantile_histogram(sorted_values, bins):
    """Return quantile-bin edges and counts from sorted x = -delta_mu samples."""
    edges = np.unique(np.r_[-np.inf, np.quantile(sorted_values, np.arange(1, bins) / bins), np.inf])
    counts = np.diff(np.searchsorted(sorted_values, edges, side='left'))
    return edges, counts


def fit_histogram(delta_mus, endpoint, bins, *, constrained=False):
    """Fit negated samples and return bin edges in x = -delta_mu."""
    values = np.asarray(delta_mus, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or not np.isfinite(endpoint):
        raise ValueError('Expected finite magnitude shifts and a finite empty-beam endpoint')
    if bins < 5:
        raise ValueError('Use at least five histogram bins')
    n_at_or_above_endpoint = np.count_nonzero(values >= endpoint)
    values = np.sort(-values)
    if np.unique(values).size < 4:
        raise ValueError('Need at least four distinct magnitude shifts to fit a GEV')

    edges, counts = quantile_histogram(values, bins)
    observed = np.sqrt(counts / values.size)
    q25, centre, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    unit = q75 - q25
    if unit == 0:
        unit = values[-1] - values[0]
    if constrained:
        gev = _fit_constrained((edges + endpoint) / unit, observed, (centre + endpoint) / unit)
        distance, xi = np.exp(gev.x)
        sigma = unit * distance * xi
        nu = -endpoint + sigma / xi
    else:
        scaled_edges = (edges - centre) / unit

        def residuals(params):
            nu, log_sigma, xi = params
            cdf = gev_cdf(scaled_edges, nu, np.exp(log_sigma), xi)
            return np.sqrt(np.maximum(np.diff(cdf), 0)) - observed

        starts = []
        for xi in (0, -0.2, 0.2):
            a, median, b = genextreme.ppf([0.25, 0.5, 0.75], -xi)
            scale = (q75 - q25) / unit / (b - a) if q75 > q25 else 1
            starts.append((-median * scale, np.log(scale), xi))
        gev = best_fit(residuals, starts, ([-np.inf, -30, -np.inf], [np.inf, 30, np.inf]))
        scaled_nu, log_sigma, xi = gev.x
        nu, sigma = centre + unit * scaled_nu, unit * np.exp(log_sigma)
    result = dict(gev_nu=nu, gev_sigma=sigma, gev_xi=xi,
                  delta_mu_empty=endpoint, n_samples=values.size,
                  n_at_or_above_endpoint=n_at_or_above_endpoint,
                  gev_hellinger=np.sqrt(gev.cost), gev_at_bound=bool(gev.active_mask.any()))
    return result, edges, counts


def fit_free_lower_endpoint(edges, counts, fixed):
    """Free the endpoint of a fixed-endpoint fit, retaining the positive-shape GEV family."""
    edges, counts = np.asarray(edges, dtype=float), np.asarray(counts, dtype=float)
    observed = np.sqrt(counts / counts.sum())
    loc, scale, shape = (fixed[name] for name in fit_names)
    scaled_edges = (edges - loc) / scale
    min_shape = 1e-8

    def residuals(params):
        offset, log_scale, xi = params
        return np.sqrt(np.maximum(np.diff(gev_cdf(scaled_edges, offset, np.exp(log_scale), xi)), 0)) - observed

    start = [0., 0., max(shape, min_shape)]
    fit = best_fit(residuals, [start, [0., 0., 0.05], [0., 0., 0.3]],
                   ([-np.inf, -30., min_shape], [np.inf, 30., np.inf]))
    params = (loc + scale * fit.x[0], scale * np.exp(fit.x[1]), fit.x[2])
    H = binned_scores(counts, gev_cdf(edges, *params))[0]
    fixed_params = (loc, scale, shape)
    fixed_H = binned_scores(counts, gev_cdf(edges, *fixed_params))[0]
    if fixed_H < H:
        return fixed_params, fixed_H, shape <= min_shape
    return params, H, bool(fit.active_mask.any())


# Variance-constrained fit, used by gev_cosmology_dependence-COSMO_SLICS.ipynb; run() does not call it.

def gev_mean_factor(xi):
    """(Mean(x) - nu) / sigma; NaN where the GEV mean is infinite (xi >= 1)."""
    xi = np.asarray(xi, dtype=float)
    small = np.abs(xi) < 1e-7
    safe = np.where(small | (xi >= 1), 0.25, xi)
    exact = np.expm1(gammaln(1 - safe)) / safe
    series = np.euler_gamma + (np.pi**2 / 12 + np.euler_gamma**2 / 2) * xi
    return np.where(xi >= 1, np.nan, np.where(small, series, exact))


def gev_variance_factor(xi):
    """Var(x) / sigma**2 for a GEV with shape xi; NaN where the variance is infinite (xi >= 1/2)."""
    xi = np.asarray(xi, dtype=float)
    small = np.abs(xi) < 1e-4
    safe = np.where(small | (xi >= 0.5), 0.25, xi)
    exact = gamma(1 - safe)**2 * np.expm1(gammaln(1 - 2 * safe) - 2 * gammaln(1 - safe)) / safe**2
    # The exact form cancels badly near xi = 0, so use its first-order expansion there.
    series = np.pi**2 / 6 + (np.pi**2 / 3 * np.euler_gamma + 2 * zeta(3, 1)) * xi
    return np.where(xi >= 0.5, np.nan, np.where(small, series, exact))


def first_order_std(variance_kappa, mean_kappa=0.0):
    """Standard deviation of delta_mu = 5 log10(1 - kappa), propagated to first order from Var(kappa)."""
    return 5 / np.log(10) * np.sqrt(variance_kappa) / np.abs(1 - mean_kappa)


def sigma_from_std(std, xi):
    """GEV scale sigma for which a GEV with shape xi has standard deviation std."""
    return std / np.sqrt(gev_variance_factor(xi))


def binned_scores(counts, cdf):
    """Hellinger distance and Pearson chi-squared of bin counts against a model CDF at the bin edges."""
    counts = np.asarray(counts, dtype=float)
    cdf = np.asarray(cdf, dtype=float)
    if counts.ndim != 1 or cdf.shape != (counts.size + 1,) or counts.sum() <= 0 or np.any(counts < 0):
        raise ValueError('Expected non-negative bin counts and one more CDF value than bins')
    probability = np.maximum(np.diff(cdf), 0)
    expected = counts.sum() * probability
    hellinger = np.sqrt(0.5 * np.sum((np.sqrt(probability) - np.sqrt(counts / counts.sum()))**2))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        terms = np.where(expected > 0, (counts - expected)**2 / expected, np.where(counts > 0, np.inf, 0))
    return hellinger, terms.sum()


def fit_xi_only(edges, counts, endpoint, std):
    """Fit only xi to a saved histogram in x = -delta_mu, with nu and sigma predicted.

    The empty beam is the lower endpoint of x, so nu = -endpoint + sigma / xi, and sigma is the scale at which
    the GEV has standard deviation std. The first needs xi > 0 and the second xi < 1/2.
    """
    edges, counts = np.asarray(edges, dtype=float), np.asarray(counts, dtype=float)
    if (edges.ndim != 1 or counts.shape != (edges.size - 1,) or edges[0] != -np.inf or edges[-1] != np.inf
            or np.any(np.diff(edges) <= 0) or np.any(counts < 0) or counts.sum() <= 0):
        raise ValueError('Expected increasing bin edges from -inf to inf and one non-negative count per bin')
    if not (np.isfinite(endpoint) and np.isfinite(std) and std > 0):
        raise ValueError('Expected a finite empty-beam endpoint and a positive finite standard deviation')
    observed = np.sqrt(counts / counts.sum())

    def residuals(params):
        xi = params[0]
        sigma = sigma_from_std(std, xi)
        # With the lower endpoint fixed at the empty beam, the GEV is an inverse Weibull.
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            cdf = invweibull.cdf(edges + endpoint, 1 / xi, scale=sigma / xi)
        return np.sqrt(np.maximum(np.diff(cdf), 0)) - observed

    # The basin in xi is narrow for small xi, so start from the shape whose median matches the histogram's.
    low, high = variance_xi_bounds
    median = np.interp(0.5, np.cumsum(counts)[:-1] / counts.sum(), edges[1:-1])
    grid = np.geomspace(low, high, 2000)
    model_median = -endpoint + sigma_from_std(std, grid) / grid * np.log(2)**-grid
    fit = best_fit(residuals, [[grid[np.argmin(np.abs(model_median - median))]]], ([low], [high]))
    xi = float(fit.x[0])
    sigma = float(sigma_from_std(std, xi))
    return dict(gev_nu=-endpoint + sigma / xi, gev_sigma=sigma, gev_xi=xi, delta_mu_empty=endpoint,
                n_samples=counts.sum(), gev_hellinger=np.sqrt(fit.cost),
                gev_at_bound=bool(fit.active_mask.any()))


def make_interpolator(rows, *, constrained=False):
    names = fit_names[1:] if constrained else fit_names
    groups = {}
    for row in rows:
        point = tuple(row[key] for key in cosmo_names)
        groups.setdefault(point, []).append(row)
    curves = []
    for point, group in groups.items():
        redshifts = [row['redshift'] for row in group]
        if len(redshifts) < 2 or len(set(redshifts)) != len(redshifts):
            raise ValueError(f'Need distinct redshifts for interpolation at {point} (at least two)')
        values = [[row[key] for key in names] for row in group]
        curves.append(interp1d(redshifts, values, axis=0, bounds_error=False, fill_value=np.nan))
    weights = LinearNDInterpolator(list(groups), np.eye(len(groups)), rescale=True)
    return dict(weights=weights, curves=curves, coordinates=coordinates, fit_names=names,
                fit_variable=fit_variable, constrained=constrained)


def interpolate_parameters(interpolator, points):
    """Return (nu, sigma, xi) for x = -delta_mu per (source redshift, OM, S8, h, w0)."""
    constrained = interpolator.get('constrained', False)
    names = fit_names[1:] if constrained else fit_names
    if interpolator.get('fit_variable') != fit_variable or interpolator['fit_names'] != names:
        raise ValueError('Expected a negated-magnitude-shift GEV parameter interpolator')
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != len(coordinates):
        raise ValueError(f'Expected query columns {coordinates}')
    weights = interpolator['weights'](points[:, 1:])
    values = np.zeros((len(points), len(names)))
    for i, curve in enumerate(interpolator['curves']):
        used = weights[:, i] > 1e-12
        values[used] += weights[used, i, None] * curve(points[used, 0])
    values[~np.isfinite(weights).all(axis=1)] = np.nan
    if constrained:
        nu = np.full(len(points), np.nan)
        valid = np.isfinite(values).all(axis=1)
        for i in np.flatnonzero(valid):
            query = dict(zip(coordinates, points[i]))
            endpoint = empty_beam_delta_mu(query['redshift'], query['OM'], query['w0'])
            sigma, xi = values[i]
            nu[i] = -endpoint + sigma / xi
        return np.column_stack((nu, values))
    return values


def run(data_dir, output_dir, input_format, bins, z_planes_dir=default_z_planes_dir):
    if bins < 5:
        raise ValueError('Use at least five histogram bins')
    constrained_dir = output_dir.with_name(constrained_output_name)
    if constrained_dir.resolve() == output_dir.resolve():
        raise ValueError('Free and constrained fit output directories must differ')
    cosmologies = load_cosmologies(data_dir)
    redshift_lists = load_all_redshifts(data_dir / 'COSMO-SLICS_redshifts.csv')
    if len(redshift_lists) != len(realisations):
        raise ValueError(f'Expected one redshift row for each of the {len(realisations)} realisations')
    free_rows, constrained_rows, histograms = [], [], []
    for realisation, names in zip(realisations, redshift_lists):
        cosmo = cosmologies[realisation]
        lens_redshifts = np.array(names, dtype=float)
        redshifts = load_source_redshifts(z_planes_dir, realisation, lens_redshifts)
        print(f'Fitting realisation {realisation}', flush=True)
        distributions = load_distributions(data_dir, realisation, lens_redshifts, input_format, redshifts)
        for index, samples in enumerate(distributions):
            z = redshifts[index]
            endpoint = empty_beam_delta_mu(z, cosmo['OM'], cosmo['w0'])
            try:
                fit, edges, counts = fit_histogram(samples, endpoint, bins)
                bounded, _, _ = fit_histogram(samples, endpoint, bins, constrained=True)
            except (ValueError, RuntimeError) as error:
                raise ValueError(f'{realisation}, z={z}: {error}') from error
            if fit['n_at_or_above_endpoint'] or fit['gev_at_bound'] or bounded['gev_at_bound']:
                print(f"{realisation}, z={z}: {fit['n_at_or_above_endpoint']}/{fit['n_samples']} samples "
                      f"at or above the empty-beam reference; at numerical bound: "
                      f"free={fit['gev_at_bound']}, constrained={bounded['gev_at_bound']}", flush=True)
            plane = dict(realisation=realisation, redshift_index=index, lens_redshift=lens_redshifts[index],
                         redshift=z, **cosmo)
            free_rows.append(dict(plane, **fit))
            constrained_rows.append(dict(plane, **bounded))
            histograms.extend((realisation, index, left, right, count)
                              for left, right, count in zip(edges[:-1], edges[1:], counts))

    save_fits(output_dir, free_rows, histograms, constrained=False)
    save_fits(constrained_dir, constrained_rows, histograms, constrained=True)


def save_fits(output_dir, rows, histograms, *, constrained):
    interpolator = make_interpolator(rows, constrained=constrained)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'fit_parameters.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(output_dir / 'histograms.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['realisation', 'redshift_index', 'x_left', 'x_right', 'count'])
        writer.writerows(histograms)
    with open(output_dir / 'parameter_interpolator.pkl', 'wb') as file:
        pickle.dump(interpolator, file, protocol=pickle.HIGHEST_PROTOCOL)
    mode = 'constrained' if constrained else 'free'
    print(f'Saved {len(rows)} {mode} GEV fits and the parameter interpolator to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'))
    parser.add_argument('--output-dir', type=Path, help=f'Free fits (default: {output_name} in the data directory). '
                        f'Constrained fits are saved alongside in {constrained_output_name}.')
    parser.add_argument('--input-format', choices=('pickle', 'csv'), default='pickle',
                        help='Sample input format (default: pickle; only load trusted pickles)')
    parser.add_argument('--bins', type=int, default=80, help='Number of quantile bins')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir or args.data_dir / output_name,
        args.input_format, args.bins, args.z_planes_dir)
