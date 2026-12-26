"""Fit three-parameter GEVs to negated COSMO-SLICS magnitude shifts."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d
from scipy.stats import genextreme

from convert_cosmo_slics_to_csv import default_z_planes_dir, load_all_redshifts, load_source_redshifts, realisations
from fit_cosmo_slics_old import best_fit, cosmo_names, empty_beam_delta_mu, load_cosmologies, load_distributions


coordinates = ('redshift', *cosmo_names)
fit_names = ('gev_nu', 'gev_sigma', 'gev_xi')
output_name = 'magnitude_fits_gev_negated_source_z'
fit_variable = 'negative_delta_mu'


def gev_cdf(x, nu, sigma, xi):
    """GEV in x = -delta_mu; SciPy uses the opposite shape sign."""
    return genextreme.cdf(x, -xi, loc=nu, scale=sigma)


def fit_histogram(delta_mus, endpoint, bins):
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

    edges = np.unique(np.r_[-np.inf, np.quantile(values, np.arange(1, bins) / bins), np.inf])
    counts = np.diff(np.searchsorted(values, edges, side='left'))
    observed = np.sqrt(counts / values.size)
    q25, centre, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    unit = q75 - q25
    if unit == 0:
        unit = values[-1] - values[0]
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
    nu, log_sigma, xi = gev.x
    result = dict(gev_nu=centre + unit * nu, gev_sigma=unit * np.exp(log_sigma), gev_xi=xi,
                  delta_mu_empty=endpoint, n_samples=values.size,
                  n_at_or_above_endpoint=n_at_or_above_endpoint,
                  gev_hellinger=np.sqrt(gev.cost), gev_at_bound=bool(gev.active_mask.any()))
    return result, edges, counts


def make_interpolator(rows):
    groups = {}
    for row in rows:
        point = tuple(row[key] for key in cosmo_names)
        groups.setdefault(point, []).append(row)
    curves = []
    for point, group in groups.items():
        redshifts = [row['redshift'] for row in group]
        if len(redshifts) < 2 or len(set(redshifts)) != len(redshifts):
            raise ValueError(f'Need distinct redshifts for interpolation at {point} (at least two)')
        values = [[row[key] for key in fit_names] for row in group]
        curves.append(interp1d(redshifts, values, axis=0, bounds_error=False, fill_value=np.nan))
    weights = LinearNDInterpolator(list(groups), np.eye(len(groups)), rescale=True)
    return dict(weights=weights, curves=curves, coordinates=coordinates, fit_names=fit_names,
                fit_variable=fit_variable)


def interpolate_parameters(interpolator, points):
    """Return (nu, sigma, xi) for x = -delta_mu per (source redshift, OM, S8, h, w0)."""
    if interpolator.get('fit_variable') != fit_variable or interpolator['fit_names'] != fit_names:
        raise ValueError('Expected a negated-magnitude-shift GEV parameter interpolator')
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != len(coordinates):
        raise ValueError(f'Expected query columns {coordinates}')
    weights = interpolator['weights'](points[:, 1:])
    values = np.zeros((len(points), len(fit_names)))
    for i, curve in enumerate(interpolator['curves']):
        used = weights[:, i] > 1e-12
        values[used] += weights[used, i, None] * curve(points[used, 0])
    values[~np.isfinite(weights).all(axis=1)] = np.nan
    return values


def run(data_dir, output_dir, input_format, bins, z_planes_dir=default_z_planes_dir):
    if bins < 5:
        raise ValueError('Use at least five histogram bins')
    cosmologies = load_cosmologies(data_dir)
    redshift_lists = load_all_redshifts(data_dir / 'COSMO-SLICS_redshifts.csv')
    if len(redshift_lists) != len(realisations):
        raise ValueError(f'Expected one redshift row for each of the {len(realisations)} realisations')
    rows, histograms = [], []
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
            except (ValueError, RuntimeError) as error:
                raise ValueError(f'{realisation}, z={z}: {error}') from error
            if fit['n_at_or_above_endpoint'] or fit['gev_at_bound']:
                print(f"{realisation}, z={z}: {fit['n_at_or_above_endpoint']}/{fit['n_samples']} samples "
                      f"at or above the empty-beam reference; at numerical bound: {fit['gev_at_bound']}", flush=True)
            rows.append(dict(realisation=realisation, redshift_index=index, lens_redshift=lens_redshifts[index],
                             redshift=z, **cosmo, **fit))
            histograms.extend((realisation, index, left, right, count)
                              for left, right, count in zip(edges[:-1], edges[1:], counts))

    interpolator = make_interpolator(rows)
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
    print(f'Saved {len(rows)} negated-magnitude-shift GEV fits and the parameter interpolator to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'))
    parser.add_argument('--output-dir', type=Path, help=f'Default: {output_name} in the data directory')
    parser.add_argument('--input-format', choices=('pickle', 'csv'), default='pickle',
                        help='Sample input format (default: pickle; only load trusted pickles)')
    parser.add_argument('--bins', type=int, default=80, help='Number of quantile bins')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir or args.data_dir / output_name,
        args.input_format, args.bins, args.z_planes_dir)
