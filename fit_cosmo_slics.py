"""Fit empty-beam-bounded GEVs directly to COSMO-SLICS magnitude shifts."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d
from scipy.stats import weibull_min

from convert_cosmo_slics_to_csv import default_z_planes_dir, load_all_redshifts, load_source_redshifts, realisations
from fit_cosmo_slics_old import best_fit, cosmo_names, empty_beam_delta_mu, load_cosmologies, load_distributions


coordinates = ('redshift', *cosmo_names)
fit_names = ('gev_sigma', 'gev_xi')
output_name = 'magnitude_fits_gev_bounded_source_z'


def gev_cdf(delta_mu, endpoint, sigma, xi):
    """GEV with xi < 0 and location endpoint + sigma/xi."""
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(xi) or xi >= 0:
        raise ValueError('The upper-bounded GEV requires finite sigma > 0 and xi < 0')
    return weibull_min.sf(endpoint - np.asarray(delta_mu), -1 / xi, scale=-sigma / xi)


def fit_histogram(delta_mus, endpoint, bins):
    values = np.asarray(delta_mus, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or not np.isfinite(endpoint):
        raise ValueError('Expected finite magnitude shifts and a finite empty-beam endpoint')
    if bins < 5:
        raise ValueError('Use at least five histogram bins')
    values = np.sort(values)
    gaps = endpoint - values[values < endpoint]
    if np.unique(gaps).size < 3:
        raise ValueError('Need at least three distinct magnitude shifts below the empty-beam endpoint')

    edges = np.unique(np.r_[-np.inf, endpoint, np.quantile(values, np.arange(1, bins) / bins), np.inf])
    counts = np.diff(np.searchsorted(values, edges, side='left'))
    observed = np.sqrt(counts / values.size)
    unit = np.median(gaps)
    scaled_gaps = (endpoint - edges) / unit

    # Fit log Weibull width and shape; evaluating in endpoint gaps avoids
    # cancellation from subtracting a potentially distant GEV location.
    def residuals(log_params):
        width, shape = np.exp(log_params)
        cdf = weibull_min.sf(scaled_gaps, shape, scale=width)
        return np.sqrt(np.diff(cdf)) - observed

    starts = [(-np.log(np.log(2)) / shape, np.log(shape)) for shape in (0.5, 1, 2, 5)]
    gev = best_fit(residuals, starts, (-20, 20))
    width, shape = np.exp(gev.x)
    sigma, xi = width * unit / shape, -1 / shape
    result = dict(gev_sigma=sigma, gev_xi=xi, gev_mu=endpoint + sigma / xi,
                  delta_mu_empty=endpoint, n_samples=values.size,
                  n_at_or_above_endpoint=values.size - gaps.size,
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
    return dict(weights=weights, curves=curves, coordinates=coordinates, fit_names=fit_names)


def interpolate_parameters(interpolator, points):
    """Return (sigma, xi) per (source redshift, OM, S8, h, w0)."""
    if interpolator['fit_names'] != fit_names:
        raise ValueError('Expected a bounded-GEV parameter interpolator')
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
                      f"at or above support endpoint; at numerical bound: {fit['gev_at_bound']}", flush=True)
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
        writer.writerow(['realisation', 'redshift_index', 'delta_mu_left', 'delta_mu_right', 'count'])
        writer.writerows(histograms)
    with open(output_dir / 'parameter_interpolator.pkl', 'wb') as file:
        pickle.dump(interpolator, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved {len(rows)} bounded GEV fits and the parameter interpolator to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'))
    parser.add_argument('--output-dir', type=Path, help=f'Default: {output_name} in the data directory')
    parser.add_argument('--input-format', choices=('pickle', 'csv'), default='pickle',
                        help='Sample input format (default: pickle; only load trusted pickles)')
    parser.add_argument('--bins', type=int, default=80, help='Number of quantile bins before adding the endpoint')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir or args.data_dir / output_name,
        args.input_format, args.bins, args.z_planes_dir)
