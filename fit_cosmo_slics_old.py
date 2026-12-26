"""Fit COSMO-SLICS magnitude-shift histograms and interpolate the fitted parameters."""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import LinearNDInterpolator, interp1d
from scipy.optimize import least_squares
from scipy.special import gammaincc
from scipy.stats import genextreme

from convert_cosmo_slics_to_csv import (
    default_z_planes_dir, load_all_redshifts, load_source_redshifts, realisations,
    validate_csv_redshifts, validate_result_redshifts,
)


################################################ Settings ################################################

cosmo_names = ('OM', 'S8', 'h', 'w0')
coordinates = ('redshift', *cosmo_names)
fit_names = ('levy_log_x0', 'levy_n', 'levy_m', 'gev_nu', 'gev_sigma', 'gev_xi')


def read_fit_parameters(file):
    """Read reflected fits, accepting the historical location column name."""
    rows = list(csv.DictReader(file))
    for row in rows:
        if 'gev_nu' not in row:
            row['gev_nu'] = row.pop('gev_mu')
    return rows


################################################ Load data ###############################################

def load_cosmologies(data_dir):
    with open(data_dir / 'COSMO-SLICS_parameters.csv', newline='') as file:
        reader = csv.DictReader(file, delimiter=';')
        return {row['ID'].strip().zfill(2): {key: float(row[key]) for key in cosmo_names}
                for row in reader}


def load_distributions(data_dir, realisation, lens_redshifts, input_format, source_redshifts):
    if len(lens_redshifts) != len(source_redshifts):
        raise ValueError(f'{realisation}: lens and source redshift counts do not match')
    path = data_dir / f'{realisation}_results'
    if input_format == 'pickle':
        with open(path, 'rb') as file:
            data = pickle.load(file)  # Only load trusted simulation results.
        if len(data) != len(lens_redshifts):
            raise ValueError(f'{path}: expected {len(lens_redshifts)} redshift entries, got {len(data)}')
        for i, entry in enumerate(data):
            validate_result_redshifts(entry, lens_redshifts[i], source_redshifts[i], path)
            yield entry['delta_mus']
    elif input_format == 'csv':
        path = path.with_suffix('.csv')
        with open(path, newline='') as file:
            header = next(csv.reader(file))
            keys = ['redshift_index', 'redshift', 'delta_mus']
            if 'lens_redshift' in header:
                keys.append('lens_redshift')
            values = np.loadtxt(file, delimiter=',', usecols=[header.index(key) for key in keys],
                                unpack=True, ndmin=2)
            columns = dict(zip(keys, values))
        indices = columns['redshift_index']
        if not np.array_equal(np.unique(indices), np.arange(len(lens_redshifts))):
            raise ValueError(f'{path}: redshift indices do not match the redshift list')
        for index in range(len(lens_redshifts)):
            selected = indices == index
            validate_csv_redshifts(header, columns, selected, index, lens_redshifts, source_redshifts, path)
            yield columns['delta_mus'][selected]
    else:
        raise ValueError(f'Unknown sample input format: {input_format!r}; expected pickle or csv')


################################################ Distributions ###########################################

def empty_beam_delta_mu(z, OM, w0):
    """Flat wCDM, in units of c/H0; the H0 factors cancel in kappa_empty."""
    def inv_E(z_lens):
        return (OM * (1 + z_lens)**3 + (1 - OM) * (1 + z_lens)**(3 * (1 + w0)))**-0.5

    chi_s = quad(inv_E, 0, z)[0]

    def integrand(z_lens):
        chi = quad(inv_E, 0, z_lens)[0]
        return chi * (1 - chi / chi_s) * (1 + z_lens) * inv_E(z_lens)

    kappa_empty = -1.5 * OM * quad(integrand, 0, z)[0]
    return 5 * np.log1p(-kappa_empty) / np.log(10)


#note, in the below, we're using the CDF to estimate the probability in a given bin, because
#this saves us the trouble of having to integrate.


def levy_cdf(N, log_x0, n, m):
    """Eq. 19 of LevyDistribution.pdf: Q((n-1)/m, x0**2/(2*N**m))."""
    N = np.asarray(N, dtype=float)
    result = np.zeros_like(N)
    positive = N > 0
    log_arg = 2 * log_x0 - np.log(2) - m * np.log(N[positive])
    with np.errstate(over='ignore', under='ignore'):
        result[positive] = gammaincc((n - 1) / m, np.exp(log_arg))
    return result


def gev_cdf(N, nu, sigma, xi):
    """Reflected magnitude-shift GEV: xi is the paper's shape, not SciPy's c."""
    # note that there is a sign convention difference here, our xi equals -c in SciPy's genextreme.
    return genextreme.cdf(N, -xi, loc=nu, scale=sigma)


################################################ Histogram fits ##########################################

def best_fit(residuals, starts, bounds):
    trials = [least_squares(residuals, start, bounds=bounds, max_nfev=500)
              for start in starts]
    successful = [trial for trial in trials if trial.success]
    if not successful:
        raise RuntimeError(f'No fit converged: {trials[-1].message}')
    return min(successful, key=lambda trial: trial.cost)


def fit_histogram(delta_mus, endpoint, bins):
    values = np.asarray(delta_mus, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError('Expected a non-empty array of finite magnitude shifts')
    N = np.sort(endpoint - values)
    positive = N[N > 0]
    if np.unique(positive).size < 4:
        raise ValueError('Need at least four distinct samples inside the Levy support')

    # Quantile bins resolve the peak even with a long bright tail. Include both
    # tails and a boundary at zero, so out-of-support observations remain counted.
    edges = np.unique(np.r_[-np.inf, 0, np.quantile(N, np.arange(1, bins) / bins), np.inf])
    counts = np.diff(np.searchsorted(N, edges, side='right'))
    observed = np.sqrt(counts / N.size)
    unit = np.median(positive)
    scaled_edges = edges / unit

    def residuals(cdf):
        return np.sqrt(np.maximum(np.diff(cdf), 0)) - observed

    # Fit the mode in units of 'unit' instead of x0 directly: x0 can span
    # orders of magnitude as m changes. Undo this parameterisation for storage.
    def levy_parameters(p, unit):
        log_mode, log_n_minus_one, log_m = p
        n, m = 1 + np.exp(log_n_minus_one), np.exp(log_m)
        log_x0 = (np.log(2 * n / m) + m * (log_mode + np.log(unit))) / 2
        return log_x0, n, m

    def levy_residuals(p):
        return residuals(levy_cdf(scaled_edges, *levy_parameters(p, 1)))

    levy = best_fit(levy_residuals, [np.log([0.8, 2, 1]), np.log([1, 5, 4])],
                    ([-np.inf, -10, -6], [np.inf, 12, 6]))
    levy_params = levy_parameters(levy.x, unit)

    def gev_residuals(p):
        return residuals(gev_cdf(scaled_edges, *p))

    q25, q75 = np.quantile(N / unit, [0.25, 0.75])
    scale = max((q75 - q25) / 1.57, 1e-6)
    loc = np.median(N) / unit - 0.37 * scale
    gev = best_fit(gev_residuals, [(loc, scale, xi) for xi in (0, 0.25, -0.15)],
                   ([-np.inf, 0, -np.inf], np.inf))
    gev_params = (gev.x[0] * unit, gev.x[1] * unit, gev.x[2])

    result = dict(zip(fit_names, (*levy_params, *gev_params)))
    result.update(delta_mu_empty=endpoint, n_samples=N.size, n_outside_levy=N.size-positive.size,
                  levy_hellinger=np.sqrt(levy.cost), gev_hellinger=np.sqrt(gev.cost),
                  levy_at_bound=bool(levy.active_mask.any()))
    return result, edges, counts


################################################ Interpolation and output ################################

def make_interpolator(rows):
    """Keep each cosmology's own redshift grid; triangulate only the cosmologies."""
    groups = {}
    for row in rows:
        point = tuple(row[key] for key in cosmo_names)
        groups.setdefault(point, []).append(row)

    curves = []
    for point, group in groups.items():
        z = [row['redshift'] for row in group]
        if len(z) < 2 or len(set(z)) != len(z):
            raise ValueError(f'Need distinct redshifts for interpolation at {point} (at least two)')
        values = [[row[key] for key in fit_names] for row in group]
        curves.append(interp1d(z, values, axis=0, bounds_error=False, fill_value=np.nan))
    weights = LinearNDInterpolator(list(groups), np.eye(len(groups)), rescale=True)
    return {'weights': weights, 'curves': curves, 'coordinates': coordinates, 'fit_names': fit_names}


def interpolate_parameters(interpolator, points):
    """Return one fit vector per (z, OM, S8, h, w0), or NaNs outside coverage."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.shape[1] != len(coordinates):
        raise ValueError(f'Expected query columns {coordinates}')
    weights = interpolator['weights'](points[:, 1:])
    values = np.zeros((len(points), len(fit_names)))
    for i, curve in enumerate(interpolator['curves']):
        # A zero-weight neighbour must not restrict the redshift range at a vertex.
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
        raise ValueError('Expected one redshift row for each of the 26 realisations')
    rows = []
    histograms = []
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
            if fit['n_outside_levy'] or fit['levy_at_bound']:
                print(f"{realisation}, z={z}: {fit['n_outside_levy']} outside Levy support; "
                      f"Levy fit at numerical bound: {fit['levy_at_bound']}", flush=True)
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
        writer.writerow(['realisation', 'redshift_index', 'N_left', 'N_right', 'count'])
        writer.writerows(histograms)
    with open(output_dir / 'parameter_interpolator.pkl', 'wb') as file:
        pickle.dump(interpolator, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved {len(rows)} pairs of fits and the parameter interpolator to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'))
    parser.add_argument('--output-dir', type=Path, help='Default: magnitude_fits_source_z in the data directory')
    parser.add_argument('--input-format', choices=('pickle', 'csv'), default='pickle',
                        help='Sample input format (default: pickle; only load trusted pickles)')
    parser.add_argument('--bins', type=int, default=80, help='Number of quantile bins before adding N=0')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir or args.data_dir / 'magnitude_fits_source_z',
        args.input_format, args.bins, args.z_planes_dir)
