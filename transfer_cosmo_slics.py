"""Test full-PDF distance/empty-beam transfer from wCDM to flat w0waCDM."""

################################################ Imports ################################################

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson, solve_ivp

from fit_cosmo_slics import (
    default_z_planes_dir, load_all_redshifts, load_cosmologies, load_distributions,
    load_source_redshifts, realisations,
)


################################################ Settings ###############################################

model_names = ('distance', 'empty_beam', 'variance')
feature_names = ('DA_Mpc', 'K', 'variance_eta')
default_settings = dict(pixel_arcsec=36000 / 7745, kmax=20.0, nk=256, nz=64,
                        neighbours=12, n_quantiles=401)


################################################ Background and power ###################################

def expansion(z, OM, w0, wa):
    """Flat CPL background, neglecting radiation in the lensing geometry."""
    de = (1 - OM) * (1 + z)**(3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
    return np.sqrt(OM * (1 + z)**3 + de)


def check_cosmology(cosmo):
    values = np.array([cosmo[key] for key in ('OM', 'h', 'sigma8', 'w0', 'wa')])
    if not np.isfinite(values).all() or not 0 < cosmo.get('omega_b', 0.0473) < cosmo['OM'] < 1:
        raise ValueError('Need finite flat cosmology parameters and 0 < Omega_b < OM < 1')
    if cosmo['h'] <= 0 or cosmo['sigma8'] <= 0:
        raise ValueError('h and sigma8 must be positive')
    early_matter_fraction = cosmo['OM'] * 101**3 / expansion(100, cosmo['OM'], cosmo['w0'], cosmo['wa'])**2
    if early_matter_fraction < 0.98:
        raise ValueError('Early dark energy exceeds 2% at z=100; outside this transfer study')


def background(z, cosmo, nz=64, *, max_source_z=4):
    """Return distance, Born empty-beam scale and the foreground kernel quadrature."""
    check_cosmology(cosmo)
    if not np.isfinite(z) or not 0 < z <= max_source_z:
        raise ValueError(f'This study requires source redshifts 0 < z <= {max_source_z:g}')
    OM, h, w0, wa = [cosmo[key] for key in ('OM', 'h', 'w0', 'wa')]
    solution = solve_ivp(lambda x, y: [1 / expansion(x, OM, w0, wa)], (0, z), [0],
                         rtol=1e-9, atol=1e-11, dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    nodes, weights = np.polynomial.legendre.leggauss(nz)
    z_lens = z * (nodes + 1) / 2
    # Distances are Mpc/h, wavenumbers h/Mpc, and power (Mpc/h)^3.
    hubble_distance = 299792.458 / 100
    chi = hubble_distance * solution.sol(z_lens)[0]
    chi_s = hubble_distance * solution.sol(z)[0]
    dchi = weights * z / 2 * hubble_distance / expansion(z_lens, OM, w0, wa)
    W = 1.5 * OM / hubble_distance**2 * (1 + z_lens) * chi * (1 - chi / chi_s)
    K = np.sum(W * dchi)
    return dict(DA_Mpc=chi_s / h / (1 + z), K=K,
                endpoint=5 * np.log1p(K) / np.log(10),
                z_lens=z_lens, chi=chi, dchi=dchi, W=W)


def matter_power(cosmo, zmax, kmax):
    """HMcode-2020 with SLICS defaults for baryons, tilt and neutrinos; sigma8 at z=0."""
    import camb

    check_cosmology(cosmo)
    pars = camb.CAMBparams()
    h = cosmo['h']
    omega_b = cosmo.get('omega_b', 0.0473)
    omega_c = cosmo['OM'] - omega_b - cosmo.get('omega_nu', 0.)
    if not np.isfinite([omega_b, omega_c]).all() or min(omega_b, omega_c) <= 0:
        raise ValueError('Need positive finite baryon and cold-dark-matter densities')
    pars.set_cosmology(H0=100 * h, ombh2=omega_b * h**2,
                       omch2=omega_c * h**2, mnu=cosmo.get('mnu', 0.), omk=0)
    pars.set_dark_energy(w=cosmo['w0'], wa=cosmo['wa'], dark_energy_model='ppf')
    ns = cosmo.get('ns', 0.969)
    pars.InitPower.set_params(As=2e-9, ns=ns)
    pars.WantCls = False
    pars.set_matter_power(redshifts=np.linspace(zmax, 0, 48), kmax=kmax * h * 1.05,
                          nonlinear=True, silent=True)
    pars.NonLinearModel.set_params(halofit_version='mead2020')
    results = camb.get_results(pars)
    sigma8 = results.get_sigma8_0()
    pars.InitPower.set_params(As=2e-9 * (cosmo['sigma8'] / sigma8)**2, ns=ns)
    results.power_spectra_from_transfer(pars.InitPower)
    if not np.isclose(results.get_sigma8_0(), cosmo['sigma8'], rtol=1e-5):
        raise RuntimeError('CAMB sigma8 normalisation failed')
    return results.get_matter_power_interpolator(nonlinear=True, hubble_units=True, k_hunit=True)


def square_window(ell, pixel_arcsec):
    """Orientation-averaged power window of a square pixel, not a force-resolution model."""
    theta = np.deg2rad(pixel_arcsec / 3600)
    phi = (np.arange(32) + 0.5) * np.pi / 64
    argument = ell[..., None] * theta / (2 * np.pi)
    return np.mean((np.sinc(argument * np.cos(phi)) * np.sinc(argument * np.sin(phi)))**2, axis=-1)


def descriptors(z, cosmo, power, settings, *, max_source_z=4):
    bg = background(z, cosmo, settings['nz'], max_source_z=max_source_z)
    k = np.unique(np.r_[np.geomspace(2 * np.pi / 505, settings['kmax'], settings['nk']),
                        settings['kmax'] / 2])
    pk = power.P(bg['z_lens'], k, grid=True)
    if not np.isfinite(pk).all() or np.any(pk <= 0):
        raise ValueError('Need positive finite matter power for spectral descriptors')
    ell = bg['chi'][:, None] * k
    projected = k**2 * pk / (2 * np.pi)

    def variance(pixel, selection):
        integrand = projected * square_window(ell, pixel)
        radial = simpson(integrand[:, selection], x=np.log(k[selection]), axis=1)
        return np.sum(bg['dchi'] * bg['W']**2 * radial)

    var = variance(settings['pixel_arcsec'], np.ones(len(k), dtype=bool))
    var_half = variance(settings['pixel_arcsec'], k <= settings['kmax'] / 2)
    var_pixel = variance(2 * settings['pixel_arcsec'], np.ones(len(k), dtype=bool))
    if not np.isfinite(var) or var <= 0:
        raise ValueError('Invalid projected matter variance')
    # Average spectral and foreground properties using their variance contribution.
    integrand = projected * square_window(ell, settings['pixel_arcsec'])
    log_k = np.log(k)
    radial = simpson(integrand, x=log_k, axis=1)
    radial_weights = bg['dchi'] * bg['W']**2
    contribution = radial_weights * radial
    z_effective = np.sum(contribution * bg['z_lens']) / var
    z_width = np.sqrt(np.sum(contribution * (bg['z_lens'] - z_effective)**2) / var)
    k_effective = np.exp(np.sum(radial_weights * simpson(integrand * log_k, x=log_k, axis=1)) / var)
    slope = np.gradient(np.log(pk), log_k, axis=1, edge_order=2)
    slope_effective = np.sum(radial_weights * simpson(integrand * slope, x=log_k, axis=1)) / var
    if not np.isfinite([z_effective, z_width, k_effective, slope_effective]).all():
        raise ValueError('Invalid variance-weighted spectral or lens-redshift descriptors')
    return dict(DA_Mpc=bg['DA_Mpc'], K=bg['K'], endpoint=bg['endpoint'],
                variance_eta=var / bg['K']**2,
                variance_eta_khalf=var_half / bg['K']**2,
                variance_eta_pixel2=var_pixel / bg['K']**2,
                high_k_fraction=1 - var_half / var,
                k_effective=k_effective, slope_effective=slope_effective,
                z_effective=z_effective, z_width=z_width)


################################################ Full-distribution transfer #############################

def features(descriptor, name):
    if name == 'distance':
        return np.log(descriptor[:, [0]])
    if name == 'empty_beam':
        return np.log(descriptor[:, [1]])
    if name == 'variance':
        return np.log(descriptor[:, [1, 2]])
    raise ValueError(f'Unknown transfer model {name}')


def transfer(training, query, name, neighbours=12):
    """Convex average of complete quantile curves; scales use training data only."""
    if (not np.isfinite(query).all() or np.any(query <= 0)
            or not np.isfinite(training['descriptor']).all() or np.any(training['descriptor'] <= 0)):
        raise ValueError('All physical descriptors must be finite and positive')
    x, target = features(training['descriptor'], name), features(query, name)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1
    distances = np.sqrt(np.mean(((target[:, None] - x) / scale)**2, axis=-1))
    count = min(neighbours, len(x))
    if count < 1:
        raise ValueError('Need training rows and at least one neighbour')
    bandwidth = np.maximum(np.partition(distances, count - 1, axis=1)[:, count - 1], 1e-12)
    weights = np.exp(-0.5 * (distances / bandwidth[:, None])**2)
    weights /= np.maximum(distances, 1e-12)**2
    # Give each realisation equal prior weight even when its redshift grid is longer.
    _, group_index, group_count = np.unique(training['realisation'], return_inverse=True, return_counts=True)
    weights /= group_count[group_index]
    exact = distances < 1e-12
    for i in np.flatnonzero(exact.any(axis=1)):
        weights[i] = exact[i] / group_count[group_index]
    weights /= weights.sum(axis=1, keepdims=True)
    endpoint = 5 * np.log1p(training['descriptor'][:, 1]) / np.log(10)
    if name == 'distance':
        curves = training['quantiles']
    else:
        curves = 1 - training['quantiles'][:, ::-1] / endpoint[:, None]
    prediction = weights @ curves
    if name != 'distance':
        target_endpoint = 5 * np.log1p(query[:, 1]) / np.log(10)
        prediction = target_endpoint[:, None] * (1 - prediction[:, ::-1])
    outside = ((target < x.min(axis=0)) | (target > x.max(axis=0))).any(axis=1)
    return prediction, distances.min(axis=1), outside


def quantile_statistics(p, q):
    """Moments of the piecewise-linear quantile distribution."""
    mean = np.trapz(q, p, axis=-1)
    left, right = q[..., :-1] - mean[..., None], q[..., 1:] - mean[..., None]
    variance = np.sum(np.diff(p) * (left**2 + left * right + right**2) / 3, axis=-1)
    std = np.sqrt(variance)
    third = np.sum(np.diff(p) * (left**3 + left**2 * right + left * right**2 + right**3) / 4, axis=-1)
    skewness = third / std**3
    return mean, std, skewness


def compare_quantiles(p, truth, predicted):
    mean, std, skewness = quantile_statistics(p, truth)
    mean_p, std_p, skewness_p = quantile_statistics(p, predicted)
    return dict(w1_mag=float(np.trapz(np.abs(predicted-truth), p)),
                mean_error_mag=float(mean_p-mean), std_fractional_error=float(std_p/std-1),
                skewness_error=float(skewness_p-skewness),
                bright_q01_error_mag=float(np.interp(0.01, p, predicted)-np.interp(0.01, p, truth)),
                faint_q99_error_mag=float(np.interp(0.99, p, predicted)-np.interp(0.99, p, truth)))


def validate(training, neighbours):
    predictions = np.empty((len(model_names), *training['quantiles'].shape))
    scores = []
    for group in np.unique(training['realisation']):
        held = training['realisation'] == group
        train = {key: training[key][~held] for key in ('descriptor', 'quantiles', 'realisation')}
        for j, name in enumerate(model_names):
            predicted, distance, outside = transfer(train, training['descriptor'][held], name, neighbours)
            predictions[j, held] = predicted
            for i, index in enumerate(np.flatnonzero(held)):
                scores.append(dict(realisation=group, redshift=training['redshift'][index], model=name,
                                   outside_feature_box=bool(outside[i]), nearest_distance=distance[i],
                                   **compare_quantiles(training['p'], training['quantiles'][index], predicted[i])))
    return predictions, scores


def predict(training, cosmo, redshifts, name='variance', allow_extrapolation=False):
    """Exploratory CPL transfer, not a calibrated likelihood for wa != 0."""
    settings = json.loads(str(training['settings']))
    redshifts = np.atleast_1d(redshifts).astype(float)
    if not redshifts.size:
        raise ValueError('Supply at least one target redshift')
    for z in redshifts:
        background(z, cosmo, settings['nz'])
    power = matter_power(cosmo, redshifts.max(), settings['kmax'])
    info = [descriptors(z, cosmo, power, settings) for z in redshifts]
    query = np.array([[r[k] for k in feature_names] for r in info])
    q, distance, outside = transfer(training, query, name, settings['neighbours'])
    outside_z = (redshifts < training['redshift'].min()) | (redshifts > training['redshift'].max())
    if (outside | outside_z).any() and not allow_extrapolation:
        raise ValueError('Target outside the training feature box/redshift range. '
                         'Set allow_extrapolation=True only for a labelled diagnostic.')
    for i, r in enumerate(info):
        r.update(nearest_distance=distance[i], outside_feature_box=bool(outside[i]),
                 outside_redshift_range=bool(outside_z[i]), unvalidated_wa=cosmo['wa'] != 0)
    print(f"Transfer model={name}, wa={cosmo['wa']}: exploratory predictions; "
          f"{np.count_nonzero(outside | outside_z)} outside the feature/redshift range.")
    return q, info


def convolved_pdf(residuals, p, quantiles, sigma, n_points=2000):
    """Illustrative Gaussian convolution; quantiles define a finite empirical distribution."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Positive non-lensing Gaussian sigma required')
    u = (np.arange(n_points) + 0.5) / n_points
    shifts = np.interp(u, p, quantiles)
    residuals = np.asarray(residuals)
    t = (residuals[..., None] - shifts) / sigma
    return np.mean(np.exp(-0.5 * t**2), axis=-1) / (np.sqrt(2 * np.pi) * sigma)


################################################ Training and saved products ############################

def write_rows(path, rows):
    with open(path, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(data_dir, output_dir, input_format, settings, z_planes_dir=default_z_planes_dir):
    import camb
    import scipy

    if (settings['neighbours'] < 1 or settings['n_quantiles'] < 21 or settings['nk'] < 32
            or settings['nz'] < 16 or settings['kmax'] <= 0.1 or settings['pixel_arcsec'] <= 0):
        raise ValueError('Invalid quadrature, resolution or transfer settings')
    cosmologies = load_cosmologies(data_dir)
    redshifts = load_all_redshifts(data_dir / 'COSMO-SLICS_redshifts.csv')
    if len(redshifts) != len(realisations):
        raise ValueError('Expected redshift rows for all 26 realisations')
    # Endpoint quantiles retain the finite empirical tails, not extrapolated tails.
    p = (1 - np.cos(np.linspace(0, np.pi, settings['n_quantiles']))) / 2
    rows, quantiles, descriptor = [], [], []
    for i, group in enumerate(realisations):
        cosmo = dict(cosmologies[group], wa=0)
        cosmo['sigma8'] = cosmo['S8'] * np.sqrt(0.3 / cosmo['OM'])
        lens_redshifts = np.asarray(redshifts[i], dtype=float)
        z_values = load_source_redshifts(z_planes_dir, group, lens_redshifts)
        for z in z_values:
            background(z, cosmo, settings['nz'])
        print(f'Computing theory and full shapes for {group}', flush=True)
        power = matter_power(cosmo, z_values.max(), settings['kmax'])
        samples = load_distributions(data_dir, group, lens_redshifts, input_format, z_values)
        for index, values in enumerate(samples):
            values = np.asarray(values, dtype=float)
            if (values.ndim != 1 or values.size < 20 or not np.isfinite(values).all()
                    or np.ptp(values) == 0):
                raise ValueError(f'{group}, z={z_values[index]}: need finite non-degenerate samples')
            desc = descriptors(z_values[index], cosmo, power, settings)
            q = np.quantile(values, p)
            q_mean, q_std, _ = quantile_statistics(p, q)
            rows.append(dict(realisation=group, redshift_index=index, lens_redshift=lens_redshifts[index],
                             redshift=z_values[index], **cosmo, **desc,
                             n_samples=len(values), outside_endpoint=int(np.sum(values >= desc['endpoint'])),
                             sample_mean_mag=np.mean(values), sample_std_mag=np.std(values),
                             sample_mean_magnification=np.mean(10**(-0.4 * values)),
                             quantile_mean_error_mag=q_mean-np.mean(values),
                             quantile_std_fractional_error=q_std/np.std(values)-1))
            quantiles.append(q)
            descriptor.append([desc[k] for k in feature_names])
    training = dict(p=p, quantiles=np.array(quantiles), descriptor=np.array(descriptor),
                    realisation=np.array([r['realisation'] for r in rows]),
                    redshift=np.array([r['redshift'] for r in rows]),
                    lens_redshift=np.array([r['lens_redshift'] for r in rows]),
                    settings=json.dumps(settings), camb_version=camb.__version__,
                    scipy_version=scipy.__version__, numpy_version=np.__version__,
                    feature_names=np.array(feature_names), model_names=np.array(model_names))
    predictions, scores = validate(training, settings['neighbours'])
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(output_dir / 'training_summary.csv', rows)
    write_rows(output_dir / 'leave_one_cosmology_out.csv', scores)
    np.savez_compressed(output_dir / 'transfer_model.npz', **training, cv_quantiles=predictions)
    print(f'Saved {len(rows)} full distributions and {len(scores)} held-out comparisons to {output_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--input-format', choices=('pickle', 'csv'), default='pickle',
                        help='Sample input format (default: pickle; only load trusted pickles)')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir)
    for key, value in default_settings.items():
        parser.add_argument('--' + key.replace('_', '-'), type=type(value), default=value)
    args = parser.parse_args()
    settings = {key: getattr(args, key) for key in default_settings}
    train(args.data_dir, args.output_dir or args.data_dir / 'transfer_study_source_z',
          args.input_format, settings, args.z_planes_dir)
