"""Inputs and Hellinger scores for the cross-simulation tempered Levy notebook."""

import csv
import json
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from alt_distributions_cosmo_slics import SETTINGS as ALT_SETTINGS, load_planes
from fit_cosmo_slics import binned_scores, first_order_std, quantile_histogram
from levy_shape_analysis import features_from_theory, fit_law, predict_law
from tempered_levy_cosmo_slics import (M_BOUNDS, N_BOUNDS, TemperedLevy, check_mean_model, m_calibration_mask,
                                     second_order_mean)
from transfer_cosmo_slics import default_settings, descriptors, matter_power


EXTERNAL_COSMOLOGIES = {
    # Paris Observatory RayGalGroupSims LCDM-WMAP7 release.
    'RayGalGroup': dict(OM=0.2573, omega_b=0.04356, h=0.72, sigma8=0.801, ns=0.963, w0=-1., wa=0.),
    # Takahashi et al. (2017), section 2.1.
    'Takahashi all-sky': dict(OM=0.279, omega_b=0.046, h=0.7, sigma8=0.82, ns=0.97, w0=-1., wa=0.),
    # Euclid Collaboration (2025), Flagship V: matter quoted separately from massive neutrinos.
    'Euclid Flagship': dict(OM=0.319 + 0.00140343, omega_b=0.049, h=0.67, sigma8=0.813,
                           ns=0.96, w0=-1., wa=0., omega_nu=0.00140343, mnu=0.0587),
}
TAKAHASHI_NSIDE = 16384  # nres14 release
EUCLID_NSIDE = 8192
PARAMETER_NAMES = ('D', 'a', 'n', 'm')


def _read_csv(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def _plane_key(row):
    return row['realisation'], int(row['redshift_index'])


def load_cosmo_slics_reference(native_dir):
    """Rebuild the all-cosmology law from cached moment fits; retain every histogram."""
    meta = json.loads((native_dir / 'settings.json').read_text(encoding='utf-8'))
    check_mean_model(meta, native_dir)
    data_dir = Path(meta['data_dir'])
    planes = {_plane_key(plane): plane for plane in
              load_planes(dict(ALT_SETTINGS, data_dir=data_dir, min_z=0., realisations=None))}
    theory = {_plane_key(row): row for row in
              _read_csv(data_dir / 'transfer_study_source_z' / 'training_summary.csv')}
    training = {key for key, keep in zip(planes, m_calibration_mask([p['z'] for p in planes.values()])) if keep}
    targets = {}
    seen = set()
    for row in _read_csv(native_dir / 'scores.csv'):
        key = _plane_key(row)
        if key not in training or row['model'] != 'tempered_levy' or row['form'] != 'moments':
            continue
        if key in seen:
            raise ValueError(f'{native_dir}: duplicate COSMO-SLICS moment fit for {key}')
        seen.add(key)
        plane = planes[key]
        for field in ('z', 'E', 's', 'K', 'v_eta'):
            if not np.isclose(float(row[field]), plane[field], rtol=1e-8, atol=1e-12):
                raise ValueError(f'{native_dir}: cached {field} disagrees with current plane {key}')
        if row['status'] != 'ok' or row['at_bound'] == 'True':
            continue
        params = np.asarray(json.loads(row['params']), dtype=float)
        if params.shape != (4,) or not np.isfinite(params).all() or params[3] <= 0:
            raise ValueError(f'{native_dir}: invalid COSMO-SLICS moment fit for {key}')
        targets[key] = params[3]
    missing = training - seen
    if missing:
        raise ValueError(f'{native_dir}: missing {len(missing)} in-window moment fits, e.g. {min(missing)}')
    groups = {key[0] for key in targets}
    without_targets = {key[0] for key in planes} - groups
    if len(groups) < 2 or without_targets:
        raise ValueError(f'Need usable calibration fits for all COSMO-SLICS cosmologies; '
                         f'usable groups: {len(groups)}, missing groups: {sorted(without_targets)}')
    features = features_from_theory([theory[key] for key in targets])
    law = fit_law(features, np.array(list(targets.values())), np.array([key[0] for key in targets]),
                  ('log(s/E)', 'log(z)'))
    records = [dict(plane, series=key[0], theory=theory[key]) for key, plane in planes.items()]
    print(f'COSMO-SLICS calibration: {len(targets)} usable of {len(training)} in-window planes '
          f'across {len(groups)} cosmologies; {len(records)} planes to score.')
    return records, law, float(meta['tail_rate'])


def takahashi_redshifts(path):
    """Map the legacy result labels (z1, ...) to the source redshifts in the release table."""
    rows = _read_csv(path)
    return {f'z{int(row["ID"].strip().removeprefix("zs"))}': float(row['Redshift']) for row in rows}


def external_plane_theory(z, nside, cosmology, power, max_source_z):
    """Compute theory-only inputs with the COSMO-SLICS Born/Limber prescription."""
    # The square-pixel window is evaluated at the side of a square of equal HEALPix area.
    pixel_arcsec = np.rad2deg(np.sqrt(np.pi / 3) / nside) * 3600
    settings = dict(default_settings, pixel_arcsec=pixel_arcsec)
    desc = descriptors(z, cosmology, power, settings, max_source_z=max_source_z)
    theory = dict(desc, redshift=z, OM=cosmology['OM'], h=cosmology['h'], w0=cosmology['w0'],
                  S8=cosmology['sigma8'] * np.sqrt(cosmology['OM'] / 0.3))
    return dict(E=desc['endpoint'], s=float(first_order_std(desc['K']**2 * desc['variance_eta'])),
                theory=theory, nside=nside, pixel_arcsec=pixel_arcsec)


def load_external_planes(series, directory, source_redshifts, nside_at_z, bins):
    """Score-ready histograms from saved samples, with independent theory inputs."""
    files = sorted(directory.glob('z*_results'))
    if not files:
        raise FileNotFoundError(f'No {series} z*_results files in {directory}')
    labels = [path.name[:-len('_results')] for path in files]
    unknown = set(labels) - source_redshifts.keys()
    if unknown:
        raise ValueError(f'{directory}: no source redshift metadata for {sorted(unknown)}')
    redshifts = np.array([source_redshifts[label] for label in labels])
    if not np.isfinite(redshifts).all() or np.any(redshifts <= 0) or len(set(redshifts)) != len(redshifts):
        raise ValueError(f'{directory}: source redshifts must be finite, positive and unique')

    max_source_z = float(max(redshifts))
    cosmology = EXTERNAL_COSMOLOGIES[series]
    power = matter_power(cosmology, max_source_z, default_settings['kmax'])
    records = []
    for path, z in sorted(zip(files, redshifts), key=lambda item: item[1]):
        with path.open('rb') as file:
            result = pickle.load(file)
        if 'source_redshift' in result and not np.isclose(float(result['source_redshift']), z):
            raise ValueError(f'{path}: saved source redshift differs from metadata ({z:g})')
        samples = np.asarray(result['delta_mus'], dtype=float)
        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
            raise ValueError(f'{path}: expected a nonempty array of finite magnitude shifts')
        edges, counts = quantile_histogram(np.sort(-samples), bins)
        record = external_plane_theory(float(z), nside_at_z(z), cosmology, power, max_source_z)
        records.append(dict(record, series=series, z=float(z), edges=edges, counts=counts))
    print(f'{series}: {len(records)} of {len(source_redshifts)} listed planes available '
          f'(z={min(redshifts):.4g} to {max_source_z:.4g}).')
    return records


def score_planes(records, law, tail_rate):
    """Apply the same m law and moments solver to all datasets; report failed planes."""
    features = features_from_theory([record['theory'] for record in records])
    raw_m, preclipped, outside = predict_law(law, features)
    bounded_m = np.clip(raw_m, *M_BOUNDS)
    model = TemperedLevy(tail_rate)
    scores = []
    for plane, m, clipped, extrapolated in zip(records, bounded_m, preclipped | (raw_m != bounded_m), outside):
        score = dict(series=plane['series'], z=plane['z'], E=plane['E'], s=plane['s'],
                     nside=plane.get('nside'), m=float(m), clipped=bool(clipped),
                     outside_training_range=bool(extrapolated), H=np.nan, a=np.nan, n=np.nan, error='')
        try:
            params = model.from_moments(plane['E'], second_order_mean(plane['s']), plane['s'], m)
            cdf = model.cdf(plane['edges'], params)
            h, _ = binned_scores(plane['counts'], cdf)
            if not np.isfinite(h):
                raise RuntimeError('Non-finite Hellinger distance')
            score.update(H=h, a=params[1], n=params[2])
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            score['error'] = str(error)
            print(f"{plane['series']} z={plane['z']:.8g}: prediction failed: {error}")
        scores.append(score)
    return scores


def _parameter_fit_setup(plane, score, tail_rate):
    predicted = np.array([score['E'], score['a'], score['n'], score['m']], dtype=float)
    if not np.isfinite(predicted).all() or np.any(predicted[[0, 1, 3]] <= 0):
        raise ValueError('Expected four finite predicted parameters with D, a, m > 0')
    E = predicted[0]
    bounds = [(np.log(E / 20), np.log(E * 20)), (np.log(E) - 20, np.log(E) + 20),
              N_BOUNDS, tuple(np.log(M_BOUNDS))]
    model = TemperedLevy(tail_rate)
    counts = np.asarray(plane['counts'], dtype=float)
    if not np.isfinite(counts).all() or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError('Histogram counts must be finite, non-negative and nonempty')
    return predicted, bounds, model, counts, np.sqrt(counts / counts.sum())


def _fit_parameter_subset(plane, setup, indices, starts):
    predicted, bounds, model, counts, observed = setup
    lower = [bounds[index][0] for index in indices]
    upper = [bounds[index][1] for index in indices]

    def encode(params):
        return [params[index] if index == 2 else np.log(params[index]) for index in indices]

    def decode(values):
        params = predicted.copy()
        for index, value in zip(indices, values):
            params[index] = value if index == 2 else np.exp(value)
        return params

    def residual(values):
        cdf = model.cdf(plane['edges'], decode(values))
        return np.sqrt(np.maximum(np.diff(cdf), 0)) - observed

    row = dict(H=np.nan, at_bound=False, status='ok', params=None, failed_starts=0, fit_warning='')
    fits, errors = [], []
    for start in starts:
        try:
            fit = least_squares(residual, encode(start), bounds=(lower, upper), max_nfev=300, x_scale='jac')
            if fit.success:
                fits.append(fit)
            else:
                errors.append(str(fit.message))
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            errors.append(str(error))
    row.update(failed_starts=len(errors), fit_warning=errors[0] if errors else '')
    if not fits:
        row['status'] = 'failed: ' + errors[0]
        return row
    try:
        fit = min(fits, key=lambda item: item.cost)
        params = decode(fit.x)
        H, _ = binned_scores(counts, model.cdf(plane['edges'], params))
        if not np.isfinite(H):
            raise RuntimeError('Non-finite Hellinger distance')
        row.update(H=H, at_bound=bool(fit.active_mask.any()), params=params)
    except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
        row['status'] = 'failed: ' + str(error)
    return row


def fit_individual_parameters(plane, score, tail_rate):
    """Fit each parameter separately, holding the other three at their predicted values."""
    setup = _parameter_fit_setup(plane, score, tail_rate)
    predicted = setup[0]
    results = []
    for index, name in enumerate(PARAMETER_NAMES):
        row = _fit_parameter_subset(plane, setup, (index,), [predicted])
        row.update(parameter=name, value=np.nan, difference=np.nan)
        if row['status'] == 'ok':
            row.update(value=row['params'][index], difference=row['params'][index] - predicted[index])
        results.append(row)
    return results


def fit_m_only(planes, law, tail_rate):
    """Fit m alone, holding D, a and n at their values for the law's predicted m."""
    rows = []
    for plane, score in zip(planes, score_planes(planes, law, tail_rate)):
        row = dict(series=plane['series'], z=plane['z'], predicted_m=score['m'], fitted_m=np.nan,
                   status='failed: ' + score['error'], at_bound=False, H=np.nan)
        if np.isfinite(score['H']):
            setup = _parameter_fit_setup(plane, score, tail_rate)
            fit = _fit_parameter_subset(plane, setup, (PARAMETER_NAMES.index('m'),), [setup[0]])
            row.update(status=fit['status'], at_bound=fit['at_bound'], H=fit['H'])
            if fit['status'] == 'ok':
                row['fitted_m'] = fit['params'][PARAMETER_NAMES.index('m')]
        rows.append(row)
    return rows


def fit_parameter_pairs(plane, score, tail_rate, individual_fits):
    """Fit every pair, holding the other parameters fixed at their predictions."""
    setup = _parameter_fit_setup(plane, score, tail_rate)
    predicted = setup[0]
    if len(individual_fits) != len(PARAMETER_NAMES) or any(
            fit['parameter'] != name for fit, name in zip(individual_fits, PARAMETER_NAMES)):
        raise ValueError('Expected one-parameter fits in D, a, n, m order')
    results = []
    for indices in combinations(range(len(PARAMETER_NAMES)), 2):
        starts = [predicted]
        for index in indices:
            fit = individual_fits[index]
            if fit['status'] == 'ok':
                starts.append(fit['params'])
        row = _fit_parameter_subset(plane, setup, indices, starts)
        row.update(pair=tuple(PARAMETER_NAMES[index] for index in indices),
                   differences=np.full(2, np.nan))
        if row['status'] == 'ok':
            row['differences'] = row['params'][list(indices)] - predicted[list(indices)]
        results.append(row)
    return results
