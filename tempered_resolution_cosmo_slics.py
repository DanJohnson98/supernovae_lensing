"""Repeat a completed GEV resolution sweep using a fixed-rate tempered Levy.

Edit SETTINGS before submitting tempered_resolution_cosmo_slics.sh. Each array task
reconstructs the original matched samples from the maps and writes one cosmology.
Predicted m uses a native-resolution, whole-cosmology-held-out calibration.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from convert_cosmo_slics_to_csv import load_all_redshifts, realisations
from cosmo_slics_maps import delta_mu, load_convergence_map
from fit_cosmo_slics import binned_scores, first_order_std, gev_cdf
from levy_shape_analysis import features_from_theory, fit_redshift_law_folds, predict_law
from resolution_cosmo_slics import matched_maps, read_rows
from tempered_levy_cosmo_slics import (M_BOUNDS, M_CALIBRATION_Z_RANGE, TemperedLevy, check_mean_model, fit_plane,
                                     m_calibration_mask, second_order_mean)


SETTINGS = dict(
    # Existing completed GEV sweep and native tempered-Lévy comparison.
    resolution_dir=Path('Data', 'COSMO-SLICS', 'resolution_study'),
    native_dir=Path('Data', 'COSMO-SLICS', 'tempered_levy_fixed_rate_second_order_mean'),
    output_dir=Path('Data', 'COSMO-SLICS', 'tempered_levy_resolution_study_second_order_mean'),
    # None reuses the map path from the completed GEV sweep.
    maps_dir=None,
)


def _read_dicts(path):
    with path.open(newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f'No rows in {path}')
    return rows


def _fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_calibration(native_dir, requested_names):
    """Train the native m law on successful, in-range moment fits away from bounds."""
    meta = json.loads((native_dir / 'settings.json').read_text(encoding='utf-8'))
    check_mean_model(meta, native_dir)
    rate = float(meta['tail_rate'])
    TemperedLevy(rate)
    theory_path = Path(meta['data_dir']) / 'transfer_study_source_z' / 'training_summary.csv'
    theory = {}
    for row in _read_dicts(theory_path):
        key = (row['realisation'], int(row['redshift_index']))
        if key in theory:
            raise ValueError(f'Duplicate native theory plane: {key}')
        theory[key] = row
    names = set(requested_names)
    targets, groups, rows, seen = [], [], [], set()
    for row in _read_dicts(native_dir / 'scores.csv'):
        if row['model'] != 'tempered_levy' or row['form'] != 'moments' or row['realisation'] not in names:
            continue
        key = (row['realisation'], int(row['redshift_index']))
        if key in seen or key not in theory:
            raise ValueError(f'Duplicate or missing native theory for {key}')
        seen.add(key)
        t = theory[key]
        if (not np.isclose(float(row['z']), float(t['redshift']), rtol=1e-10, atol=1e-12)
                or not np.isclose(float(row['K']), float(t['K']), rtol=1e-8, atol=1e-12)
                or not np.isclose(float(row['v_eta']), float(t['variance_eta']), rtol=1e-8, atol=1e-12)):
            raise ValueError(f'{key}: native fit and theory inputs disagree')
        good = row['status'] == 'ok' and row['at_bound'] != 'True'
        params = np.asarray(json.loads(row['params']), dtype=float)
        if good and (params.shape != (4,) or not np.isfinite(params).all() or params[3] <= 0):
            raise ValueError(f'{key}: invalid native moment fit')
        targets.append(params[3] if good else np.nan)
        groups.append(key[0])
        rows.append(t)
    if set(groups) != names:
        raise ValueError(f'Missing native moment fits for cosmologies {sorted(names - set(groups))}')
    features = features_from_theory(rows)
    in_range = m_calibration_mask([row['redshift'] for row in rows])
    targets = np.where(in_range, targets, np.nan)
    full, folds = fit_redshift_law_folds(features, targets, np.array(groups))
    return dict(rate=rate, theory=theory, folds=folds, full=full, metadata=meta, theory_path=theory_path,
                usable=int(np.isfinite(targets).sum()), excluded=int(np.isnan(targets).sum()))


def _reference_index(rows, name, factors, repeats):
    result = {}
    for row in rows:
        if row['realisation'] != name:
            raise ValueError(f'{name}: incorrect realisation in reference CSV')
        key = (int(row['redshift_index']), int(row['block']), int(row['repeat']))
        if key in result:
            raise ValueError(f'{name}: duplicate reference plane/block/repeat {key}')
        result[key] = row
    indices = sorted({key[0] for key in result})
    expected = {(i, block, repeat) for i in indices for block in factors for repeat in range(repeats)}
    if set(result) != expected:
        raise ValueError(f'{name}: incomplete reference sweep')
    return indices, result


def analyse_map(kappa, name, index, references, settings, calibration):
    """Reconstruct matched samples and score the tempered fits at every resolution."""
    factors = tuple(int(b) for b in settings['factors'])
    rate = calibration['rate']
    theory_native = calibration['theory'][(name, index)]
    source_z = float(theory_native['redshift'])
    model = TemperedLevy(rate)
    seed = [int(settings['seed']), realisations.index(name), int(index)]
    for block, population, draws, valid_pixels, cropped_pixels in matched_maps(
            kappa, factors, int(settings['samples']), int(settings['repeats']), seed):
        first = references[(index, block, 0)]
        if not np.isclose(float(first['redshift']), source_z, rtol=1e-10, atol=1e-12):
            raise ValueError(f'{name}/{index}: native and sweep source redshifts differ')
        E = -float(first['endpoint_pred'])
        K = np.expm1(E * np.log(10) / 5)
        if not np.isclose(K, float(theory_native['K']), rtol=1e-7, atol=1e-10):
            raise ValueError(f'{name}/{index}: sweep and native empty beams differ')
        pred_kappa = float(first['variance_kappa_pred'])
        if pred_kappa <= 0 or not np.isfinite(pred_kappa):
            raise ValueError(f'{name}/{index}/{block}: invalid predicted convergence variance')
        if block == 1 and not np.isclose(
                pred_kappa, K**2 * float(theory_native['variance_eta']), rtol=1e-3, atol=1e-15):
            raise ValueError(f'{name}/{index}: native sweep and calibration variances differ')
        x_population = -delta_mu(population.astype(float, copy=False))
        if not np.isfinite(x_population).all() or not np.isfinite(draws).all():
            raise ValueError(f'{name}/{index}/{block}: invalid map values')
        checks = ((np.var(population, dtype=float), float(first['variance_kappa_map'])),
                  (np.var(x_population), float(first['variance_x_map'])),
                  (np.quantile(x_population, 0.01), float(first['q01_x'])))
        if any(not np.isclose(actual, expected, rtol=1e-7, atol=1e-12) for actual, expected in checks):
            raise ValueError(f'{name}/{index}/{block}: map does not reproduce the reference sweep')
        if valid_pixels != int(first['valid_pixels']) or cropped_pixels != int(first['cropped_pixels']):
            raise ValueError(f'{name}/{index}/{block}: map footprint differs from reference')
        theory = dict(theory_native, K=K, variance_eta=pred_kappa / K**2)
        features = features_from_theory([theory])
        predicted_m, clipped, outside = predict_law(calibration['folds'][name], features)
        bounded_m = float(np.clip(predicted_m[0], *M_BOUNDS))
        clipped = bool(clipped[0] or bounded_m != predicted_m[0])
        s = float(first_order_std(pred_kappa))
        try:
            predicted_params = model.from_moments(E, second_order_mean(s), s, bounded_m)
            predicted_status = 'ok'
        except (ValueError, RuntimeError, FloatingPointError, OverflowError) as error:
            predicted_params = None
            predicted_status = f'failed: {error}'
        for repeat, kappa_draw in enumerate(draws):
            reference = references[(index, block, repeat)]
            x = np.sort(-delta_mu(kappa_draw))
            if not np.isfinite(x).all():
                raise ValueError(f'{name}/{index}/{block}/{repeat}: non-finite magnitude shifts')
            bins = int(settings['bins'])
            edges = np.unique(np.r_[-np.inf, np.quantile(x, np.arange(1, bins) / bins), np.inf])
            counts = np.diff(np.searchsorted(x, edges, side='left'))
            expected_H = binned_scores(counts, gev_cdf(
                edges, float(reference['gev_nu']), float(reference['gev_sigma']), float(reference['gev_xi'])))[0]
            if not np.isclose(expected_H, float(reference['H_free']), atol=1e-6, rtol=1e-6):
                raise ValueError(f'{name}/{index}/{block}/{repeat}: samples do not reproduce the reference GEV H')
            plane = dict(realisation=name, redshift_index=index, z=source_z, E=E, s=s, K=K,
                         v_eta=pred_kappa / K**2, edges=edges, counts=counts)
            fits = {row['form']: row for row in fit_plane(plane, rate, forms=('free', 'endpoint', 'moments'))}
            result = {key: reference[key] for key in (
                'realisation', 'redshift_index', 'lens_redshift', 'redshift', 'block', 'repeat', 'pixel_arcsec',
                'endpoint_pred', 'q01_x', 'variance_kappa_map', 'variance_kappa_pred',
                'variance_x_map', 'variance_x_pred', 'variance_x_pred_khalf')}
            result.update(predicted_m=bounded_m, prediction_clipped=clipped, prediction_outside=bool(outside[0]),
                          status_predicted=predicted_status, H_predicted=np.nan)
            if predicted_params is not None:
                result['H_predicted'] = binned_scores(counts, model.cdf(edges, predicted_params))[0]
            for form in ('free', 'endpoint', 'moments'):
                fit = fits[form]
                result[f'status_{form}'] = fit['status']
                result[f'at_bound_{form}'] = fit.get('at_bound', False)
                result[f'failed_starts_{form}'] = fit.get('failed_starts', 0)
                result[f'fit_warning_{form}'] = fit.get('fit_warning', '')
                result[f'H_{form}'] = fit.get('H', np.nan)
                result[f'params_{form}'] = fit['params']
            if fits['free']['status'] == 'ok':
                p = json.loads(fits['free']['params'])
                result['endpoint_free'] = -p[0]
                result['variance_x_fit'] = fits['free']['sd']**2
            else:
                result.update(endpoint_free=np.nan, variance_x_fit=np.nan)
            result['endpoint_penalty'] = result['H_endpoint'] - result['H_free']
            yield result


def make_figures(rows):
    """Compare fitted endpoints, variances, and scores across resolution factors."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    if not rows:
        raise ValueError('No tempered resolution results to plot')
    fields = ('endpoint_free', 'variance_x_fit', 'H_free', 'H_endpoint', 'H_moments', 'H_predicted',
              'endpoint_penalty', 'predicted_m')
    grouped = {}
    for row in rows:
        key = (row['realisation'], int(row['redshift_index']), int(row['block']))
        grouped.setdefault(key, []).append(row)
    records = {}
    for key, group in grouped.items():
        record = dict(group[0])
        for field in fields:
            data = np.array([float(r[field]) for r in group])
            finite = data[np.isfinite(data)]
            record[field] = np.median(finite) if finite.size else np.nan
        records[key] = record
    blocks = sorted({key[2] for key in records})
    planes = sorted({key[:2] for key in records})
    missing = [(plane, block) for plane in planes for block in blocks if (*plane, block) not in records]
    if missing:
        raise ValueError(f'Incomplete plane/block grid: {missing[:3]}')
    z = np.array([float(row['redshift']) for row in records.values()])
    norm = Normalize(vmin=z.min(), vmax=z.max() if z.max() > z.min() else z.min() + 1e-6)
    colour = plt.cm.ScalarMappable(norm=norm, cmap='viridis')
    figures = {}
    for field, title in (('endpoint_free', 'Lower endpoint (mag)'), ('variance_x_fit', 'Magnitude variance')):
        ncols = min(4, len(blocks))
        nrows = (len(blocks) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 3.3 * nrows), squeeze=False,
                                 constrained_layout=True)
        for ax, block in zip(axes.flat, blocks):
            subset = [records[(*plane, block)] for plane in planes]
            x = np.array([float(r['endpoint_pred' if field == 'endpoint_free' else 'variance_x_pred']) for r in subset])
            y = np.array([r[field] for r in subset])
            redshift = np.array([float(r['redshift']) for r in subset])
            valid = np.isfinite(x) & np.isfinite(y)
            if field == 'variance_x_fit':
                valid &= (x > 0) & (y > 0)
            ax.scatter(x[valid], y[valid], c=redshift[valid], norm=norm, cmap='viridis', s=15, label='Free fit')
            all_values = list(x[np.isfinite(x)]) + list(y[valid])
            if field == 'variance_x_fit':
                direct = np.array([float(r['variance_x_map']) for r in subset])
                ok = np.isfinite(direct) & (direct > 0) & np.isfinite(x) & (x > 0)
                ax.scatter(x[ok], direct[ok], c=redshift[ok], norm=norm, cmap='viridis', marker='x',
                           s=18, label='Direct map')
                all_values += list(direct[ok])
                ax.set(xscale='log', yscale='log')
                ax.legend(fontsize=8)
            if all_values:
                lo, hi = min(all_values), max(all_values)
                if field != 'variance_x_fit' or lo > 0:
                    ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
            ax.set_title(f'{block}x ({float(subset[0]["pixel_arcsec"]):.1f} arcsec); '
                         f'{valid.sum()}/{len(subset)} fits')
        for ax in axes.flat[len(blocks):]:
            ax.set_visible(False)
        fig.supxlabel('Predicted ' + title.lower())
        fig.supylabel('Measured ' + title.lower())
        fig.colorbar(colour, ax=list(axes.flat), label='Source redshift')
        figures[field] = fig

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    angular = np.array([float(records[(*planes[0], b)]['pixel_arcsec']) for b in blocks])

    def series(field):
        return np.array([[float(records[(*plane, b)][field]) for b in blocks] for plane in planes])

    def trend(ax, values, label, paired=False):
        values = np.asarray(values, dtype=float)
        if paired:
            values = values[np.isfinite(values).all(axis=1)]
            label += f' ({len(values)} paired planes)'
        bands = np.full((3, len(blocks)), np.nan)
        for i in range(len(blocks)):
            finite = values[:, i][np.isfinite(values[:, i])] if len(values) else []
            if len(finite):
                bands[:, i] = np.percentile(finite, [16, 50, 84])
        line, = ax.plot(angular, bands[1], 'o-', label=label)
        ax.fill_between(angular, bands[0], bands[2], color=line.get_color(), alpha=0.14)

    pred = series('variance_x_pred')
    trend(axes[0, 0], series('q01_x') - series('endpoint_pred'), 'Map 1st percentile')
    trend(axes[0, 0], series('endpoint_free') - series('endpoint_pred'), 'Free endpoint', paired=True)
    trend(axes[0, 1], series('endpoint_penalty'), 'Fixed endpoint H - free H', paired=True)
    for field, label in (('variance_x_map', 'Direct map'), ('variance_x_fit', 'Free fit')):
        trend(axes[0, 2], series(field) / pred, label, paired=field == 'variance_x_fit')
        trend(axes[1, 0], series(field) / series(field)[:, :1], label, paired=field == 'variance_x_fit')
    trend(axes[1, 0], pred / pred[:, :1], 'Theory')
    trend(axes[0, 2], series('variance_kappa_map') / series('variance_kappa_pred'), 'Convergence map')
    trend(axes[0, 2], series('variance_x_pred_khalf') / pred, 'Half kmax')
    for field, label in (('H_free', 'Free'), ('H_endpoint', 'Fixed endpoint'),
                         ('H_moments', 'Per-plane moments'), ('H_predicted', 'Native law, held out')):
        trend(axes[1, 1], series(field), label)
    trend(axes[1, 2], series('predicted_m'), 'Held-out prediction')
    for ax, ylabel in zip(axes.flat, ('Endpoint offset (mag)', 'Endpoint penalty (H)',
                                     'Variance / predicted variance', 'Variance / native variance',
                                     'Hellinger distance', 'Predicted m')):
        ax.set(xscale='log', xlabel='Pixel width (arcsec)', ylabel=ylabel)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    axes[0, 0].axhline(0, color='0.5', ls='--')
    axes[0, 1].axhline(0, color='0.5', ls='--')
    axes[0, 2].axhline(1, color='0.5', ls='--')
    fig.suptitle('Median and 16th–84th percentile across planes; repeats combined per plane')
    figures['trends'] = fig
    return figures


def run(settings=SETTINGS):
    reference_dir = Path(settings['resolution_dir'])
    native_dir = Path(settings['native_dir'])
    reference_settings_path = reference_dir / 'settings.json'
    reference_settings = json.loads(reference_settings_path.read_text(encoding='utf-8'))
    names = list(reference_settings['realisations'])
    if not names or len(set(names)) != len(names) or any(name not in realisations for name in names):
        raise ValueError('Reference sweep has invalid realisations')
    task = os.environ.get('SLURM_ARRAY_TASK_ID')
    if task is None:
        selected = names
    else:
        index = int(task)
        if not 0 <= index < len(names):
            raise ValueError(f'Array task index must be between 0 and {len(names)-1}')
        selected = [names[index]]
    calibration = load_calibration(native_dir, names)
    maps_dir = Path(settings['maps_dir'] or reference_settings['maps_dir'])
    labels = load_all_redshifts(Path(reference_settings['data_dir']) / 'COSMO-SLICS_redshifts.csv')
    if len(labels) != len(realisations):
        raise ValueError('Need lens-redshift labels for every COSMO-SLICS realisation')
    print(f'Native calibration ({M_CALIBRATION_Z_RANGE[0]:g} <= z <= {M_CALIBRATION_Z_RANGE[1]:g}): '
          f'{calibration["usable"]} usable, {calibration["excluded"]} excluded; '
          f'fixed lambda={calibration["rate"]:.6g}', flush=True)
    for name in selected:
        reference_path = reference_dir / name / 'resolution_summary.csv'
        references_raw = read_rows(reference_path)
        factors = tuple(int(x) for x in reference_settings['factors'])
        indices, references = _reference_index(references_raw, name, factors, int(reference_settings['repeats']))
        output = Path(settings['output_dir']) / name
        output.mkdir(parents=True, exist_ok=True)
        output_path, metadata_path = output / 'resolution_summary.csv', output / 'settings.json'
        record = dict(reference_settings=_fingerprint(reference_settings_path),
                      reference_results=_fingerprint(reference_path),
                      native_settings=_fingerprint(native_dir / 'settings.json'),
                      native_scores=_fingerprint(native_dir / 'scores.csv'),
                      native_theory=_fingerprint(calibration['theory_path']),
                      maps_dir=str(maps_dir), realisation=name, tail_rate=calibration['rate'],
                      m_calibration_z_range=list(M_CALIBRATION_Z_RANGE))
        if output_path.exists() or metadata_path.exists():
            if not output_path.exists() or not metadata_path.exists():
                raise RuntimeError(f'{output}: incomplete output; choose a fresh output directory')
            if json.loads(metadata_path.read_text(encoding='utf-8')) != record:
                raise ValueError(f'{output}: inputs or settings changed; choose a fresh output directory')
            print(f'{name}: already completed; skipping', flush=True)
            continue
        rows = []
        group = realisations.index(name)
        for index in indices:
            if index >= len(labels[group]):
                raise ValueError(f'{name}: missing lens label for plane {index}')
            label = labels[group][index]
            if not np.isclose(float(label), float(references[(index, factors[0], 0)]['lens_redshift']), atol=1e-8):
                raise ValueError(f'{name}/{index}: lens label differs from reference')
            print(f'{name}: plane {index}, lens {label}', flush=True)
            kappa = load_convergence_map(maps_dir, name, label)
            rows.extend(analyse_map(kappa, name, index, references, reference_settings, calibration))
        if not rows:
            raise ValueError(f'{name}: no rows produced')
        temp = output / f'resolution_summary.csv.tmp{os.getpid()}'
        with temp.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        meta_temp = output / f'settings.json.tmp{os.getpid()}'
        meta_temp.write_text(json.dumps(record, indent=2), encoding='utf-8')
        os.replace(meta_temp, metadata_path)
        os.replace(temp, output_path)
        print(f'{name}: saved {len(rows)} rows to {output}', flush=True)


if __name__ == '__main__':
    run()
