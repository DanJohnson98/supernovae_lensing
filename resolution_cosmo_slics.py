"""Sweep COSMO-SLICS map resolution; compare empty-beam endpoints and predicted variances."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from convert_cosmo_slics_to_csv import (
    default_z_planes_dir, load_all_redshifts, load_source_redshifts, realisations,
)
from cosmo_slics_maps import default_maps_dir, delta_mu, invalid_kappa, load_convergence_map
from fit_cosmo_slics import (
    binned_scores, first_order_std, fit_free_lower_endpoint, fit_histogram, fit_names,
    gev_cdf, gev_variance_factor, load_cosmologies,
)
from transfer_cosmo_slics import default_settings, descriptors, matter_power, write_rows


# Edit these defaults before submitting the Slurm job.
SETTINGS = dict(
    factors=(1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60),  # All must divide the largest.
    samples=100_000,  # Sampled native sky positions per repeat and source plane.
    repeats=3,  # Fresh draws on the same map; each draw is shared across resolutions.
    bins=100,
    seed=0,
    realisations=tuple(realisations),  # All 26 cosmologies; Slurm array task i runs entry i.
    min_z=0.3,
    min_xi=1e-3,
    pixel_arcsec=default_settings['pixel_arcsec'],
    kmax=default_settings['kmax'],
    data_dir=Path('Data', 'COSMO-SLICS'),
    maps_dir=default_maps_dir,
    z_planes_dir=default_z_planes_dir,
    # Results go in output_dir/<cosmology>/ and pooled files in output_dir. Reruns skip finished
    # cosmologies; changing other SETTINGS requires a new output_dir.
    output_dir=Path('Data', 'COSMO-SLICS', 'resolution_study'),
)


def block_view(values, block):
    height, width = values.shape
    return values.reshape(height // block, block, width // block, block)


def matched_maps(kappa, factors, samples, repeats, seed):
    """Yield equally covered block maps and matched samples drawn at native coordinates."""
    largest = factors[-1]
    height, width = (n // largest * largest for n in kappa.shape)
    if not height or not width:
        raise ValueError('Largest block does not fit in the map')
    cropped = kappa[:height, :width]
    valid = block_view(np.isfinite(cropped) & (cropped > invalid_kappa), largest).all(axis=(1, 3))
    tile_ids = np.flatnonzero(valid)
    if not tile_ids.size:
        raise ValueError('No complete valid blocks at the coarsest resolution')
    rng = np.random.default_rng(seed)
    tile_y, tile_x = np.unravel_index(rng.choice(tile_ids, size=(repeats, samples)), valid.shape)
    y = tile_y * largest + rng.integers(largest, size=tile_y.shape)
    x = tile_x * largest + rng.integers(largest, size=tile_x.shape)
    for block in factors:
        keep = np.repeat(np.repeat(valid, largest // block, axis=0), largest // block, axis=1)
        with np.errstate(invalid='ignore'):
            coarse = cropped if block == 1 else block_view(cropped, block).mean(axis=(1, 3), dtype=float)
        population = coarse[keep]
        matched = coarse[y // block, x // block].astype(float, copy=False)
        yield block, population, matched, tile_ids.size * largest**2, height * width


def analyse_plane(kappa, factors, samples, repeats, seed, bins, min_xi, theory):
    """Measure direct map moments and fit matched draws at each resolution."""
    for block, population, draws, valid_pixels, cropped_pixels in matched_maps(
            kappa, factors, samples, repeats, seed):
        pixel_arcsec, desc = theory[block]
        endpoint, K = desc['endpoint'], desc['K']
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            values = -delta_mu(population.astype(float, copy=False))
            draw_shifts = delta_mu(draws)
        if not np.isfinite(values).all() or not np.isfinite(draw_shifts).all():
            raise ValueError(f'Block {block}: non-finite magnitude shift; check convergence near kappa=1')
        pred_kappa = K**2 * desc['variance_eta']
        row = dict(block=block, pixel_arcsec=pixel_arcsec, endpoint_pred=-endpoint,
                   q01_x=np.quantile(values, 0.01), min_x=values.min(),
                   fraction_below_endpoint=np.mean(values < -endpoint),
                   fraction_kappa_below_empty=np.mean(population < -K),
                   fraction_kappa_ge_one=np.mean(population >= 1),
                   variance_kappa_map=np.var(population, dtype=float), variance_kappa_pred=pred_kappa,
                   variance_x_map=np.var(values), variance_x_pred=first_order_std(pred_kappa)**2,
                   variance_x_pred_khalf=first_order_std(K**2 * desc['variance_eta_khalf'])**2,
                   n_blocks=len(population), valid_pixels=valid_pixels, cropped_pixels=cropped_pixels)
        for repeat, shifts in enumerate(draw_shifts):
            free, edges, counts = fit_histogram(shifts, endpoint, bins)
            fixed, _, _ = fit_histogram(shifts, endpoint, bins, constrained=True)
            lower, lower_H, lower_at_bound = fit_free_lower_endpoint(edges, counts, fixed)
            loc, scale, xi = (free[name] for name in fit_names)
            fixed_H = binned_scores(counts, gev_cdf(edges, *(fixed[name] for name in fit_names)))[0]
            yield dict(row, repeat=repeat, gev_nu=loc, gev_sigma=scale, gev_xi=xi,
                       endpoint_free=loc - scale/xi if xi >= min_xi else np.nan,
                       endpoint_lower_fit=lower[0] - lower[1]/lower[2] if lower[2] >= min_xi else np.nan,
                       nu_lower_fit=lower[0], sigma_lower_fit=lower[1], xi_lower_fit=lower[2],
                       lower_at_bound=lower_at_bound, fixed_at_bound=fixed['gev_at_bound'],
                       **{f'fixed_{name}': fixed[name] for name in fit_names},
                       variance_x_fit=scale**2 * gev_variance_factor(xi),
                       H_free=binned_scores(counts, gev_cdf(edges, loc, scale, xi))[0],
                       H_fixed=fixed_H, H_lower_free=lower_H, endpoint_penalty=fixed_H-lower_H)


def make_resolution_figures(rows):
    """Create the resolution plots without saving or closing them."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    if not rows:
        raise ValueError('No resolution results to plot')
    blocks = sorted({row['block'] for row in rows})
    groups = {}
    for row in rows:
        groups.setdefault((row['realisation'], row['redshift_index'], row['block']), []).append(row)
    records = {key: {**group[0], **{
        field: np.median([r[field] for r in group]) if all(np.isfinite(r[field]) for r in group) else np.nan
        for field in ('endpoint_free', 'endpoint_lower_fit', 'variance_x_fit', 'endpoint_penalty')
    }} for key, group in groups.items()}
    planes = list(dict.fromkeys(key[:2] for key in records))
    z_all = [r['redshift'] for r in records.values()]
    norm = Normalize(min(z_all), max(z_all))
    mappable = plt.cm.ScalarMappable(norm=norm, cmap='viridis')
    figures = {}

    for filename, prediction, fitted, title in (
            ('endpoint_comparison.png', 'endpoint_pred', 'endpoint_free', 'Lower endpoint (mag)'),
            ('variance_comparison.png', 'variance_x_pred', 'variance_x_fit', r'Magnitude variance (mag$^2$)')):
        ncols = min(4, len(blocks))
        fig, axes = plt.subplots(-(-len(blocks)//ncols), ncols, squeeze=False,
                                 figsize=(3.6*ncols, 3.3*(-(-len(blocks)//ncols))), layout='constrained')
        for ax, block in zip(axes.flat, blocks):
            subset = [records[(*plane, block)] for plane in planes]
            z, pred, fit = np.array([[r[k] for k in ('redshift', prediction, fitted)] for r in subset]).T
            valid = np.isfinite(fit)
            ax.scatter(pred[valid], fit[valid], c=z[valid], norm=norm, cmap='viridis', s=15, label='Free GEV')
            lo, hi = min(np.r_[pred, fit[valid]]), max(np.r_[pred, fit[valid]])
            if fitted == 'variance_x_fit':
                direct = np.array([r['variance_x_map'] for r in subset])
                ax.scatter(pred, direct, c=z, norm=norm, cmap='viridis', marker='x', s=18, label='Direct map')
                lo, hi = min(lo, direct.min()), max(hi, direct.max())
                ax.set(xscale='log', yscale='log')
                ax.legend(fontsize='small')
            ax.plot([lo, hi], [lo, hi], 'k--', linewidth=0.8)
            ax.set_title(f'{block}x ({subset[0]["pixel_arcsec"]:.1f} arcsec), fits {valid.sum()}/{len(valid)}')
        for ax in axes.flat[len(blocks):]:
            ax.set_visible(False)
        fig.supxlabel(f'Predicted {title.lower()}')
        fig.supylabel(f'Fitted {title.lower()}' if fitted == 'endpoint_free' else f'Measured {title.lower()}')
        fig.colorbar(mappable, ax=list(axes.flat), label='Source redshift')
        figures[filename] = fig

    angular = [records[(*planes[0], block)]['pixel_arcsec'] for block in blocks]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')

    def trend(ax, values, label, *, paired=False):
        values = np.asarray(values)
        if paired:
            values = values[np.isfinite(values).all(axis=1)]
        if not values.size:
            ax.plot([], [], label=f'{label} (no usable planes)')
            return
        bands = np.full((3, len(blocks)), np.nan)
        for i, column in enumerate(values.T):
            finite = column[np.isfinite(column)]
            if finite.size:
                bands[:, i] = np.percentile(finite, [16, 50, 84])
        if paired:
            label = f'{label}; {len(values)} planes'
        line, = ax.plot(angular, bands[1], 'o-', label=label)
        ax.fill_between(angular, bands[0], bands[2], color=line.get_color(), alpha=0.15)

    def series(field, offset=None):
        return np.array([[records[(*plane, b)][field] - (records[(*plane, b)][offset] if offset else 0)
                          for b in blocks] for plane in planes])

    trend(axs[0, 0], series('q01_x', 'endpoint_pred'), 'Map 1st percentile')
    trend(axs[0, 0], series('endpoint_free', 'endpoint_pred'), 'Free GEV (all scales)', paired=True)
    trend(axs[0, 0], series('endpoint_lower_fit', 'endpoint_pred'), 'Positive-shape fit (all scales)', paired=True)
    trend(axs[0, 1], series('endpoint_penalty'), 'Fixed minus free lower-endpoint H')
    pred = series('variance_x_pred')
    for field, label in [('variance_x_pred', 'Power spectrum'), ('variance_x_map', 'Direct map'),
                         ('variance_x_fit', 'Free GEV (all scales)')]:
        values = series(field)
        trend(axs[1, 0], values / pred, label, paired=field == 'variance_x_fit')
        trend(axs[1, 1], values / values[:, :1], label, paired=field == 'variance_x_fit')
    trend(axs[1, 0], series('variance_kappa_map') / series('variance_kappa_pred'), 'Direct map in convergence')
    trend(axs[1, 0], series('variance_x_pred_khalf') / pred, 'Prediction with half kmax')
    for ax, ylabel in zip(axs.flat, ('Offset from empty beam (mag)', 'Endpoint penalty (H)',
                                    'Variance / predicted variance', 'Variance / native variance')):
        ax.set(xscale='log', xlabel='Pixel width (arcsec)', ylabel=ylabel)
        ax.legend(fontsize='small')
    axs[0, 0].axhline(0, color='0.5', linestyle='--')
    fig.suptitle('Resolution sweep: median and 16th–84th percentiles across source planes')
    figures['resolution_trends.png'] = fig
    return figures


def plot_results(rows, output_dir):
    from matplotlib import pyplot as plt

    figures = make_resolution_figures(rows)
    try:
        for filename, fig in figures.items():
            fig.savefig(output_dir / filename, dpi=150)
    finally:
        for fig in figures.values():
            plt.close(fig)


def run(args):
    factors = tuple(sorted(set(args.factors)))
    if not factors or factors[0] != 1 or any(b < 1 or factors[-1] % b for b in factors):
        raise ValueError('Include native factor 1; all factors must divide the largest factor')
    if not args.realisations or any(name not in realisations for name in args.realisations):
        raise ValueError(f'Select one or more COSMO-SLICS realisations from {realisations}')
    if (args.samples < 5 or args.repeats < 1 or args.bins < 5 or args.seed < 0
            or not np.isfinite([args.min_z, args.min_xi, args.kmax, args.pixel_arcsec]).all()
            or args.min_z < 0 or args.min_xi <= 0 or args.kmax <= 0.1 or args.pixel_arcsec <= 0):
        raise ValueError('Invalid sampling, redshift, shape or power-spectrum settings')
    cosmologies = load_cosmologies(args.data_dir)
    lenses = load_all_redshifts(args.data_dir / 'COSMO-SLICS_redshifts.csv')
    if len(lenses) != len(realisations):
        raise ValueError('Expected redshift rows for all COSMO-SLICS realisations')
    names = list(dict.fromkeys(args.realisations))
    selected_names = names
    task = os.environ.get('SLURM_ARRAY_TASK_ID')
    if task is not None:
        if not 0 <= int(task) < len(names):
            raise ValueError(f'Array task {task} is outside 0-{len(names)-1}; '
                             f'set #SBATCH --array=0-{len(names)-1}')
        selected_names = [names[int(task)]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(default_settings, kmax=args.kmax, pixel_arcsec=args.pixel_arcsec)
    record = json.loads(json.dumps({**settings, **vars(args), 'factors': factors, 'realisations': names},
                                   default=str))
    record.pop('combine_only', None)
    settings_path = args.output_dir / 'settings.json'
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding='utf-8')) != record:
            raise ValueError(f'{args.output_dir} holds a run with different SETTINGS; choose a new output_dir')
    else:
        temporary = settings_path.with_name(f'settings.json.tmp{os.getpid()}')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        os.replace(temporary, settings_path)
    for name in selected_names:
        folder = args.output_dir / name
        if (folder / 'resolution_summary.csv').exists():
            print(f'{name}: already complete in {folder}; skipping', flush=True)
            continue
        folder.mkdir(exist_ok=True)
        rows = []
        group = realisations.index(name)
        labels = lenses[group]
        sources = load_source_redshifts(args.z_planes_dir, name, labels)
        selected = np.flatnonzero(sources >= args.min_z)
        if not selected.size:
            print(f'{name}: no source planes at z >= {args.min_z}', flush=True)
            continue
        cosmo = dict(cosmologies[name], wa=0.)
        cosmo['sigma8'] = cosmo['S8'] * np.sqrt(0.3 / cosmo['OM'])
        power = matter_power(cosmo, max(sources[selected]), args.kmax)
        for i in selected:
            z = sources[i]
            print(f'{name} lens {labels[i]}, source z={z:.4f}', flush=True)
            theory = {}
            for block in factors:
                pixel = args.pixel_arcsec * block
                theory[block] = pixel, descriptors(z, cosmo, power, dict(settings, pixel_arcsec=pixel))
            kappa = load_convergence_map(args.maps_dir, name, labels[i])
            rows.extend(dict(realisation=name, redshift_index=i, lens_redshift=float(labels[i]), redshift=z, **row)
                        for row in analyse_plane(kappa, factors, args.samples, args.repeats,
                                                 [args.seed, group, int(i)], args.bins, args.min_xi, theory))
            del kappa
        if not rows:
            print(f'{name}: no usable source planes', flush=True)
            continue
        write_outputs(rows, folder)
        print(f'{name}: saved {len(rows)} fits and three figures to {folder}', flush=True)
    combine(args.output_dir, names)


def write_outputs(rows, folder):
    temporary = folder / f'resolution_summary.csv.tmp{os.getpid()}'
    write_rows(temporary, rows)
    plot_results(rows, folder)
    os.replace(temporary, folder / 'resolution_summary.csv')


def read_rows(path):
    def value(key, text):
        if key == 'realisation':
            return text
        if key in ('block', 'redshift_index'):
            return int(text)
        try:
            return float(text)
        except ValueError:
            return text

    with open(path, newline='') as file:
        return [{key: value(key, text) for key, text in row.items()} for row in csv.DictReader(file)]


def combine(output_dir, names):
    """Pool completed per-cosmology results; safe to rerun while array tasks are still going."""
    done = [name for name in names if (output_dir / name / 'resolution_summary.csv').exists()]
    if not done:
        raise ValueError(f'No completed cosmologies in {output_dir}')
    rows = [row for name in done for row in read_rows(output_dir / name / 'resolution_summary.csv')]
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        scratch = Path(scratch)
        write_rows(scratch / 'resolution_summary.csv', rows)
        plot_results(rows, scratch)
        for path in scratch.iterdir():
            os.replace(path, output_dir / path.name)
    missing = [name for name in names if name not in done]
    print(f'Pooled {len(rows)} fits from {len(done)}/{len(names)} cosmologies into {output_dir}'
          + (f'; still missing {missing}' if missing else ''), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--maps-dir', type=Path)
    parser.add_argument('--z-planes-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--realisations', nargs='+', choices=realisations)
    parser.add_argument('--factors', nargs='+', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--bins', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--min-z', type=float)
    parser.add_argument('--min-xi', type=float)
    parser.add_argument('--pixel-arcsec', type=float)
    parser.add_argument('--kmax', type=float)
    parser.add_argument('--combine-only', action='store_true',
                        help='Only pool finished per-cosmology results in output_dir')
    parser.set_defaults(**SETTINGS)
    args = parser.parse_args()
    if args.combine_only:
        combine(args.output_dir, list(dict.fromkeys(args.realisations)))
    else:
        run(args)
