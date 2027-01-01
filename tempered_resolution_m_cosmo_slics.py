"""Fit m alone at every resolution, holding D, a and n at the full-data prediction.

Rebuilds the matched draws of the completed GEV sweep for source planes in the m calibration
window. Each array task overwrites the output for one cosmology; existing sweep results are
not changed.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np

from convert_cosmo_slics_to_csv import load_all_redshifts, realisations
from cosmo_slics_maps import delta_mu, load_convergence_map
from fit_cosmo_slics import first_order_std, quantile_histogram
from resolution_cosmo_slics import matched_maps, read_rows
from tempered_levy_cosmo_slics import m_calibration_mask
from tempered_levy_simulation_comparison import fit_m_only
from tempered_resolution_cosmo_slics import SETTINGS as SWEEP_SETTINGS, load_calibration


SETTINGS = dict(SWEEP_SETTINGS,
                output_dir=Path('Data', 'COSMO-SLICS', 'tempered_levy_resolution_m_only'))


def fit_map(kappa, name, index, references, reference_settings, calibration):
    theory_native = calibration['theory'][(name, index)]
    z = float(theory_native['redshift'])
    factors = tuple(int(b) for b in reference_settings['factors'])
    seed = [int(reference_settings['seed']), realisations.index(name), int(index)]
    for block, population, draws, _, _ in matched_maps(
            kappa, factors, int(reference_settings['samples']), int(reference_settings['repeats']), seed):
        first = references[(index, block, 0)]
        x_population = -delta_mu(population.astype(float, copy=False))
        if not np.isclose(np.var(x_population), float(first['variance_x_map']), rtol=1e-7, atol=1e-12):
            raise ValueError(f'{name}/{index}/{block}: map does not reproduce the reference sweep')
        E = -float(first['endpoint_pred'])
        K = np.expm1(E * np.log(10) / 5)
        variance_kappa = float(first['variance_kappa_pred'])
        planes = []
        for draw in draws:
            edges, counts = quantile_histogram(np.sort(-delta_mu(draw)), int(reference_settings['bins']))
            planes.append(dict(series=name, z=z, E=E, s=float(first_order_std(variance_kappa)),
                               theory=dict(theory_native, K=K, variance_eta=variance_kappa / K**2),
                               edges=edges, counts=counts))
        for repeat, row in enumerate(fit_m_only(planes, calibration['full'], calibration['rate'])):
            reference = references[(index, block, repeat)]
            yield dict(realisation=name, redshift_index=index, redshift=z, block=block, repeat=repeat,
                       pixel_arcsec=reference['pixel_arcsec'], predicted_m=row['predicted_m'],
                       fitted_m=row['fitted_m'], status=row['status'], at_bound=row['at_bound'], H=row['H'])


def run(settings=SETTINGS):
    reference_dir = Path(settings['resolution_dir'])
    reference_settings = json.loads((reference_dir / 'settings.json').read_text(encoding='utf-8'))
    names = list(reference_settings['realisations'])
    task = os.environ.get('SLURM_ARRAY_TASK_ID')
    if task is not None and not 0 <= int(task) < len(names):
        raise ValueError(f'Array task index must be between 0 and {len(names)-1}')
    calibration = load_calibration(Path(settings['native_dir']), names)
    maps_dir = Path(settings['maps_dir'] or reference_settings['maps_dir'])
    labels = load_all_redshifts(Path(reference_settings['data_dir']) / 'COSMO-SLICS_redshifts.csv')
    for name in names if task is None else [names[int(task)]]:
        references = {(int(row['redshift_index']), int(row['block']), int(row['repeat'])): row
                      for row in read_rows(reference_dir / name / 'resolution_summary.csv')}
        indices = sorted({key[0] for key in references})
        in_window = m_calibration_mask([calibration['theory'][(name, i)]['redshift'] for i in indices])
        rows = []
        for index, keep in zip(indices, in_window):
            if not keep:
                continue
            label = labels[realisations.index(name)][index]
            print(f'{name}: plane {index}, lens {label}', flush=True)
            kappa = load_convergence_map(maps_dir, name, label)
            rows.extend(fit_map(kappa, name, index, references, reference_settings, calibration))
        if not rows:
            raise ValueError(f'{name}: no planes in the calibration window')
        output = Path(settings['output_dir']) / name
        output.mkdir(parents=True, exist_ok=True)
        temp = output / f'm_only_summary.csv.tmp{os.getpid()}'
        with temp.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, output / 'm_only_summary.csv')
        print(f'{name}: saved {len(rows)} rows to {output}', flush=True)


if __name__ == '__main__':
    run()
