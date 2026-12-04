"""Convert trusted COSMO-SLICS result pickles to CSV files."""

import argparse
import csv
import pickle
from itertools import repeat
from pathlib import Path

import numpy as np


realisations = [
    '00', '01', '02', '03', '04', '05', '06', '07', '08', '09',
    '10', '11', '12', '13', '14', '15', '16', '17', '18', '19',
    '20', '21', '22', '23', '24', 'FID'
]

default_z_planes_dir = Path('/home/masse/johnson/data/johnson/cosmo-SLICS/z_planes')


def load_all_redshifts(csv_path):
    with open(csv_path, newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=';')
        return [[value.strip() for value in row if value.strip()] for row in reader]


def load_source_redshifts(z_planes_dir, realisation, lens_redshifts):
    """Verify filename labels against checkpoint lenses and read matched source planes."""
    name = realisation.lower()
    lens_path = z_planes_dir / f'checkpoints_{name}'
    source_path = z_planes_dir / f'checkpoints_{name}_zs'
    labels = np.asarray(lens_redshifts, dtype=float)
    lenses = np.loadtxt(lens_path, ndmin=1)
    sources = np.loadtxt(source_path, ndmin=1)
    if (labels.ndim != 1 or not labels.size or lenses.ndim != 1 or sources.ndim != 1
            or labels.shape != lenses.shape or labels.shape != sources.shape):
        raise ValueError(f'{realisation}: lens labels and checkpoint files must have the same length')
    if (not np.isfinite(labels).all() or not np.isfinite(lenses).all()
            or not np.isfinite(sources).all() or np.any(labels <= 0)
            or np.any(sources <= labels) or np.any(np.diff(labels) >= 0)
            or np.any(np.diff(sources) >= 0)):
        raise ValueError(f'{realisation}: invalid or unordered lens/source redshift planes')
    if not np.allclose(labels, lenses, rtol=0, atol=1e-8):
        raise ValueError(f'{realisation}: filename labels do not match {lens_path}')
    return sources


def validate_csv_redshifts(header, columns, selected, index, lens_redshifts, source_redshifts, path):
    """Accept legacy CSVs with lens labels or new CSVs with explicit lens/source columns."""
    redshift = columns['redshift'][selected]
    if 'lens_redshift' in header:
        lens = columns['lens_redshift'][selected]
        if not np.allclose(lens, lens_redshifts[index], rtol=0, atol=1e-8):
            raise ValueError(f'{path}: wrong lens redshift at index {index}')
        if not np.allclose(redshift, source_redshifts[index], rtol=0, atol=1e-10):
            raise ValueError(f'{path}: wrong source redshift at index {index}')
    elif not np.allclose(redshift, lens_redshifts[index], rtol=0, atol=1e-8):
        raise ValueError(f'{path}: legacy filename redshift mismatch at index {index}')


def validate_result_redshifts(entry, lens_z, source_z, path):
    for key, expected, tolerance in (('lens_redshift', lens_z, 1e-8), ('source_redshift', source_z, 1e-10)):
        if key in entry and not np.isclose(float(entry[key]), float(expected), rtol=0, atol=tolerance):
            raise ValueError(f'{path}: saved {key} does not match checkpoint')


def convert_realisation(data_dir, realisation, redshifts, source_redshifts):
    input_path = data_dir / f'{realisation}_results'
    output_path = data_dir / f'{realisation}_results.csv'

    with open(input_path, 'rb') as file:
        distributions = pickle.load(file)

    if len(redshifts) == 0 or len(distributions) != len(redshifts) or len(source_redshifts) != len(redshifts):
        raise ValueError(f'{input_path}: result count does not match the redshift list')

    for z, source_z, distribution in zip(redshifts, source_redshifts, distributions):
        float(z)
        validate_result_redshifts(distribution, z, source_z, input_path)
        kappas = np.asarray(distribution['sampled_kappas'])
        delta_mus = np.asarray(distribution['delta_mus'])
        if kappas.ndim != 1 or delta_mus.ndim != 1 or not kappas.size or kappas.size != delta_mus.size:
            raise ValueError(f'{input_path}: invalid sample arrays for redshift {z}')

    with open(output_path, 'x', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['redshift_index', 'lens_redshift', 'redshift', 'sampled_kappas', 'delta_mus'])
        for index, (lens_z, source_z, distribution) in enumerate(zip(redshifts, source_redshifts, distributions)):
            writer.writerows(zip(
                repeat(index), repeat(lens_z), repeat(source_z),
                distribution['sampled_kappas'], distribution['delta_mus']
            ))

    print(f'Converted {input_path} to {output_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'),
                        help='Directory containing the results and redshift CSV')
    parser.add_argument('--realisations', nargs='+', choices=realisations,
                        default=realisations, help='Realisations to convert (default: all)')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir,
                        help='Directory containing checkpoints_<model> and checkpoints_<model>_zs')
    args = parser.parse_args()

    redshift_lists = load_all_redshifts(args.data_dir / 'COSMO-SLICS_redshifts.csv')
    for realisation in args.realisations:
        index = realisations.index(realisation)
        if index >= len(redshift_lists):
            raise ValueError(f'No redshift row for realisation {realisation}')
        sources = load_source_redshifts(args.z_planes_dir, realisation, redshift_lists[index])
        convert_realisation(args.data_dir, realisation, redshift_lists[index], sources)


if __name__ == '__main__':
    main()
