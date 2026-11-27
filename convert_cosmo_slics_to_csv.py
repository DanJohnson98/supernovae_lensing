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


def load_all_redshifts(csv_path):
    with open(csv_path, newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=';')
        return [[value.strip() for value in row if value.strip()] for row in reader]


def convert_realisation(data_dir, realisation, redshifts):
    input_path = data_dir / f'{realisation}_results'
    output_path = data_dir / f'{realisation}_results.csv'

    with open(input_path, 'rb') as file:
        distributions = pickle.load(file)

    if not redshifts or len(distributions) != len(redshifts):
        raise ValueError(f'{input_path}: result count does not match the redshift list')

    for z, distribution in zip(redshifts, distributions):
        float(z)
        kappas = np.asarray(distribution['sampled_kappas'])
        delta_mus = np.asarray(distribution['delta_mus'])
        if kappas.ndim != 1 or delta_mus.ndim != 1 or not kappas.size or kappas.size != delta_mus.size:
            raise ValueError(f'{input_path}: invalid sample arrays for redshift {z}')

    with open(output_path, 'x', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['redshift_index', 'redshift', 'sampled_kappas', 'delta_mus'])
        for index, (z, distribution) in enumerate(zip(redshifts, distributions)):
            writer.writerows(zip(
                repeat(index), repeat(z),
                distribution['sampled_kappas'], distribution['delta_mus']
            ))

    print(f'Converted {input_path} to {output_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'),
                        help='Directory containing the results and redshift CSV')
    parser.add_argument('--realisations', nargs='+', choices=realisations,
                        default=realisations, help='Realisations to convert (default: all)')
    args = parser.parse_args()

    redshift_lists = load_all_redshifts(args.data_dir / 'COSMO-SLICS_redshifts.csv')
    for realisation in args.realisations:
        index = realisations.index(realisation)
        if index >= len(redshift_lists):
            raise ValueError(f'No redshift row for realisation {realisation}')
        convert_realisation(args.data_dir, realisation, redshift_lists[index])


if __name__ == '__main__':
    main()
