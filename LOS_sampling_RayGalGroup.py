"""Sample observer-to-source RayGalGroup convergence, without shear."""

import argparse
from pathlib import Path

from los_sampling_fits import sample_map


SOURCE_REDSHIFTS = (
    '0.200000', '0.250000', '0.300000', '0.350000', '0.450000', '0.700000',
    '0.950000', '1.200000', '1.450000', '1.700000', '1.950000', '3.000000',
    '4.300000', '6.900000', '8.200000', '9.500000',
)


def map_nside(z):
    return 2048 if z < 0.7 else 4096 if z < 3 else 8192


def map_name(redshift_label):
    nside = map_nside(float(redshift_label))
    return (f'catalog_boxlen2625_n4096_lcdmw7v2_00000_nside{nside}_0_lambda_normal_'
            f'0.000100_z_{redshift_label}_homogeneous.fits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plane_index', type=int, help='Zero-based index into the source redshift list')
    parser.add_argument('--maps-dir', type=Path, default=Path('..', 'weak_lensing_maps'))
    parser.add_argument('--output-dir', type=Path, default=Path('Data', 'RayGalGroup'))
    parser.add_argument('--num-samples', type=int, default=100_000)
    args = parser.parse_args()

    if not 0 <= args.plane_index < len(SOURCE_REDSHIFTS):
        parser.error(f'plane_index must be between 0 and {len(SOURCE_REDSHIFTS) - 1}')
    label = SOURCE_REDSHIFTS[args.plane_index]
    sample_map(args.maps_dir / map_name(label), args.output_dir / f'z{label}_results', float(label),
               column=0, num_samples=args.num_samples, seed=args.plane_index)


if __name__ == '__main__':
    main()
