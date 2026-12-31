"""Sample observer-to-source Euclid Flagship convergence, without shear."""

import argparse
from pathlib import Path

import numpy as np

from los_sampling_fits import sample_map


def source_planes(redshift_file):
    """Return all listed shells with steps 1-200 and source redshifts 0 < z <= 8."""
    rows = np.loadtxt(redshift_file, skiprows=1, ndmin=2)
    redshifts = {int(row[0]): float(row[4]) for row in rows}
    return [(step, redshifts[step]) for step in range(200, 0, -1)
            if 0 < redshifts.get(step, np.inf) <= 8.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plane_index', type=int, help='Zero-based index into the selected source planes')
    parser.add_argument('--maps-dir', type=Path,
                        default=Path('/160To/users/johnson/Euclid/weak_lensing/flagship_fits'))
    parser.add_argument('--redshift-file', type=Path, default=Path('redshifts.txt'))
    parser.add_argument('--output-dir', type=Path, default=Path('Data', 'Euclid'))
    parser.add_argument('--num-samples', type=int, default=100_000)
    args = parser.parse_args()

    planes = source_planes(args.redshift_file)
    if not planes:
        parser.error(f'No eligible source planes in {args.redshift_file}')
    if not 0 <= args.plane_index < len(planes):
        parser.error(f'plane_index must be between 0 and {len(planes) - 1}')
    step, z = planes[args.plane_index]
    sample_map(args.maps_dir / f'wl{step}.nest.fits', args.output_dir / f'z{step}_results', z,
               column='kappa', num_samples=args.num_samples, seed=step)


if __name__ == '__main__':
    main()
