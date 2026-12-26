#!/bin/bash

#SBATCH --job-name=test_camb
#SBATCH --output=test_camb-%j-stdout.log
#SBATCH --error=test_camb-%j-stderr.log
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=lupm
#SBATCH --exclude=c2

set -e
input_format=pickle
if [ "$#" -ne 0 ]; then
    if [ "$#" -ne 2 ] || [ "$1" != "--input-format" ] || { [ "$2" != "pickle" ] && [ "$2" != "csv" ]; }; then
        echo "Usage: $0 [--input-format {pickle,csv}]" >&2
        exit 2
    fi
    input_format="$2"
fi

echo "Slurm nodes: ${SLURM_JOB_NODELIST:-not set}"
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "Compute node: $(hostname)"

echo "Repeating the earlier CAMB-only test"
python -X faulthandler -u -c "
import camb
print('CAMB import OK:', camb.__version__, flush=True)
from pathlib import Path
from transfer_cosmo_slics import load_cosmologies, matter_power
cosmo = load_cosmologies(Path('Data/COSMO-SLICS'))['00']
cosmo.update(wa=0, sigma8=cosmo['S8'] * (0.3 / cosmo['OM'])**0.5)
matter_power(cosmo, 3.11453165408, 20)
print('Earlier CAMB-only test OK', flush=True)
"

echo "Testing the current transfer calculation"
python -X faulthandler -u -c "
import sys

import camb
print('CAMB import OK:', camb.__version__, flush=True)

from pathlib import Path
import numpy as np
from transfer_cosmo_slics import (
    background, default_settings, descriptors, load_all_redshifts, load_cosmologies,
    load_distributions, load_source_redshifts, default_z_planes_dir, matter_power,
    quantile_statistics,
)

data_dir = Path('Data/COSMO-SLICS')
cosmo = load_cosmologies(data_dir)['00']
cosmo['wa'] = 0
cosmo['sigma8'] = cosmo['S8'] * np.sqrt(0.3 / cosmo['OM'])
lens = np.asarray(load_all_redshifts(data_dir / 'COSMO-SLICS_redshifts.csv')[0], dtype=float)
sources = load_source_redshifts(default_z_planes_dir, '00', lens)
settings = default_settings
for z in sources:
    background(z, cosmo, settings['nz'])
print('Starting CAMB calculation for 00', flush=True)
power = matter_power(cosmo, sources.max(), settings['kmax'])
print('CAMB calculation OK', flush=True)

input_format = sys.argv[1]
print(f'Loading 00 samples ({input_format})', flush=True)
samples = load_distributions(data_dir, '00', lens, input_format, sources)
p = (1 - np.cos(np.linspace(0, np.pi, settings['n_quantiles']))) / 2
for index, values in enumerate(samples):
    print(f'Plane {index}: source z={sources[index]:.6f}, calculating descriptors', flush=True)
    values = np.asarray(values, dtype=float)
    desc = descriptors(sources[index], cosmo, power, settings)
    print(f'Plane {index}: calculating quantile statistics', flush=True)
    q = np.quantile(values, p)
    quantile_statistics(p, q)
    np.mean(values)
    np.std(values)
    np.mean(10**(-0.4 * values))
    np.sum(values >= desc['endpoint'])
    print(f'Plane {index}: OK', flush=True)
print('All 00 planes OK', flush=True)
" "$input_format"
