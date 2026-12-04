#!/bin/bash

#SBATCH --job-name=test_camb
#SBATCH --output=test_camb-%j-stdout.log
#SBATCH --error=test_camb-%j-stderr.log
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=lupm

set -e
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python -X faulthandler -u -c "
import camb
print('CAMB import OK:', camb.__version__, flush=True)

from pathlib import Path
from transfer_cosmo_slics import load_cosmologies, matter_power

cosmo = load_cosmologies(Path('Data/COSMO-SLICS'))['00']
cosmo['wa'] = 0
cosmo['sigma8'] = cosmo['S8'] * (0.3 / cosmo['OM'])**0.5
print('Starting CAMB calculation for 00', flush=True)
matter_power(cosmo, 3.11453165408, 20)
print('CAMB calculation OK', flush=True)
"
