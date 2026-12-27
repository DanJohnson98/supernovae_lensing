#!/bin/bash

#SBATCH --job-name=resolution_cosmo_slics
#SBATCH --output=resolution_cosmo_slics-%A_%a-stdout.log
#SBATCH --error=resolution_cosmo_slics-%A_%a-stderr.log
#SBATCH --array=0-25
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=lupm
#SBATCH --exclude=c2

set -e

# One array task per entry of SETTINGS['realisations'] (26 by default; keep --array=0-(N-1)).
# Each task also refreshes the pooled outputs. To rebuild them manually:
#   python resolution_cosmo_slics.py --combine-only
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python -X faulthandler -u resolution_cosmo_slics.py "$@"
