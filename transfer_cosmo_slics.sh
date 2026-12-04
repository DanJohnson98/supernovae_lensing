#!/bin/bash

#SBATCH --job-name=transfer_cosmo_slics
#SBATCH --output=transfer_cosmo_slics-%j-stdout.log
#SBATCH --error=transfer_cosmo_slics-%j-stderr.log
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=lupm

set -e
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python -X faulthandler -u transfer_cosmo_slics.py "$@"
