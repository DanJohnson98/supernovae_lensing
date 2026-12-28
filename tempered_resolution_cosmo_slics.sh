#!/bin/bash

#SBATCH --job-name=tempered_resolution
#SBATCH --output=tempered_resolution-%A_%a-stdout.log
#SBATCH --error=tempered_resolution-%A_%a-stderr.log
#SBATCH --array=0-25
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=lupm
#SBATCH --exclude=c2

set -e

# One task per realisation in the completed GEV sweep; adjust the array range if needed.
# Edit paths in tempered_resolution_cosmo_slics.py before submitting.
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python -X faulthandler -u tempered_resolution_cosmo_slics.py
