#!/bin/bash

#SBATCH --job-name=tempered_levy
#SBATCH --output=tempered_levy-%j-stdout.log
#SBATCH --error=tempered_levy-%j-stderr.log
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --partition=lupm
#SBATCH --exclude=c2

set -e

# Edit SETTINGS in tempered_levy_cosmo_slics.py before submission.
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python -X faulthandler -u tempered_levy_cosmo_slics.py
