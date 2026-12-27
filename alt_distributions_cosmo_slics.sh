#!/bin/bash

#SBATCH --job-name=alt_distributions_cosmo_slics
#SBATCH --output=alt_distributions_cosmo_slics-%j-stdout.log
#SBATCH --error=alt_distributions_cosmo_slics-%j-stderr.log
#SBATCH --time=0-12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --partition=lupm
#SBATCH --exclude=c2

set -e

# Edit SETTINGS at the top of alt_distributions_cosmo_slics.py; SETTINGS['processes'] follows --cpus-per-task.
# Needs the saved free-GEV histograms and the transfer-study summary. View the results in
# alt_distributions-COSMO_SLICS.ipynb, which loads the cached scores.
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -X faulthandler -u alt_distributions_cosmo_slics.py
