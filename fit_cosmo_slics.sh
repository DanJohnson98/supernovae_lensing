#!/bin/bash

#SBATCH --job-name=fit_cosmo_slics
#SBATCH --output=fit_cosmo_slics-%j-stdout.log
#SBATCH --error=fit_cosmo_slics-%j-stderr.log
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=lupm

set -e
source ~/lenstronomyenv/bin/activate

# One job fits free-location GEVs for all realisations before building the joint interpolator.
python -u fit_cosmo_slics.py "$@"
