#!/bin/bash

#SBATCH --job-name=tempered_m_only
#SBATCH --output=tempered_m_only-%A_%a-stdout.log
#SBATCH --error=tempered_m_only-%A_%a-stderr.log
#SBATCH --array=0-25
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --partition=lupm
#SBATCH --exclude=c2

set -e

# One task per realisation in the completed GEV sweep; adjust the array range if needed.
source ~/lenstronomyenv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python -X faulthandler -u tempered_resolution_m_cosmo_slics.py
