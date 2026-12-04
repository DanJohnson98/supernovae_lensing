#!/bin/bash

#SBATCH --job-name=LOS_sampling_cosmo-slics
#SBATCH --output=LOS_sampling_cosmo-slics-stdout.log
#SBATCH --error=LOS_sampling_cosmo-slics-stderr.log
#SBATCH --mail-user=daniel.johnson@umontpellier.fr
#SBATCH --mail-type=TIME_LIMIT_80
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=1          
#SBATCH --mem=16G                  
#SBATCH --array=0-25             
#SBATCH --partition=lupm

set -e
# Activate environment
source ~/lenstronomyenv/bin/activate

echo "Submitting Slurm job for realisation $SLURM_ARRAY_TASK_ID"

# Run Python with the realisation index passed as argument
python -u LOS_sampling_cosmo-slics.py "$SLURM_ARRAY_TASK_ID" "$@"