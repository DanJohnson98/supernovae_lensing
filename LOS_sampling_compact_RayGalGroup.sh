#!/bin/bash

#SBATCH --job-name='LOS_sampling_compact'
#SBATCH --output=LOS_sampling_compact-stdout.log
#SBATCH --error=LOS_sampling_compact-stderr.log
#SBATCH --mail-user=daniel.johnson@umontpellier.fr
#SBATCH --mail-type=TIME_LIMIT_80
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=10
#SBATCH --mem=1000
#SBATCH --partition=lupm

source ~/lenstronomyenv/bin/activate
echo "Submitting Slurm job"
python -u LOS_sampling_compact_RayGalGroup.py