#!/bin/bash

#SBATCH --job-name='DESY5_LOS_sampling'
#SBATCH --output=DESY5_LOS_sampling-stdout.log
#SBATCH --error=DESY5_LOS_sampling-stderr.log
#SBATCH --mail-user=daniel.johnson@umontpellier.fr
#SBATCH --mail-type=TIME_LIMIT_80
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=64
#SBATCH --mem=1000
#SBATCH --partition=lupm

source ~/lenstronomyenv/bin/activate
echo "Submitting Slurm job"
python -u DESY5_LOS_sampling.py