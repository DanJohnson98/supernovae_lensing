#!/bin/bash

#SBATCH --job-name='DESY5_singlechain_4importance_flatw0wa'
#SBATCH --output=DESY5_singlechain_4importance_flatw0wa-stdout.log
#SBATCH --error=DESY5_singlechain_4importance_flatw0wa-stderr.log
#SBATCH --mail-user=daniel.johnson@umontpellier.fr
#SBATCH --mail-type=TIME_LIMIT_80
#SBATCH --time=6-00:00:00
#SBATCH --ntasks=40
#SBATCH --mem=10000
#SBATCH --partition=lupm

source ~/lenstronomyenv/bin/activate
echo "Submitting Slurm job"
python -u DESY5_singlechain_4importance_flatw0wa.py