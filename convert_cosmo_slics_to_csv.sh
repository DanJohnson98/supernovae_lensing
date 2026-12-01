#!/bin/bash

#SBATCH --job-name='convert_to_csv'
#SBATCH --output=convert_to_csv-stdout.log
#SBATCH --error=convert_to_csv-stderr.log
#SBATCH --mail-user=daniel.johnson@umontpellier.fr
#SBATCH --mail-type=TIME_LIMIT_80
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=1
#SBATCH --mem=1000
#SBATCH --partition=lupm

source ~/lenstronomyenv/bin/activate
echo "Submitting Slurm job"
python -u convert_cosmo_slics_to_csv.py