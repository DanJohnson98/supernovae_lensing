#!/bin/bash

#SBATCH --job-name=LOS_sampling_compact_allsky
#SBATCH --output=outputs/LOS_sampling_compact_allsky-stdout-%A_%a.log
#SBATCH --error=outputs/LOS_sampling_compact_allsky-stderr-%A_%a.log
#SBATCH --mail-user=daniel.johnson@umontpellier.fr
#SBATCH --mail-type=TIME_LIMIT_80
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=1          
#SBATCH --mem=32G                  # should be enough for the 12 GB kappa files
#SBATCH --array=1-38            # 
#SBATCH --partition=lupm

# Activate environment
source ~/lenstronomyenv/bin/activate

echo "Submitting Slurm job for realisation $SLURM_ARRAY_TASK_ID"

# Run Python with the realisation index passed as argument
python -u LOS_sampling_compact_allsky.py $SLURM_ARRAY_TASK_ID