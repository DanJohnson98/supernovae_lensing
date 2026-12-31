#!/bin/bash

#SBATCH --job-name=LOS_sampling_euclid
#SBATCH --output=LOS_sampling_euclid-%A_%a.log
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --array=0-137%10
#SBATCH --partition=lupm

set -e
source ~/lenstronomyenv/bin/activate
python -u LOS_sampling_euclid.py "$SLURM_ARRAY_TASK_ID" "$@"
