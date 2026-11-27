#!/bin/bash

#SBATCH --job-name=MH_Fluid_CPL_Planck_DEST
#SBATCH -o %j-MH_Fluid_CPL_Planck_DEST.out
#SBATCH --partition=htc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=7-00:00:00
#SBATCH --mem=4G
#SBATCH --mail-user=elsa.teixeira@umontpellier.fr
#SBATCH --mail-type=ALL

# Activate environments
source /sps/lupm/eteixeir/Tools/lenv/bin/activate
source /sps/lupm/eteixeir/Scripts/lenv.sh
source /sps/lupm/eteixeir/Tools/planck/code/plc_3.0/plc-3.1/bin/clik_profile.sh

# Set threads explicitly
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Navigate to Monte Python folder
cd /sps/lupm/eteixeir/Codes/montepython_public-3-3.6

# Check environment before running
echo "Memory usage before execution:"
free -h
echo "Running with $OMP_NUM_THREADS OpenMP threads."

# Execute Monte Python
mpiexec -np 1 python montepython/MontePython.py run \
    -o chains/MH_Fluid_CPL_Planck_DEST \
    -p input/Fluid_CPL_Planck_DEST.param \
    -c covmat/base2018TTTEEE.covmat \
    -b bestfit/base2018TTTEEE.bestfit \
    --conf lens.conf \
    -f 2.4 -N 1000000 \
    -j fast --superupdate 20
