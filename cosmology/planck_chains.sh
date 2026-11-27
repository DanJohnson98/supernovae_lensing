
#define paths
MP=/home/masse/johnson/project/Lensing_work/cosmology/montepython_public
PROJECT=/home/masse/johnson/project/Lensing_work/supernovae_lensing/cosmology

python $MP/montepython/MontePython.py run \           #default script (don't change)
    -o $PROJECT/chains/data_name/run1 \               #where to output chains
    -c covmat/base2018TTTEEE.covmat \                 #starting covariance matrix (Planck for 1st run, results for 2nd)
    -b bestfit/base2018TTTEEE.bestfit \               #starting best fit values (Planck for 1st run, results for 2nd) 
    -p $PROJECT/parameter_files/example.param \       #input parameter file location
    --conf $MP/default.conf \                         #location of config file, tells code where to find class, planck etc
    -f 2.4 -N 100 \                                   #f is jumping factor (basically the step size), N is chain length
    -j fast --superupdate 20                          #don't change (when to update covariance matrices, either 20 or 0)