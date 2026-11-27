# This file was written to extract delta mu histograms from the kappa files saved from Takahasi allsky simulations

######################################################## Imports ##########################################################

import numpy as np
import os
import sys
import random
import csv
import pickle
from multiprocessing import Pool, cpu_count

import matplotlib.pyplot as plt
from astropy.cosmology import WMAP9 as cosmo

################################################ Settings ###############################################################

num_samples = 250000 # number of lines of sight per supernova
z_index = int(sys.argv[1])
path_data = '/home/masse/johnson/data/johnson/takahasi_allsky/processed_data/'

################################################ Cosmology ############################################################

def chi(z):
    """Comoving distance at redshift z."""
    return cosmo.comoving_distance(z).value

################################################ Map loading ###########################################################

def load_file(filename):
    """Loads a pickled dictionary"""
    with open(filename, "rb") as f:
        data = pickle.load(f)  # Load the dictionary from the pickle file

    return(data)

filename = f'z{z_index}_kappas'
fname1 = os.path.join(path_data, filename)
kappas = load_file(fname1)

################################################ Δμ computation ########################################################

def delta_mu(kappas):
    kappas = np.asarray(kappas)
    A = (1 - kappas)**(-2)
    return -2.5 * np.log10(A)

def subsample_and_delta_mu(kappas, num_samples=num_samples, seed=None):
    rng = np.random.default_rng(seed)
    sampled_kappas = rng.choice(kappas, size=num_samples, replace=False)
    return sampled_kappas, delta_mu(sampled_kappas)


sampled_kappas, delta_mus = subsample_and_delta_mu(kappas)

results = {'sampled_kappas':sampled_kappas,
           'delta_mus':delta_mus}

# Save results
output_dir = "Data/takahasi_allsky/"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, f"z{z_index}_results")
    
with open(output_path, "wb") as f:
    pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    
print(f"✔ Done with {z_index}")