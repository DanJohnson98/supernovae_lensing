# This file was written to extract delta_mu histograms for different redshifts and alphas

######################################################## Imports ##########################################################

import numpy as np
import os
import time
import corner
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import cm
import copy
import random
import scipy as sp
import scipy.integrate as integrate
from scipy.integrate import quad
import scipy.special as special
from scipy.interpolate import interp1d
from scipy.interpolate import PchipInterpolator
import sys
import csv

from astropy.cosmology import FlatLambdaCDM
from astropy.cosmology import z_at_value
from astropy import constants as const
from astropy.io import fits
import healpy as hp
from multiprocessing import Pool, cpu_count
import pickle

import astropy.units as u

num_samples = 5000   #the number of lines of sight per supernova

################################################ Cosmology #############################################################

from astropy.cosmology import WMAP9 as cosmo
from astropy.constants import c

def chi(z):                                             #the comoving distance at redshift z
    return cosmo.comoving_distance(z).value
    
csqr = (c.value/(1e3))**2

z_index = int(sys.argv[1])
path_data = '/home/masse/johnson/data/johnson/takahasi_allsky/processed_data/'

def load_file(filename):
    """Loads a pickled dictionary"""
    with open(filename, "rb") as f:
        data = pickle.load(f)  # Load the dictionary from the pickle file

    return(data)

filename = f'z{z_index}_kappas'
fname1 = os.path.join(path_data, filename)
kappas = load_file(fname1)

################################################  ########################################################

def subsample(kappas, num_samples=num_samples, seed=None):
    rng = np.random.default_rng(seed)
    sampled_kappas = rng.choice(kappas, size=num_samples, replace=False)
    return sampled_kappas

kappas = subsample(kappas)

################################################  ########################################################

# redshift lists file
redshift_data_path = '/home/masse/johnson/data/johnson/takahasi_allsky/takahasi_redshifts.csv'

def load_redshift_dict(csv_path):
    redshift_dict = {}
    with open(csv_path, newline='') as csvfile:
        reader = csv.DictReader(csvfile)  # read using column headers
        for row in reader:
            # strip "zs" from the ID and convert to integer
            idx = int(row["ID"].replace("zs", ""))
            redshift = float(row["Redshift"])
            redshift_dict[idx] = redshift
    return redshift_dict

redshift_dict = load_redshift_dict(redshift_data_path)

######################################################## storing line of sight effects #########################################################

def z_from_comoving(chi_val):
    return z_at_value(cosmo.comoving_distance, chi_val * u.Mpc)

def integrand(chi_val, chi_s, z_max):
    return (chi_val * (chi_s - chi_val) / chi_s) * (1 + z_from_comoving(chi_val))
    
def empty_k(z):
    integral = quad(integrand, 0, chi(z), args=(chi(z), z))[0]  # integral in Mpc^2
    val = -(1.5 * cosmo.Om0 * (cosmo.H(0)**2) * integral * u.Mpc * u.Mpc
            / ((10**(-6)) * const.c**2)) * u.m * u.m / u.km / u.km
    return val.to(u.dimensionless_unscaled).value  # <- float, dimensionless
    
def delta_mu_A(A):
    # Ensure plain finite float result or NaN
    A = float(A)
    if not np.isfinite(A) or A <= 0.0:
        return np.nan
    return -2.5 * np.log10(A)

def build_inverse_cdf(z_s, alpha, kappa_diffuse):
    """
    The function A(u), where A is the amplification and u is a variable with a uniform probability between 0 and 1

    z_s : source redshift
    alpha: fraction of compact sources
    kappa_diffuse: the expected convergence
    """

    ek = empty_k(z_s)     #the empty beam convergence
    Delta = -ek           #the negative of the empty beam convergence (the convergence relative to a Minkowski background)
    tau = alpha * (Delta + kappa_diffuse) 
    kappa = (1 - alpha) * kappa_diffuse - alpha * Delta   #the real kappa for a given alpha and expected kappa_diffuse from simulations 
    # Guard kappa close to 1
    if kappa >= 1.0 - 1e-12:
        kappa = 1.0 - 1e-12
    A_min = (1 - kappa)**(-2) #the minimum amplification (<1 for negative kappa, >1 for positive kappa)

    if np.isclose(tau, 0.0, rtol=0, atol=1e-14):
        def inverse_cdf(u):
            return A_min * np.ones(np.shape(u))
        return inverse_cdf
    else:
        def inverse_cdf(u):
            omega = 1.0 - ((1.0 - kappa) / (2.0 * tau)) * np.log(u)
            # ensure argument of sqrt is positive
            arg = omega**2 - 1.0
            arg = np.maximum(arg, 1e-24)
            return A_min * omega / np.sqrt(arg)
        return inverse_cdf

def sample_A_from_inverse(inverse_cdf, n_samples=1, eps=1e-15):
    u = np.random.uniform(eps, 1.0 - eps, n_samples)  # avoid 0 and 1
    A_samples = inverse_cdf(u)
    return A_samples if n_samples > 1 else A_samples[0]

alphas = [0, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]

def los_effects(j):
    #j goes from 1 to 38 inclusive

    z_value = float(redshift_dict[j])
    
    ek = empty_k(z_value)  # precompute once

    delta_mu_distributions = []

    for alpha in alphas:
        
        dmu_list = []
    
        # Filter to valid kappa values
        valid_kappas = []
        for k in kappas:
            if not np.isfinite(k):
                print(f"⚠️ Non-finite kappa detected: {k}")
            elif k <= -1e25:
                print(f"⚠️ Extreme negative kappa detected: {k}")
            elif k >= 1.0 - 1e-6:
                print(f"⚠️ Kappa too close to/above 1: {k}")
            else:
                valid_kappas.append(k)
                
        # Draw random kappas from the valid ones
        starting_kappas = random.choices(valid_kappas, k=num_samples)
    
        for kappa_d in starting_kappas:
            inverse_cdf = build_inverse_cdf(z_value, alpha, kappa_d)               
            A_sample = sample_A_from_inverse(inverse_cdf)
            dmu = delta_mu_A(A_sample)
            if np.isfinite(dmu):          # <- keep only finite values
                dmu_list.append(dmu)
            else:
                print('warning!!!')
    
        delta_mu_distributions.append(dmu_list)

    return delta_mu_distributions
    
#################################### Reading in file #######################

# --- Settings ---
output_dir = f"Data/compact_takahasi/"

# --- Worker function ---
def process_system(j):
    
    output_path = f"{output_dir}Histogram_compact_{j}"

    if os.path.exists(output_path):
        return f"Skipped {j} (already exists)"
    
    sampled_effect = los_effects(j)

    print(f'finished sampling {j}')
    
    with open(output_path, "wb") as f:
        pickle.dump(sampled_effect, f, protocol=pickle.HIGHEST_PROTOCOL)

    return f"✔ Done {j}"

results = process_system(z_index)
