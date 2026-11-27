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

from astropy.cosmology import FlatLambdaCDM
from astropy.cosmology import z_at_value
from astropy import constants as const
from astropy.io import fits
import healpy as hp
from multiprocessing import Pool, cpu_count
import pickle

import astropy.units as u

num_samples = 20000   #the number of lines of sight per supernova

################################################ Cosmology #############################################################

from astropy.cosmology import WMAP7 as cosmo
from astropy.constants import c

def chi(z):                                             #the comoving distance at redshift z
    return cosmo.comoving_distance(z).value
    
csqr = (c.value/(1e3))**2


###################################### Saving data from fits files #######################################################

path_data = '../weak_lensing_maps/'     #location of the weak lensing simulation files

# All the redshift values to be used for different depth maps
all_redshifts = ['0.200000', '0.250000', '0.300000', '0.350000', '0.450000', '0.700000', '0.950000', '1.200000', '1.450000', '1.700000', '1.950000', '3.000000','4.300000','6.900000','8.200000','9.500000']

# Filename numbers corresponding to the different depths/resolutions (2048 for full-sky, 4096 for intermediate, etc.)
nsides = ['2048', '4096', '8192']

# Worker function
def process_z(z_str):
    z_val = round(float(z_str), 2)
    chi_val = chi(z_val)

    # Choose appropriate nside
    if z_val < 0.7:
        nside = '2048'
    elif z_val < 3:
        nside = '4096'
    else:
        nside = '8192'

    filename = (
        f'catalog_boxlen2625_n4096_lcdmw7v2_00000_nside{nside}_0_lambda_normal_0.000100_z_{z_str}_homogeneous.fits'
    )

    try:
        with fits.open(path_data + filename) as hdul:
            kappa = np.array(hdul[1].data.field(0))
        kappa = kappa[kappa > -1e25]  # Mask invalid pixels
        print(f"✓ Loaded z = {z_str}")
        return z_val, chi_val, kappa

    except Exception as e:
        print(f"❌ Failed to load z = {z_str}: {e}")
        return None

# Run in parallel
if __name__ == '__main__':
    with Pool(cpu_count()) as pool:
        results = pool.map(process_z, all_redshifts)

    # Filter out failed loads
    results = [r for r in results if r is not None]

    # Unpack
    z_values, comoving_distances, kappa_maps = zip(*results)

    # Convert to lists
    z_values = list(z_values)
    comoving_distances = list(comoving_distances)
    kappa_maps = list(kappa_maps)

    print("✅ All maps loaded.")

######################################################## storing line of sight effects #########################################################

def z_from_comoving(chi_val):
    return z_at_value(cosmo.comoving_distance, chi_val * u.Mpc)

def chi(z):
    return cosmo.comoving_distance(z).value  # in Mpc

def integrand(chi_val, chi_s, z_max):
    return (chi_val * (chi_s - chi_val) / chi_s) * (1 + z_from_comoving(chi_val))
    
def empty_k(z):
    integral = quad(integrand, 0, chi(z), args=(chi(z),z))[0]
    return -(1.5*cosmo.Om0*(cosmo.H(0)**2)*integral*u.Mpc*u.Mpc/((10**(-6))*const.c**2))*u.m*u.m/u.km/u.km

def delta_mu_A(A):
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
    A_min = (1 - kappa)**(-2) #the minimum amplification (<1 for negative kappa, >1 for positive kappa)

    if tau == 0:

        def inverse_cdf(u):
            return A_min*np.ones(np.shape(u))
            
        return inverse_cdf 
    
    else:
        
        def inverse_cdf(u):
                
            omega = 1-((1-kappa)/(2*tau))*np.log(u)
            
            return A_min * omega/(np.sqrt(omega**2-1))
    
        return inverse_cdf

def sample_A_from_inverse(inverse_cdf, n_samples=1):
    u = np.random.uniform(0, 1, n_samples)     #n_samples if the number of As for a given kappa, which should be 1
    A_samples = inverse_cdf(u)
    return A_samples if n_samples > 1 else A_samples[0]

alphas = [0, 0.01, 0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.85, 1.0]

def los_effects(j):

    z_value = float(all_redshifts[j])
    
    ek = empty_k(z_value)  # precompute once

    delta_mu_distributions = []

    for alpha in alphas:
        
        dmu_list = []
    
        # Filter to valid kappa values
        valid_kappas = [k for k in kappa_maps[j] if k > -1e25]
        
        # Draw random kappas from the valid ones
        starting_kappas = random.choices(valid_kappas, k=num_samples)
    
        for kappa_d in starting_kappas:
            inverse_cdf = build_inverse_cdf(z_value, alpha, kappa_d)               
            A_sample = sample_A_from_inverse(inverse_cdf)
            dmu = delta_mu_A(A_sample)
    
            dmu_list.append(dmu)
    
        delta_mu_distributions.append(dmu_list)

    return delta_mu_distributions
    
#################################### Reading in file #######################

# --- Settings ---
output_dir = f"Data/compact_RayGalGroup2/"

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

# --- Main parallel loop ---

if __name__ == '__main__':
    os.makedirs(output_dir, exist_ok=True)

    with Pool(processes=cpu_count()) as pool:
        results = pool.map(process_system, range(0, 12))

    # Optional: print summary
    for res in results:
        print(res)