# This file was written to simulate a specific line of sight corresponding to each of the DESY5 supernovae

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

n_iterations = 5000   #the number of lines of sight per supernova

################################################ Cosmology #############################################################

from astropy.cosmology import WMAP7 as cosmo
from astropy.cosmology import z_at_value
from astropy.constants import c

def chi(z):                                             #the comoving distance at redshift z
    return cosmo.comoving_distance(z).value
    
csqr = (c.value/(1e3))**2

####################################### Monte Carlo Integrator ##############################################################

warning_level = 10
num_batches = 1

def monte_carlo_integrate(func, bounds, num_samples= int(1e4), confidence=0.95):
    """
    Monte Carlo integration over a given domain with error estimation.
    
    Parameters:
    - func (callable): The function to integrate. NB it needs to accept an array as input
                       for integration over multiple dimensions.
    - bounds (list of tuples): Integration bounds [(a1, b1), (a2, b2), ...].
                                For 1D, use [(a, b)].
    - num_samples (int): Number of random samples to use to achieve a 10% error (adjusted via desired_precision)
    - confidence (float): Confidence level for the error estimate (default is 0.95) (this is something ChatGPT
                             recommended when I was figuring out how to estimate the error)
    
    Returns:
    - tuple: (float, float) Estimated value of the integral and its error.
    """

    nsamp_use = num_samples
    
    batch_size = nsamp_use // num_batches  # Size of each batch
    
    # Determine the dimensionality and the volume of the integration domain
    dim = len(bounds)
    volumes = [b - a for a, b in bounds]
    total_volume = np.prod(volumes)
    rng = np.random.default_rng()

    integral_estimates = []
    variance_estimates = []

    for _ in range(num_batches):
        # Generate random samples within bounds
        samples = np.array([rng.uniform(low=a, high=b, size=batch_size) for a, b in bounds])
        values = func(samples)
        
        # Compute batch integral estimate
        batch_integral = total_volume * np.mean(values)
        integral_estimates.append(batch_integral)

        # Compute batch variance
        if values.size > 1:
            batch_variance = np.var(values, ddof=1)  # Sample variance
        else:
            batch_variance = 0
            print("Error! Too few values")

        variance_estimates.append(batch_variance)

    # Compute final integral estimate
    final_integral = np.mean(integral_estimates)
    
    # Compute variance across batches
    final_variance = np.mean(variance_estimates) / num_batches  # Reduce variance as we take average
    std_error = total_volume * np.sqrt(final_variance / nsamp_use)
    
    # Compute the confidence interval using the normal distribution
    # z = norm.ppf(1 - (1 - confidence) / 2)  # z-score for the confidence level
    z = 1        
    error = z * std_error
    if final_integral != 0:
        if np.abs(error/final_integral) > warning_level:
            print("WARNING: integration error = " + str(int(100 * np.abs(error/final_integral))) + "%")
    
    return final_integral, error


###################################### Saving data from fits files #######################################################

path_data = '../weak_lensing_maps/'     #location of the weak lensing simulation files

# Defining the redshift maps and values for the three depths (full-sky, intermediate, deep)
map_redshifts_fullsky = ['0.200000', '0.250000', '0.300000', '0.350000', '0.450000']        #strings
mapvals_redshifts_fullsky = [0.2, 0.25, 0.3, 0.35, 0.45]                                    #values

map_redshifts_intermediate = ['0.700000', '0.950000', '1.200000', '1.450000', '1.700000', '1.950000']    #strings
mapvals_redshifts_intermediate = [0.7, 0.95, 1.2, 1.45, 1.7, 1.95]                                       #values

map_redshifts_deep = ['3.000000','4.300000','6.900000','8.200000','9.500000']        #strings
mapvals_redshifts_deep = [3, 4.3, 6.9, 8.2, 9.5]                                     #values

maps = [map_redshifts_fullsky, map_redshifts_intermediate, map_redshifts_deep]
mapvals = [mapvals_redshifts_fullsky, mapvals_redshifts_intermediate, mapvals_redshifts_deep]

# All the redshift values to be used for different depth maps
all_redshifts = ['0.200000', '0.250000', '0.300000', '0.350000', '0.450000', '0.700000', '0.950000', '1.200000', '1.450000', '1.700000', '1.950000', '3.000000','4.300000','6.900000','8.200000','9.500000']

# Filename numbers corresponding to the different depths/resolutions (2048 for full-sky, 4096 for intermediate, etc.)
filename_numbers = ['2048', '4096', '8192']

# Worker function
def process_map(task):
    i, j = task
    depth = i
    redshift_str = maps[depth][j]
    nside_in = int(filename_numbers[depth])
    is_downsampled = depth > 0

    # Initialize dictionary for results
    result = {'depth': depth, 'index': j}

    try:
        # Process convergence
        fname_kappa = f'catalog_boxlen2625_n4096_lcdmw7v2_00000_nside{filename_numbers[depth]}_0_lambda_normal_0.000100_z_{redshift_str}_homogeneous.fits'
        with fits.open(path_data + fname_kappa) as hdul:
            kappa = np.array(hdul[1].data.field(0))
        result['kappa'] = hp.ud_grade(kappa, nside_out=2048) if is_downsampled else kappa

        print(f"✓ Processed redshift {redshift_str} for depth {depth+1}")
        return result

    except Exception as e:
        print(f"❌ Error processing redshift {redshift_str} at depth {depth+1}: {e}")
        return None

print('Beginning to read files')

# Main script
if __name__ == '__main__':
    import multiprocessing

    # Create task list
    tasks = [(i, j) for i in range(3) for j in range(len(maps[i]))]

    # Prepare storage
    all_convergences = [[] for _ in range(3)]
    print('beginning to run in parallel')
    
    # Run in parallel
    with Pool(processes=cpu_count()) as pool:
        results = pool.map(process_map, tasks)

    # Fill results into appropriate depth/index
    for res in results:
        if res is None:
            continue
        d = res['depth']
        idx = res['index']
        while len(all_convergences[d]) <= idx:
            all_convergences[d].append(None)
        all_convergences[d][idx] = res['kappa']

print("All data loaded and downsampled.")

################################################ Finding usable indices ###########################################################

print('Preparing to find usable indices...')

# Function to extract non-empty indices for a given depth
def find_non_empty_indices(depth_index):
    print(f"Checking depth {depth_index}...")
    first_map = all_convergences[depth_index][0]
    non_empty_indices = [j for j, val in enumerate(first_map) if val > -1e25]
    return (depth_index, non_empty_indices)

# Main block
if __name__ == '__main__':
    # Run the function in parallel across depths
    with Pool(processes=min(cpu_count(), len(all_convergences))) as pool:
        results = pool.map(find_non_empty_indices, range(len(all_convergences)))

    # Sort and unpack results
    indices_los = [None] * len(all_convergences)
    for depth_index, non_empty in results:
        indices_los[depth_index] = non_empty
        
print("Non-empty pixel indices for all depths have been computed.")

def find_map_index(z):

    if z < 0.45:
        return 0
    elif z < 1.95:
        return 1
    elif z < 9.5:
        return 2
        
    else:
        print(f"Invalid redshift!! Redshifts must be less than 9.5")
        return None

######################################################## storing line of sight effects #########################################################

def los_effects(z_source):

    #map_index = find_map_index(z_source) 
    if z_source < 1.95:
        map_index = 1             #this ensures that we don't have any systematics coming from the fact that our apertures are getting larger with higher redshifts
    else: 
        print('ERROR! Redshift too high')
    
    # Random valid LOS index
    index_los = random.choice(indices_los[map_index])

    # Collect relevant convergence and comoving distance data

    comoving2interpolate = [0]
    
    convergence2interpolate = [0]
    convergenceproduct2interpolate = [0]

    for i in range(map_index + 1):
        for j in range(len(maps[i])):
            
            comoving2interpolate.append(chi(mapvals[i][j]))
            
            convergence2interpolate.append(all_convergences[i][j][index_los])
            convergenceproduct2interpolate.append(chi(mapvals[i][j]) * all_convergences[i][j][index_los])

    # Interpolated function (can switch to CubicSpline for performance)
    convergence_interpolated_product = PchipInterpolator(comoving2interpolate, convergenceproduct2interpolate)

    # Calculate os  term
    kappa_os = convergence_interpolated_product(chi(z_source)) / chi(z_source)

    return kappa_os
    
#################################### Reading in file #######################

import pandas as pd

# --- Read data ---
file_path = f"../cosmology/sn_data/DESY5/DES-SN5YR_HD.csv"
df = pd.read_csv(file_path)

#zHD is the Hubble-diagram redshift to be used

# --- Settings ---
output_dir = f"Data/DESY5/"
iterations = n_iterations  # or whatever number you're using
min_supernova, max_supernova = 0, len(df)  # Adjust if you're only processing a subset

# --- Worker function ---
def process_system(j):
    try:
        output_path = f"{output_dir}DESY5_{j}"

        if os.path.exists(output_path):
            return f"Skipped {j} (already exists)"

        sampled_effect = [los_effects(df['zHD'][j]) for _ in range(iterations)]

        with open(output_path, "wb") as f:
            pickle.dump(sampled_effect, f, protocol=pickle.HIGHEST_PROTOCOL)

        return f"✔ Done {j}"
    
    except Exception as e:
        return f"❌ Error on {j}: {e}"

# --- Main parallel loop ---
if __name__ == '__main__':
    os.makedirs(output_dir, exist_ok=True)

    with Pool(processes=cpu_count()) as pool:
        results = pool.map(process_system, range(min_supernova, max_supernova))

    # Optional: print summary
    for res in results:
        print(res)