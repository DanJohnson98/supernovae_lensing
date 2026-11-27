# This file was written to extract delta mu histograms from the various kappa maps of the COSMO-SLICS dataset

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

num_samples = 100000 # number of lines of sight per supernova
path_data = '/home/masse/johnson/data/johnson/cosmo-SLICS/'


# names of the subfolders (different cosmological parameter realisations)
realisations = [
    '00','01','02','03','04','05','06','07','08','09',
    '10','11','12','13','14','15','16','17','18','19',
    '20','21','22','23','24','FID']


# redshift lists file
redshift_data_path = 'Data/COSMO-SLICS/COSMO-SLICS_redshifts.csv'

# map size
npix = 7745

################################################ Cosmology #############################################################


def chi(z):
    """Comoving distance at redshift z."""
    return cosmo.comoving_distance(z).value


###################################### Load redshift lists ############################################################


def load_all_redshifts(csv_path):
    with open(csv_path, newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=';')
        return [[r.strip() for r in row if r.strip()] for row in reader]

redshift_lists = load_all_redshifts(redshift_data_path)

def get_redshift_strings_from_row(all_redshifts, row_index):
    if 0 <= row_index < len(all_redshifts):
        return all_redshifts[row_index]
    raise IndexError(f"Row {row_index} out of range (0 to {len(all_redshifts)-1})")

################################################ Map loading ###########################################################


def process_redshift(z_index, z_names, realisation_index):
    """Load and process a single redshift map."""
    z_name = z_names[z_index]
    z_val = float(z_name)
    chi_val = chi(z_val)
    
    
    filename = f'{realisations[realisation_index]}/{z_name}kappa_weight.dat_LOS_cone1'
    fname1 = os.path.join(path_data, filename)
    
    
    try:
        with open(fname1, 'rb') as f1:
            data_bin = np.fromfile(f1, dtype=np.float32)
            map = np.reshape(data_bin, [npix, npix])
    
    
        map *= 64.0
        kappa = map.flatten()
        kappa = kappa[kappa > -1e25] # Mask invalid pixels
    
        return z_val, chi_val, kappa
    
    except Exception as e:
        print(f"❌ Failed to load z = {z_val}: {e}")
        return None


def run_all_redshifts(z_names, realisation_index):
    with Pool(cpu_count()) as pool:
        results = pool.starmap(
            process_redshift,
            [(i, z_names, realisation_index) for i in range(len(z_names))]
        )


    results = [r for r in results if r is not None]
    if results:
        z_vals, chi_vals, kappa_maps = zip(*results)
        return list(z_vals), list(chi_vals), list(kappa_maps)
    else:
        return [], [], []

################################################ Δμ computation ########################################################


def delta_mu(kappas):
    kappas = np.asarray(kappas)
    A = (1 - kappas)**(-2)
    return -2.5 * np.log10(A)


def process_delta_mu(z_index, kappa_maps, z_names, num_samples, seed=None):
    z_name = z_names[z_index]
    z_value = float(z_name)
    

    rng = np.random.default_rng(seed)
    all_kappas = kappa_maps[z_index]
    kappas = rng.choice(all_kappas, size=num_samples, replace=True)
    dmu_list = delta_mu(kappas)
    
    
    print(f"✓ Computed Δμ for z = {z_value}")
    return {'sampled_kappas':kappas,
       'delta_mus':dmu_list}

    
def run_all_delta_mu(kappa_maps, z_names, num_samples):
    with Pool(cpu_count()) as pool:
        results = pool.starmap(
            process_delta_mu,
            [(i, kappa_maps, z_names, num_samples, i) for i in range(len(z_names))]
            )
        
    
    results = [r for r in results if r is not None]
    return results


################################################ Main ##################################################################


if __name__ == "__main__":
    realisation_index = int(sys.argv[1])
    z_names = get_redshift_strings_from_row(redshift_lists, realisation_index)
    
    print(f"▶ Starting realisation {realisations[realisation_index]}")
    
    # Load maps
    z_vals, chi_vals, kappa_maps = run_all_redshifts(z_names, realisation_index)
    print(f"✅ Loaded {len(kappa_maps)} maps for {realisations[realisation_index]}")
    
    # Compute Δμ distributions
    delta_mu_distributions = run_all_delta_mu(kappa_maps, z_names, num_samples)
    print(f"✅ Computed Δμ distributions for {len(delta_mu_distributions)} redshifts")
    
    # Save results
    output_dir = "Data/COSMO-SLICS"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{realisations[realisation_index]}_results")
    
    with open(output_path, "wb") as f:
        pickle.dump(delta_mu_distributions, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"✔ Done with {realisations[realisation_index]}")