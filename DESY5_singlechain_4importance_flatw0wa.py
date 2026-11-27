#in this file, we are obtaining cosmological constraints for the DESY5 dataset without correcting line-of-sight effects. The idea is that we will then use this as a foundation for importance sampling. In this file, we will save a number of pair OmegaM, w0 and wa values, which will serve as the parameter space which we will then explore for a dataset with beta values which are altered by the line of sight. Importantly, we will also save the corresponding beta values, so we don't have to recalculate these each time. For w0waCDM cosmology

############################################### some useful parameters ############################################

time = '7-00:00:00'               #time allocated to the chains
ntasks = 40                       #should be the number of CPUs
mem = '5000'                      #memory allocation for each run
file_path = '../cosmology/sn_data/DESY5/DES-SN5YR_HD.csv'    #the filename containing the data
cosmo_name = 'flatw0wa'           #the cosmological model
flat = True                       #whether we want to impose a flat universe 

nwalkers = 32                     #number of walkers
nsteps = 2000                    #number of steps in the chain
nburn = 200                     #burn-in period

############################################## imports ################################################# 

import numpyro
numpyro.set_platform('cpu')
core_num = 40
numpyro.set_host_device_count(core_num)
import numpy as np
import jax.numpy as jnp
from jax import lax
import jax
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median, init_to_uniform
from scipy.special import roots_legendre
import matplotlib.pyplot as plt
import corner
import pandas as pd
import arviz as az

from multiprocessing import Pool
from astropy.io import fits
import healpy as hp
import copy
import random
import os
import time
import corner
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import cm
import scipy as sp
import scipy.integrate as integrate
from scipy.integrate import quad
import scipy.special as special
from scipy.interpolate import interp1d
from scipy.interpolate import PchipInterpolator

import pickle

############################# Reading in the DESY5 dataset parameters ########################################

# --- Read data ---
file_path = f"../cosmology/sn_data/DESY5/DES-SN5YR_HD.csv"
df = pd.read_csv(file_path)

zHD = df['zHD'].to_numpy()
muO = df['MU'].to_numpy()
muerr = df['MUERR_FINAL'].to_numpy()

################################################# The sampling function ######################################################################

class CosmologyModel:
    def __init__(self):
        # Cosmological parameters
        self.Omegam_true = 0.3156
        self.Omegak_true = 0.0  # Flat universe
        self.w0_true = -1.0
        self.wa_true = 0.0
        self.integrate = self.nth_order_quad(20)

    ####### Normalised Hubble parameter #######

    def func(self, z, Omegam, Omegak, w0, wa):
        # Normalized Hubble parameter E(z)
        Omegal = 1 - Omegam - Omegak #different energy contributions must add to 1        
        w_z = w0 + wa * z / (1 + z) #cpl parameterisation of the DE equation of state
        return (Omegam * (1 + z)**3 + Omegak * (1 + z)**2 + Omegal * (1 + z)**(3 * (1 + w_z)))**-0.5 #the (inverse) dimensionless Hubble parameter

    ####### integration function #######
    
    def nth_order_quad(self, n=20):     #a numerical definite integrator for a function from a to b - faster and better suited to JAX than quad
        xval, weights = map(jnp.array, roots_legendre(n))
        xval = xval.reshape(-1, 1)
        weights = weights.reshape(-1, 1)

        def integrate(func, a, b, *args):
            return 0.5 * (b - a) * jnp.sum(
                weights * func(0.5 * ((b - a) * xval + (b + a)), *args),
                axis=0
            )
        return integrate

    ####### Luminosity distance calculations (check units!!!) #######
    
    def Dplus(self, Omegak, Es, zs):
        sqrt_ok = jnp.sqrt(jnp.abs(Omegak))
        Ds = (1 + zs) * jnp.sinh(sqrt_ok * Es) / sqrt_ok 
        return Ds

    def Dminus(self, Omegak, Es, zs):
        sqrt_ok = jnp.sqrt(jnp.abs(Omegak))
        Ds = (1 + zs) * jnp.sin(sqrt_ok * Es) / sqrt_ok
        return Ds

    def Dflat(self, Es, zs):
        Ds = (1 + zs) * Es 
        return Ds

    def compute_distances(self, zs, Omegam, Omegak, w0, wa):
        Es = self.integrate(self.func, 0, zs, Omegam, Omegak, w0, wa)
    
        Ds = lax.cond(
            Omegak > 0,
            lambda _: self.Dplus(Omegak, Es, zs),
            lambda _: lax.cond(
                Omegak < 0,
                lambda _: self.Dminus(Omegak, Es, zs),
                lambda _: self.Dflat(Es, zs),
                None
            ),
            None
        )
        
        return Ds  #units of c/H0
    
    ####### Inference function #######
    
    def run_inference(self, z_s, mu_obs, sigma_mu):

        ### computing the likelihood ###
        def Ein_M_mu(z_s, mu_obs, sigma_mu):
            
            # Priors
            w0 = numpyro.sample('w0', dist.Uniform(-15.0, 2.0))
            wa = numpyro.sample('wa', dist.Uniform(-15, 2.5))
            Omegam = numpyro.sample('Omegam', dist.Uniform(0.00, 1.0))
            Omegak_val = 0.0 if flat else numpyro.sample('Omegak', dist.Uniform(-0.01, 0.01))

            # Impose the constraint w0 + wa <= 0
            numpyro.factor('constraint', jnp.where(w0 + wa <= 0, 0.0, -jnp.inf))

            # Compute model-predicted distances
            Ds = self.compute_distances(z_s, Omegam, Omegak_val, w0, wa)

            Delta = numpyro.sample('Delta', dist.Uniform(-0.5, 0.5))  # Nuisance parameter (mag)

            # Compute model-predicted mu
            mu_model = 5 * jnp.log10(Ds) + 25 + Delta

            # Save beta_model using numpyro.deterministic (ensures proper tracing behavior)
            numpyro.deterministic("mu_model", mu_model)

            # Likelihood
            numpyro.sample('mu_obs', dist.Normal(mu_model, sigma_mu), obs=mu_obs)

        ### doing the sampling ###

        #defining the sampler
        sampler = MCMC(
            NUTS(Ein_M_mu, init_strategy=init_to_median(), target_accept_prob=0.99),   #be careful of setting target_accept_prob too low
            num_warmup=nburn,
            num_samples=nsteps,
            num_chains=core_num,
            progress_bar=True)#,
            # chain_method='vectorized'
        # )

        #running the sampler
        sampler.run(jax.random.PRNGKey(0), z_s=z_s, mu_obs=mu_obs, sigma_mu=sigma_mu)

        #extracting the samples
        samples = sampler.get_samples()
        
        # Convert samples to DataFrame and handle fixed parameters
        samples_dict = {
            'w0': samples['w0'],
            'wa': samples['wa'],
            'Omegam': samples['Omegam'],
            'Delta': samples['Delta']#,
            #'beta_model': samples['beta_model']
        }
        if not flat:
            samples_dict['Omegak'] = samples['Omegak']

        samples_df = pd.DataFrame(samples_dict)
        inf_data = az.from_numpyro(sampler)

        return inf_data, samples_df

model = CosmologyModel()

###################################### running the chains ##############################################

inf_data, samples_df = model.run_inference(zHD, muO, muerr)

# # Extract `mu_model` values after MCMC run
mu_samples = inf_data.posterior['mu_model'].values
mus_concrete = jax.device_get(mu_samples)           # Shape: (chains, steps, data_points)

from itertools import chain

# # Flatten the list of lists (chains and steps)
# flattened = list(chain.from_iterable(mus_concrete))

# Reshape to combine chains and steps: (chains * steps, data_points)
flattened = mus_concrete.reshape(-1, mus_concrete.shape[-1])

# Save `mu` as concrete NumPy arrays
try:
    with open("Data/mu_"+str(cosmo_name), "wb") as f:
        pickle.dump(flattened, f, protocol=pickle.HIGHEST_PROTOCOL)
except Exception as ex:
    print("Error during pickling object (Possibly unsupported):", ex)

# Save the samples for later analysis
samples_df.to_csv(f'Data/DESY5/samples/samples_df_' + str(cosmo_name) +  'singlechain.csv', index=False)
az.to_netcdf(inf_data, 'Data/inference_data_' + str(cosmo_name) +  'singlechain.nc')

print(f'divergences: {inf_data.sample_stats.diverging.values.sum()}')

# az.summary with conditional handling for Omegak
if not flat:
    summary = az.summary(inf_data, stat_focus='median', var_names=["w0", "wa", "Omegam", "Omegak", "Delta"])
else:
    summary = az.summary(inf_data, stat_focus='median', var_names=["w0", "wa", "Omegam", "Delta"])
print(summary)




