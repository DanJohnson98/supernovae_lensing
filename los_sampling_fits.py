"""Sample convergence maps for the non-compact Euclid and RayGalGroup jobs."""

import pickle

import numpy as np
from astropy.io import fits

from cosmo_slics_maps import delta_mu, invalid_kappa


def sample_map(map_path, output_path, source_redshift, *, column, num_samples, seed):
    """Sample a single FITS plane with replacement, as in the COSMO-SLICS job."""
    if num_samples <= 0:
        raise ValueError('num_samples must be positive')

    with fits.open(map_path, memmap=True) as hdul:
        values = hdul[1].data.field(column).ravel()
        valid = np.isfinite(values) & (values > invalid_kappa) & (values != 1)
        if not valid.any():
            raise ValueError(f'{map_path}: no valid convergence pixels')
        rng = np.random.default_rng(seed)
        sampled = rng.choice(values[valid], size=num_samples, replace=True)

    result = dict(sampled_kappas=sampled, delta_mus=delta_mu(sampled),
                  source_redshift=source_redshift)
    if not np.isfinite(result['delta_mus']).all():
        raise ValueError(f'{map_path}: sampled convergence produced non-finite magnitude shifts')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as file:
        pickle.dump(result, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved {num_samples} sightlines at source z={source_redshift:g} to {output_path}')
