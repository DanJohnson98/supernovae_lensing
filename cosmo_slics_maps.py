"""Native COSMO-SLICS convergence maps and the sampler's magnitude convention."""

from pathlib import Path

import numpy as np


default_maps_dir = Path('/home/masse/johnson/data/johnson/cosmo-SLICS')
native_map_pixels = 7745
invalid_kappa = -1e25


def load_convergence_map(maps_dir, realisation, lens_label, *, pixels=native_map_pixels):
    path = maps_dir / realisation / f'{lens_label}kappa_weight.dat_LOS_cone1'
    with path.open('rb') as file:
        raw = np.fromfile(file, dtype=np.float32)
    if raw.size != pixels**2:
        raise ValueError(f'{path}: expected {pixels**2} pixels, found {raw.size}')
    raw *= 64.0
    return raw.reshape(pixels, pixels)


def delta_mu(kappa):
    A = (1 - np.asarray(kappa))**(-2)
    return -2.5 * np.log10(A)
