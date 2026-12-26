"""Audit continuous and discrete empty-beam bounds at COSMO-SLICS source redshifts.

This diagnostic never relabels, rescales or clips the simulation samples.
"""

################################################ Imports ################################################

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from astropy.cosmology import FlatwCDM
from scipy.optimize import brentq

from convert_cosmo_slics_to_csv import (
    default_z_planes_dir, load_all_redshifts, load_source_redshifts, realisations,
    validate_csv_redshifts, validate_result_redshifts,
)
from fit_cosmo_slics import empty_beam_delta_mu, load_cosmologies


################################################ Plane geometry #########################################

def plane_geometry(z_label, cosmo, source_redshift, slab_width=252.5):
    """Calculate candidate slab bounds using the checkpoint source redshift."""
    if not np.isfinite(z_label) or not 0 < z_label <= 4:
        raise ValueError('Expected a positive filename redshift no larger than four')
    if not np.isfinite(slab_width) or slab_width <= 0:
        raise ValueError('Expected a positive finite slab width')
    if not np.isfinite(source_redshift) or source_redshift <= z_label:
        raise ValueError('Expected source redshift behind the lens label')
    model = FlatwCDM(H0=100*cosmo['h'], Om0=cosmo['OM'], w0=cosmo['w0'], Tcmb0=0)

    def distance(z):
        return model.comoving_distance(z).value * cosmo['h']

    def redshift(chi):
        return brentq(lambda z: distance(z)-chi, 0, 20, xtol=1e-12)

    chi_label = distance(z_label)
    n = max(1, int(np.rint(chi_label / slab_width + 0.5)))
    chi_s = distance(source_redshift)
    centres = (np.arange(n)+0.5)*slab_width
    z_lens = np.array([redshift(chi) for chi in centres])
    prefactor = 1.5 * cosmo['OM'] / (299792.458/100)**2
    weights = prefactor * (1+z_lens) * centres * (1-centres/chi_s) * slab_width

    # Candidate Simpson weights, without the optional growth correction in
    # newer upstream versions. These are NOT claimed to be the cluster build.
    boundaries = np.arange(n+1)*slab_width
    z_boundary = np.array([redshift(chi) for chi in boundaries])
    edge_weights = prefactor * (1+z_boundary) * boundaries * (1-boundaries/chi_s) * slab_width
    K_midpoint = weights.sum()
    K_simpson = np.sum((edge_weights[:-1]+4*weights+edge_weights[1:])/6)
    e_source = empty_beam_delta_mu(source_redshift, cosmo['OM'], cosmo['w0'])
    K_source = np.expm1(np.log(10)/5*e_source)
    return dict(redshift_label=z_label, candidate_n_slabs=n, source_redshift=source_redshift,
                K_source=K_source, K_midpoint=K_midpoint, K_simpson=K_simpson,
                midpoint_over_source=K_midpoint/K_source,
                endpoint_source=e_source,
                endpoint_midpoint=5*np.log1p(K_midpoint)/np.log(10),
                endpoint_simpson=5*np.log1p(K_simpson)/np.log(10))


################################################ Sample audits ##########################################

def load_samples(data_dir, realisation, redshifts, input_format, source_redshifts):
    if len(redshifts) != len(source_redshifts):
        raise ValueError(f'{realisation}: lens and source redshift counts do not match')
    if input_format == 'pickle':
        path = data_dir / f'{realisation}_results'
        with open(path, 'rb') as file:
            data = pickle.load(file)  # Only load trusted simulation products.
        if len(data) != len(redshifts):
            raise ValueError(f'{path}: wrong number of redshift entries')
        for i, entry in enumerate(data):
            validate_result_redshifts(entry, redshifts[i], source_redshifts[i], path)
            yield entry['sampled_kappas'], entry['delta_mus']
    elif input_format == 'csv':
        path = data_dir / f'{realisation}_results.csv'
        with open(path, newline='') as file:
            header = next(csv.reader(file))
            names = ['redshift_index', 'redshift', 'sampled_kappas', 'delta_mus']
            if 'lens_redshift' in header:
                names.append('lens_redshift')
            columns = [header.index(key) for key in names]
            data = dict(zip(names, np.loadtxt(file, delimiter=',', usecols=columns, unpack=True, ndmin=2)))
            indices, kappas, delta_mus = data['redshift_index'], data['sampled_kappas'], data['delta_mus']
        if not np.array_equal(np.unique(indices), np.arange(len(redshifts))):
            raise ValueError(f'{path}: redshift indices disagree with the metadata')
        for i in range(len(redshifts)):
            selected = indices == i
            validate_csv_redshifts(header, data, selected, i, redshifts, source_redshifts, path)
            yield kappas[selected], delta_mus[selected]
    else:
        raise ValueError(f'Unknown sample input format: {input_format!r}; expected pickle or csv')


def sample_diagnostics(kappas, delta_mus, geometry):
    kappas, delta_mus = np.asarray(kappas, dtype=float), np.asarray(delta_mus, dtype=float)
    if (kappas.ndim != 1 or kappas.shape != delta_mus.shape or not kappas.size
            or not np.isfinite(kappas).all() or not np.isfinite(delta_mus).all()
            or np.any(kappas == 1)):
        raise ValueError('Need matching finite 1D sample arrays with kappa != 1')
    expected = 5*np.log10(np.abs(1-kappas))
    result = dict(n_samples=kappas.size, kappa_min=kappas.min(), kappa_mean=kappas.mean(),
                  kappa_std=kappas.std(), kappa_q001=np.quantile(kappas, 0.001),
                  kappa_q01=np.quantile(kappas, 0.01), kappa_median=np.median(kappas),
                  n_kappa_ge_one=int(np.sum(kappas >= 1)),
                  max_abs_dmu_residual=np.max(np.abs(delta_mus-expected)))
    for name in ('source', 'midpoint', 'simpson'):
        K = geometry['K_'+name]
        result['n_kappa_below_'+name] = int(np.sum(kappas < -K))
    # A sensitivity check for the sampler's map *= 64.0, not a proposed correction.
    result['n_below_source_if_divide_64'] = int(np.sum(kappas/64 < -geometry['K_source']))
    result['min_over_midpoint_bound'] = -kappas.min()/geometry['K_midpoint']
    return result


def run(data_dir, output_dir, input_format='pickle', selected=None, slab_width=252.5,
        z_planes_dir=default_z_planes_dir):
    selected = realisations if selected is None else selected
    if not selected or len(set(selected)) != len(selected) or any(r not in realisations for r in selected):
        raise ValueError('Select distinct realisation IDs from 00 to 24 and FID')
    cosmologies = load_cosmologies(data_dir)
    redshift_lists = load_all_redshifts(data_dir / 'COSMO-SLICS_redshifts.csv')
    if len(redshift_lists) != len(realisations):
        raise ValueError('Expected 26 redshift metadata rows')
    rows = []
    for name in selected:
        redshifts = np.array(redshift_lists[realisations.index(name)], dtype=float)
        if not redshifts.size or len(np.unique(redshifts)) != len(redshifts):
            raise ValueError(f'{name}: empty or duplicated redshift metadata')
        sources = load_source_redshifts(z_planes_dir, name, redshifts)
        geometries = [plane_geometry(z, cosmologies[name], source, slab_width)
                      for z, source in zip(redshifts, sources)]
        data = load_samples(data_dir, name, redshifts, input_format, sources)
        for i, ((kappas, delta_mus), geometry) in enumerate(zip(data, geometries)):
            diagnostics = sample_diagnostics(kappas, delta_mus, geometry)
            rows.append(dict(realisation=name, redshift_index=i, **geometry, **diagnostics))
            if diagnostics['max_abs_dmu_residual'] > 5e-6:
                print(f"WARNING: {name}, source z={sources[i]}: "
                      f"max magnitude inconsistency={diagnostics['max_abs_dmu_residual']:.3g}")
        print(f'Audited {name}: {len(redshifts)} maps', flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'empty_beam_audit.csv'
    with open(path, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved diagnostic hypotheses to {path}; input data are unchanged')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('Data', 'COSMO-SLICS'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--input-format', choices=('pickle', 'csv'), default='pickle',
                        help='Sample input format (default: pickle; only load trusted pickles)')
    parser.add_argument('--realisations', nargs='+', choices=realisations, default=realisations)
    parser.add_argument('--slab-width', type=float, default=252.5, help='Slab thickness in Mpc/h')
    parser.add_argument('--z-planes-dir', type=Path, default=default_z_planes_dir)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir or args.data_dir / 'endpoint_diagnostics_source_z',
        args.input_format, args.realisations, args.slab_width, args.z_planes_dir)
