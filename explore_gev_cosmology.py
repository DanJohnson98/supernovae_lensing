"""Compare redshift-independent predictors of the COSMO-SLICS GEV coefficients.

Run beside the exported CSV: python explore_gev_cosmology.py
Requires NumPy, SciPy, Matplotlib and CAMB. Each row/cosmology gets equal weight.
"""

import argparse
import csv
from pathlib import Path

import camb
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, curve_fit
from scipy.stats import spearmanr

from fit_cosmo_slics import empty_beam_delta_mu

omega_b = 0.0473
slab_depth = 252.5  # Mpc/h; source planes sit at the far edges of half-box slabs


def comoving_distance(z, om, w):
    """Flat wCDM comoving distance in Mpc/h."""
    return 2997.92458 * quad(lambda x: (om * (1 + x)**3 + (1 - om) * (1 + x)**(3 * (1 + w)))**-0.5,
                             0, z, epsabs=0, epsrel=1e-10)[0]


def load_parameter_table(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as file:
        return {row['ID'].strip().zfill(2): {k.strip(): float(v) for k, v in row.items() if k.strip() != 'ID'}
                for row in csv.DictReader(file, delimiter=';')}


def correct_omega_m(rows, parameter_path, tolerance=1e-3):
    """Fix rows whose OM disagrees with OC + Omega_b in the parameter table.

    Without per-plane fits, the fitted sigma(E) and xi(E) curves are evaluated at the
    original E of each source plane and refitted against E recomputed with the corrected OM.
    Source planes are rebuilt from the slab geometry in the corrected cosmology.
    """
    table = load_parameter_table(parameter_path)
    corrected = []
    for row in rows:
        group = row['realisation']
        om_old, w = float(row['OM']), float(row['w0'])
        om = table[group]['OC'] + omega_b
        if abs(om - om_old) < tolerance:
            continue
        first = comoving_distance(float(row['sigma_z_min']), om, w) / slab_depth
        if abs(first - round(first)) > 0.01:
            raise ValueError(f'{group}: source planes do not lie on slab edges for OM={om:.4f}')
        slabs = round(first) + np.arange(int(float(row['sigma_n_points'])))
        z = np.array([brentq(lambda zz: comoving_distance(zz, om, w) - k * slab_depth, 1e-3, 20)
                      for k in slabs])
        if not np.isclose(z[-1], float(row['sigma_z_max']), rtol=2e-3):
            raise ValueError(f'{group}: rebuilt source planes do not reach z={row["sigma_z_max"]}')
        E_old = np.array([empty_beam_delta_mu(zz, om_old, w) for zz in z])
        E_new = np.array([empty_beam_delta_mu(zz, om, w) for zz in z])
        A, B, m, c = (float(row[k]) for k in ('sigma_A', 'sigma_B', 'xi_m', 'xi_c'))
        (A, B), _ = curve_fit(lambda x, a, b: a * x**b, E_new, A * E_old**B, p0=(A, B))
        m, c = np.polyfit(np.log10(E_new), m * np.log10(E_old) + c, 1)
        S8 = float(row['S8'])
        row.update(OM=om, sigma8=S8 * np.sqrt(0.3 / om), Omega_Lambda=1 - om, Omega_c=om - omega_b,
                   sigma_A=A, sigma_B=B, xi_m=m, xi_c=c,
                   sigma_E_min_mag=E_new.min(), sigma_E_max_mag=E_new.max(),
                   xi_E_min_mag=E_new.min(), xi_E_max_mag=E_new.max())
        corrected.append(f'{group}: OM {om_old:.4f} -> {om:.4f}')
    return corrected


def growth_today(om, w):
    """D(a=1) with D(a) -> a during matter domination, for smooth flat wCDM."""
    def derivative(log_a, state):
        matter = 1 / (1 + (1 / om - 1) * np.exp(-3 * w * log_a))
        d, v = np.split(state, 2)
        return np.r_[v, 1.5 * matter * d - (0.5 - 1.5 * w * (1 - matter)) * v]

    start = -10
    sol = solve_ivp(derivative, (start, 0), np.full(2 * len(om), np.exp(start)),
                    rtol=1e-9, atol=1e-13)
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.split(sol.y[:, -1], 2)[0]


def linear_sigma1(om, h, w, sigma8):
    """Linear top-hat RMS at 1 Mpc/h today, using the table's normalization."""
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100 * h, ombh2=0.0473 * h**2, omch2=(om - 0.0473) * h**2,
                       omk=0, mnu=0)
    pars.set_dark_energy(w=w, dark_energy_model='ppf')
    pars.InitPower.set_params(As=2e-9, ns=0.969)
    pars.WantCls = False
    pars.set_matter_power(redshifts=[0], kmax=25, nonlinear=False, silent=True)
    s1, s8 = camb.get_results(pars).get_sigmaR([1., 8.], z_indices=-1, hubble_units=True)
    return sigma8 * s1 / s8


def regress(x, y):
    """Intercept plus OLS; return full-sample slopes and leave-one-run-out predictions."""
    design = np.column_stack((np.ones(len(y)), x))
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError('Collinear predictors')
    predictions = np.empty_like(y)
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        fold_parameters, _, rank, _ = np.linalg.lstsq(design[train], y[train], rcond=None)
        if rank != design.shape[1]:
            raise ValueError(f'Collinear predictors in fold {i}')
        predictions[i] = design[i] @ fold_parameters
    return coefficients, predictions


def load_coefficients(path, parameter_path=None):
    with Path(path).open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if sorted(r['realisation'] for r in rows) != [f'{i:02d}' for i in range(25)] + ['FID']:
        raise ValueError('Expected exactly one row each for 00-24 and FID')
    corrected = correct_omega_m(rows, parameter_path) if parameter_path else []
    return rows, corrected


def explore(path, figure_path, parameter_path=None):
    rows, corrected = load_coefficients(path, parameter_path)
    print('Corrected:', corrected or 'none')
    ids = np.array([r['realisation'] for r in rows])

    def values(key):
        x = np.array([float(r[key]) for r in rows])
        if not np.isfinite(x).all():
            raise ValueError(f'Non-finite {key}')
        return x

    om, s8, S8, h, w = map(values, ('OM', 'sigma8', 'S8', 'h', 'w0'))
    g = growth_today(om, w)
    s1 = np.array([linear_sigma1(*args) for args in zip(om, h, w, s8)])
    names = ('sigma_A', 'sigma_B', 'xi_m', 'xi_c')
    y = np.column_stack([values(k) for k in names])
    for family, first, second in (('sigma', 'A', 'B'), ('xi', 'm', 'c')):
        var1, cov, var2 = [values(f'{family}_cov_{i}_{j}')
                           for i, j in [(first, first), (first, second), (second, second)]]
        print(f'Median within-fit {family} coefficient correlation: {np.median(cov / np.sqrt(var1*var2)):.3f}')
    proxies = {'Omega_m': om, 'sigma8': s8, 'S8': S8, 'h': h, 'w0': w,
               'Omega_m*h': om * h, 'Omega_m*h^2': om * h**2, 'g': g,
               'sigma8/g': s8 / g, 'S8/g': S8 / g, 'sigma1': s1, 'sigma1/g': s1 / g}
    print('Pearson r / Spearman rho, columns:', *names)
    for label, x in proxies.items():
        pairs = [(np.corrcoef(x, t)[0, 1], spearmanr(x, t).statistic) for t in y.T]
        print(f'{label:15s}', ' '.join(f'{r:+.2f}/{rho:+.2f}' for r, rho in pairs))

    # Center at fixed reference values, not statistics of the held-out cosmologies.
    models = {label: x for label, x in proxies.items()}
    models.update({
        'S8,w': np.column_stack((S8 - .8, w + 1)),
        'log(S8/g)': np.log((S8 / .8) / (g / .78)),
        'small scale + growth': np.column_stack((np.log(s1 / 2.5), np.log(g / .78))),
        'S8/g,log density': np.column_stack((S8 / g, np.log(om * h**2 / .147))),
        'four inputs': np.column_stack((np.log(S8 / .8), np.log(om / .3),
                                        np.log(h / .7), w + 1)),
        'four incl. growth': np.column_stack((np.log(S8 / .8), np.log(om / .3),
                                              np.log(h / .7), np.log(g / .78))),
    })
    print('\nLeave-one-cosmology-out Q^2 = 1 - PRESS / sum((y - mean(y))^2)')
    print('model                  ', *names)
    predictions = {}
    for label, x in models.items():
        coef, pred = regress(x, y)
        predictions[label] = pred
        q2 = 1 - np.sum((pred - y)**2, axis=0) / np.sum((y - y.mean(axis=0))**2, axis=0)
        print(f'{label:23s}', ' '.join(f'{v:7.3f}' for v in q2))
        if label.startswith('four'):
            print('  coefficients [intercept, log(S8/.8), log(Om/.3), log(h/.7), DE term]:')
            print(np.array2string(coef.T, precision=5))
            print('  held-out RMSE:', np.sqrt(np.mean((pred - y)**2, axis=0)))
            print('  largest residual IDs:', ids[np.argmax(np.abs(pred - y), axis=0)])
        if label in ('log(S8/g)', 'small scale + growth'):
            print('  coefficients (rows A, B, m, c; intercept first):')
            print(np.array2string(coef.T, precision=5))
            error = pred - y
            for key, col in zip(names, error.T):
                worst = np.argmax(np.abs(col))
                print(f'  {key}: {ids[worst]} accounts for {col[worst]**2 / (col @ col):.1%} of PRESS')

    pivot = .2
    for family in ('sigma', 'xi'):
        if not (values(f'{family}_E_min_mag').max() <= pivot <= values(f'{family}_E_max_mag').min()):
            raise ValueError(f'{pivot} mag not in common fitted range for {family}')
    def at_pivot(coef):
        a, b, m, c = coef.T
        return np.column_stack((a * pivot**b, m * np.log10(pivot) + c))

    reference = at_pivot(y)
    print(f'\nAt E={pivot} mag, held-out RMSE for sigma (mag), xi (dimensionless):')
    for label in ('sigma8', 'sigma1', 'log(S8/g)', 'small scale + growth', 'four inputs', 'four incl. growth'):
        error = at_pivot(predictions[label]) - reference
        print(f'{label:23s}', np.sqrt(np.mean(error**2, axis=0)))

    fig, axes = plt.subplots(4, 4, figsize=(13, 11), layout='constrained')
    labels = (r'$A_\sigma$ (mag)', r'$B_\sigma$', r'$m_\xi$', r'$c_\xi$')
    for col, (target, ylabel) in enumerate(zip(y.T, labels)):
        for ax, x, xlabel in zip(axes[:, col], (s8, s1, S8/g, target),
                                 (r'$\sigma_8$', r'$\sigma_1$', r'$S_8/g$', 'Fitted value')):
            observed = xlabel == 'Fitted value'
            ordinate = predictions['small scale + growth'][:, col] if observed else target
            ax.scatter(x, ordinate, c=w, cmap='viridis')
            fid = ids == 'FID'
            ax.scatter(x[fid], ordinate[fid], marker='*', s=140, facecolors='none', edgecolors='black')
            i22 = np.flatnonzero(ids == '22')[0]
            ax.annotate('22', (x[i22], ordinate[i22]), xytext=(3, -9), textcoords='offset points')
            if observed:
                limits = [min(x.min(), ordinate.min()), max(x.max(), ordinate.max())]
                ax.plot(limits, limits, 'k--', linewidth=1)
            ax.set(xlabel=xlabel, ylabel=f'LOO predicted {ylabel}' if observed else ylabel)
    fig.colorbar(axes[0, 0].collections[0], ax=axes, label=r'$w_0$')
    fig.suptitle(r'COSMO-SLICS GEV coefficients (star: FID); bottom: held out using $\ln\sigma_1$ and $\ln g$')
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path, default=Path('gev_empty_beam_fit_coefficients.csv'))
    parser.add_argument('--figure', type=Path, default=Path('Figures', 'gev_coefficient_cosmology.png'))
    parser.add_argument('--parameters', type=Path, help='COSMO-SLICS_parameters.csv used to correct OM typos')
    args = parser.parse_args()
    explore(args.csv, args.figure, args.parameters)
