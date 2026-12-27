"""Compare redshift-independent predictors of the COSMO-SLICS GEV coefficients.

Run beside the exported CSV: python explore_gev_cosmology.py
Requires NumPy, SciPy, Matplotlib and CAMB. Each row/cosmology gets equal weight.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr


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
    import camb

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


def load_coefficients(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if sorted(r['realisation'] for r in rows) != [f'{i:02d}' for i in range(25)] + ['FID']:
        raise ValueError('Expected exactly one row each for 00-24 and FID')
    for row in rows:
        for key in tuple(row):
            if key.startswith('mu_global_'):
                row.setdefault('nu_global_' + key.removeprefix('mu_global_'), row.pop(key))
    return rows


def explore(path, figure_path):
    rows = load_coefficients(path)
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

    # Multi-predictor reference values are fixed, not statistics of the held-out cosmologies.
    models = {label: x for label, x in proxies.items()}
    models.update({
        'S8,w': np.column_stack((S8 - .8, w + 1)),
        'log(S8/g)': np.log(S8 / g),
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
    args = parser.parse_args()
    explore(args.csv, args.figure)
