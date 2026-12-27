"""Explore and predict the moment-constrained generalised Levy shape across cosmologies.

All reported prediction scores are held out by whole realisation. Candidate selection
uses an inner leave-one-realisation-out loop, so the selected outer-fold scores are
not the scores used to choose the candidate.
"""

import numpy as np
from scipy.stats import spearmanr

from alt_distributions_cosmo_slics import Levy, SETTINGS, _read_csv
from fit_cosmo_slics import binned_scores, first_order_std
from gev_shape_transfer import _regress


M_BOUNDS = (0.02, 50.)


def prepare_levy_data(rows, planes, data_dir, *, include_bound=False):
    """Match saved moment-fit parameters to theory and histograms by source plane."""
    theory_rows = _read_csv(data_dir / 'transfer_study_source_z' / 'training_summary.csv')
    theory = {}
    for row in theory_rows:
        key = (row['realisation'], int(row['redshift_index']))
        if key in theory:
            raise ValueError(f'Duplicate theory plane {key}')
        theory[key] = row
    selected, excluded = [], []
    seen = set()
    for row in rows:
        if row['model'] != 'levy' or row['form'] != 'moments':
            continue
        key = (row['realisation'], int(row['redshift_index']))
        if key in seen:
            raise ValueError(f'Duplicate Levy moment fit {key}')
        seen.add(key)
        if key not in planes or key not in theory:
            raise ValueError(f'{key}: missing histogram or theory')
        plane, source = planes[key], theory[key]
        for field in ('z', 'E', 's', 'K', 'v_eta'):
            if not np.isclose(float(row[field]), float(plane[field]), rtol=1e-8, atol=1e-12):
                raise ValueError(f'{key}: saved scores and current theory disagree on {field}; recompute scores')
        if not np.isclose(float(source['redshift']), plane['z'], rtol=1e-10, atol=1e-12):
            raise ValueError(f'{key}: theory redshift differs from histogram')
        if row['status'] != 'ok' or (row['at_bound'] and not include_bound):
            excluded.append((key, row['status'], row['at_bound']))
            continue
        params = np.asarray(row['params'], dtype=float)
        if params.shape != (4,) or not np.isfinite(params).all() or params[3] <= 0:
            raise ValueError(f'{key}: invalid Levy parameter vector')
        if not np.isclose(params[0], plane['E'], rtol=1e-8):
            raise ValueError(f'{key}: moment-fit endpoint differs from theory')
        selected.append(dict(key=key, plane=plane, theory=source, m=params[3], n=params[2],
                             H=row['H'], at_bound=row['at_bound']))
    if not selected:
        raise ValueError('No usable Levy moments fits; include the levy model and moments form in the comparison')
    return selected, excluded


def features_from_theory(rows):
    """Theory-only predictors, equally usable on training and new source planes."""
    def col(name):
        x = np.array([float(r[name]) for r in rows])
        if not np.isfinite(x).all():
            raise ValueError(f'Non-finite theory feature {name}')
        return x

    z, K, v, om, s8, h, w0 = (col(k) for k in ('redshift', 'K', 'variance_eta', 'OM', 'S8', 'h', 'w0'))
    if np.any(z <= 0) or np.any(K <= 0) or np.any(v <= 0) or np.any(om <= 0) or np.any(s8 <= 0) or np.any(h <= 0):
        raise ValueError('Need positive redshift, K, variance_eta, OM, S8 and h')
    E = 5 * np.log1p(K) / np.log(10)
    s = first_order_std(K**2 * v)
    ratio, redshift, beam, variance = np.log(s / E), np.log(z), np.log(E), np.log(v)
    result = {'log(s/E)': ratio, 'log(z)': redshift, 'log(E)': beam, 'log(v_eta)': variance,
              'log(OM)': np.log(om), 'log(S8)': np.log(s8), 'log(h)': np.log(h), 'w0': w0}
    for name in ('high_k_fraction', 'k_effective', 'slope_effective', 'z_effective', 'z_width'):
        if all(name in r and r[name] != '' for r in rows):
            result[name] = col(name)
    return result


def candidate_laws(features):
    """Predeclared hypotheses; comparisons are exploratory, not causal inference."""
    cosmo = ('log(OM)', 'log(S8)', 'log(h)', 'w0')
    candidates = {
        'constant': (),
        's/E': ('log(s/E)',),
        'redshift': ('log(z)',),
        's/E + redshift': ('log(s/E)', 'log(z)'),
        'variance + endpoint': ('log(v_eta)', 'log(E)'),
        's/E + cosmology': ('log(s/E)', *cosmo),
        's/E + redshift + cosmology': ('log(s/E)', 'log(z)', *cosmo),
    }
    spectrum = ('high_k_fraction', 'k_effective', 'slope_effective')
    if all(k in features for k in spectrum):
        candidates['s/E + spectrum'] = ('log(s/E)', *spectrum)
    return candidates


def _weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def fit_law(features, target_m, groups, terms):
    """Fit log(m), with equal weight per cosmology and training-only scaling."""
    if not np.isfinite(target_m).all() or np.any(target_m <= 0):
        raise ValueError('Fitted m must be finite and positive')
    x = np.column_stack([features[k] for k in terms]) if terms else np.empty((len(target_m), 0))
    coefficients = _regress(x, np.log(target_m)[:, None], _weights(groups))[:, 0]
    range_keys = dict.fromkeys((*terms, 'log(z)', 'log(s/E)', 'log(E)', 'log(OM)', 'log(S8)', 'log(h)', 'w0'))
    return {'terms': tuple(terms), 'coefficients': coefficients,
            'ranges': {k: (float(np.min(features[k])), float(np.max(features[k]))) for k in range_keys}}


def predict_law(law, features):
    """Return bounded m, clipping flag and marginal training-range extrapolation flag."""
    terms = law['terms']
    size = len(next(iter(features.values())))
    log_m = np.full(size, law['coefficients'][0])
    outside = np.zeros(size, dtype=bool)
    for i, key in enumerate(terms):
        log_m += law['coefficients'][i + 1] * features[key]
    for key, (low, high) in law['ranges'].items():
        outside |= (features[key] < low - 1e-10) | (features[key] > high + 1e-10)
    clipped = (log_m < np.log(M_BOUNDS[0])) | (log_m > np.log(M_BOUNDS[1]))
    return np.exp(np.clip(log_m, *np.log(M_BOUNDS))), clipped, outside


def _subset(features, selection):
    return {k: v[selection] for k, v in features.items()}


def fit_redshift_law_folds(features, target_m, groups):
    """Calibrate the fixed s/E + redshift law with and without each cosmology.

    NaN targets are excluded from calibration, but their cosmology still gets
    a fold so its planes can be predicted and scored.
    """
    target_m, groups = np.asarray(target_m, dtype=float), np.asarray(groups)
    if target_m.ndim != 1 or groups.shape != target_m.shape:
        raise ValueError('Need one fitted m (or NaN) and cosmology per plane')
    usable = ~np.isnan(target_m)
    if np.unique(groups[usable]).size < 2:
        raise ValueError('Need usable moment fits in at least two cosmologies')
    terms = ('log(s/E)', 'log(z)')

    def calibrate(mask):
        return fit_law(_subset(features, mask), target_m[mask], groups[mask], terms)

    return calibrate(usable), {group: calibrate(usable & (groups != group)) for group in np.unique(groups)}


def _histogram_scores(items, m):
    model = Levy('levy', SETTINGS)
    H, chi = [], []
    for item, value in zip(items, m):
        plane = item['plane']
        p = model.from_moments(plane['E'], 0., plane['s'], value)
        if not np.isfinite(p).all():
            raise RuntimeError(f"{item['key']}: non-finite predicted Levy parameters for m={value:.5g}")
        cdf = model.cdf(plane['edges'], p)
        if not np.isfinite(cdf).all() or np.any(np.diff(cdf) < -1e-8):
            raise RuntimeError(f"{item['key']}: invalid predicted Levy CDF for m={value:.5g}")
        h, c = binned_scores(plane['counts'], cdf)
        H.append(h)
        chi.append(c / (len(plane['counts']) - 1))
    return np.array(H), np.array(chi)


def validate_levy_laws(items):
    """Nested grouped validation with equal cosmology weighting for model selection."""
    groups = np.array([item['key'][0] for item in items])
    names = np.unique(groups)
    if len(names) < 4:
        raise ValueError('Nested cosmology validation needs at least four distinct realisations')
    theory = [item['theory'] for item in items]
    features = features_from_theory(theory)
    target = np.array([item['m'] for item in items])
    candidates = candidate_laws(features)
    n = len(items)
    results = {name: {'m': np.full(n, np.nan), 'H': np.full(n, np.nan), 'chi2_dof': np.full(n, np.nan),
                      'clipped': np.zeros(n, bool), 'outside': np.zeros(n, bool)}
               for name in (*candidates, 'nested selected', 'm=1')}
    choices = {}

    def evaluate(train, test, terms):
        law = fit_law(_subset(features, train), target[train], groups[train], terms)
        m, clipped, outside = predict_law(law, _subset(features, test))
        h, chi = _histogram_scores([items[i] for i in np.flatnonzero(test)], m)
        return m, h, chi, clipped, outside

    def assign(result, test, values):
        for field, value in zip(('m', 'H', 'chi2_dof', 'clipped', 'outside'), values):
            result[field][test] = value

    for held in names:
        outer_test = groups == held
        outer_train = ~outer_test
        test_items = [items[i] for i in np.flatnonzero(outer_test)]
        h, chi = _histogram_scores(test_items, np.ones(len(test_items)))
        assign(results['m=1'], outer_test, (np.ones(len(test_items)), h, chi,
                                           np.zeros(len(test_items), bool), np.zeros(len(test_items), bool)))
        inner_losses = {name: [] for name in candidates}
        for inner in names[names != held]:
            inner_test = groups == inner
            train = outer_train & ~inner_test
            for name, terms in candidates.items():
                inner_losses[name].append(np.mean(evaluate(train, inner_test, terms)[1]))
        choice = min(candidates, key=lambda name: np.mean(inner_losses[name]))
        choices[held] = choice
        for name, terms in candidates.items():
            values = evaluate(outer_train, outer_test, terms)
            assign(results[name], outer_test, values)
            if name == choice:
                assign(results['nested selected'], outer_test, values)

    # This full-data law is for later application; nested selected scores above are its unbiased selection test.
    average = {name: np.mean([np.mean(results[name]['H'][groups == group]) for group in names])
               for name in candidates}
    final_name = min(average, key=average.get)
    final_law = fit_law(features, target, groups, candidates[final_name])
    final_law['name'] = final_name
    return {'features': features, 'target': target, 'groups': groups, 'results': results,
            'choices': choices, 'final_law': final_law, 'candidates': candidates}


def correlation_diagnostics(items):
    """Raw rank correlations and rank correlations after removing a linear log(s/E) trend."""
    features = features_from_theory([item['theory'] for item in items])
    target = np.log([item['m'] for item in items])
    groups = np.array([item['key'][0] for item in items])
    controls = np.column_stack((np.ones(len(items)), features['log(s/E)']))
    weights = np.sqrt(_weights(groups))

    def residual(y):
        coef = np.linalg.lstsq(controls * weights[:, None], y * weights, rcond=None)[0]
        return y - controls @ coef

    target_residual = residual(target)
    table = []
    for name, value in features.items():
        if np.ptp(value) == 0:
            continue
        raw = spearmanr(value, target)[0]
        partial = np.nan if name == 'log(s/E)' else spearmanr(residual(value), target_residual)[0]
        table.append((name, raw, partial))
    return table
