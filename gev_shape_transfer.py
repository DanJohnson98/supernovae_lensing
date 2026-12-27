"""Predict the shape of the variance- and empty-beam-constrained COSMO-SLICS GEV."""

from itertools import combinations

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, gammaln, logit

from explore_gev_cosmology import growth_today, linear_sigma1
from fit_cosmo_slics import binned_scores, first_order_std, gev_cdf, sigma_from_std, variance_xi_bounds
from transfer_cosmo_slics import check_cosmology, descriptors, matter_power


def _mean_shape(ratio):
    """Invert std(x) / (mean(x) - x_eb) for the lower-endpoint GEV."""
    def residual(xi):
        return gammaln(1 - 2*xi) - 2*gammaln(1 - xi) - np.log1p(ratio**2)

    return brentq(residual, 0, np.nextafter(0.5, 0), xtol=np.nextafter(0., 1.))


def _zero_mean_from_distance(endpoint, std):
    endpoint = np.atleast_1d(np.asarray(endpoint, dtype=float))
    std = np.atleast_1d(np.asarray(std, dtype=float))
    if (endpoint.ndim != 1 or std.shape != endpoint.shape or not np.isfinite(endpoint).all()
            or not np.isfinite(std).all() or np.any(endpoint <= 0) or np.any(std <= 0)):
        raise ValueError('Need matching arrays of positive finite endpoint distances and standard deviations')
    xi = np.array([_mean_shape(ratio) for ratio in std / endpoint])
    if np.any((xi <= 0) | (xi >= 0.5)):
        raise ValueError('Zero-mean shape cannot be resolved within 0 < xi < 1/2')
    log_inverse_gamma = -gammaln(1 - xi)
    sigma = xi * endpoint * np.exp(log_inverse_gamma)
    nu = endpoint * np.expm1(log_inverse_gamma)
    return np.column_stack((nu, sigma, xi))


def zero_mean_parameters(K, variance_kappa):
    """Predict (nu, sigma, xi) from the empty beam and first-order variance, without fitting or clipping."""
    K, variance = np.atleast_1d(np.asarray(K, dtype=float)), np.atleast_1d(np.asarray(variance_kappa, dtype=float))
    if (K.ndim != 1 or variance.shape != K.shape or not np.isfinite(K).all()
            or not np.isfinite(variance).all() or np.any(K <= 0) or np.any(variance <= 0)):
        raise ValueError('Need matching arrays of positive finite K and convergence variance')
    return _zero_mean_from_distance(5 * np.log1p(K) / np.log(10), first_order_std(variance))


def fit_relaxed_endpoint(edges, counts, endpoint, std, *, ratio_bounds=(0.2, 5.), grid_size=61):
    """Fit the positive endpoint distance with mean zero and std fixed; score all bins by Hellinger distance."""
    edges, counts = np.asarray(edges, dtype=float), np.asarray(counts, dtype=float)
    if (edges.ndim != 1 or counts.shape != (edges.size - 1,) or edges[0] != -np.inf
            or edges[-1] != np.inf or not np.isfinite(edges[1:-1]).all()
            or np.any(np.diff(edges) <= 0) or not np.isfinite(counts).all()
            or np.any(counts < 0) or counts.sum() <= 0):
        raise ValueError('Expected increasing bin edges from -inf to inf and finite non-negative counts')
    if not (np.isfinite(endpoint) and endpoint > 0 and np.isfinite(std) and std > 0):
        raise ValueError('Expected a positive finite empty-beam distance and standard deviation')
    low, high = ratio_bounds
    if not (np.isfinite(low) and np.isfinite(high) and 0 < low < 1 < high and grid_size >= 3):
        raise ValueError('Endpoint ratio bounds must be finite and straddle 1; use at least 3 grid points')

    log_ratios = np.unique(np.r_[np.linspace(np.log(low), np.log(high), grid_size), 0.])
    distances = endpoint * np.exp(log_ratios)
    parameters = _zero_mean_from_distance(distances, np.full(distances.shape, std))

    def score_parameters(params):
        with np.errstate(over='ignore', under='ignore'):
            cdf = gev_cdf(edges, *params)
        if not np.isfinite(cdf).all():
            raise ValueError('Non-finite model CDF during endpoint fitting')
        return binned_scores(counts, cdf)[0]

    scores = np.array([score_parameters(p) for p in parameters])

    def objective(log_ratio):
        params = _zero_mean_from_distance([endpoint * np.exp(log_ratio)], [std])[0]
        return score_parameters(params)

    candidates = [(score, log_ratio) for score, log_ratio in zip(scores, log_ratios)]
    for i in range(1, len(scores) - 1):
        if scores[i] <= scores[i - 1] and scores[i] <= scores[i + 1] and (
                scores[i] < scores[i - 1] or scores[i] < scores[i + 1]):
            fit = minimize_scalar(objective, bounds=(log_ratios[i - 1], log_ratios[i + 1]),
                                  method='bounded', options={'xatol': 1e-10})
            if not fit.success:
                raise RuntimeError(f'Endpoint minimization failed: {fit.message}')
            candidates.append((fit.fun, fit.x))
    score, best_log_ratio = min(candidates, key=lambda item: item[0])
    distance = endpoint * np.exp(best_log_ratio)
    best_parameters = _zero_mean_from_distance([distance], [std])[0]
    return dict(parameters=best_parameters, endpoint=-distance, H=score,
                at_bound=np.isclose(best_log_ratio, log_ratios[0], atol=1e-7, rtol=0)
                or np.isclose(best_log_ratio, log_ratios[-1], atol=1e-7, rtol=0),
                ratios=np.exp(log_ratios), profile_H=scores)


def theory_features(rows, mean_kappa=0., include_sigma1=False):
    """Use only quantities available for a new cosmology. Rows follow training_summary.csv."""
    def column(key):
        values = np.array([float(row[key]) for row in rows])
        if not np.isfinite(values).all():
            raise ValueError(f'Non-finite {key} in the theory inputs')
        return values

    if not len(rows) or not np.isfinite(mean_kappa) or mean_kappa >= 1:
        raise ValueError('Need theory rows and a finite mean_kappa below 1')
    if any(float(row.get('wa', 0)) != 0 for row in rows):
        raise ValueError('The shape calibration and growth predictors require flat wCDM (wa=0)')
    z, om, s8, h, w0, distance, K, v = map(
        column, ('redshift', 'OM', 'S8', 'h', 'w0', 'DA_Mpc', 'K', 'variance_eta'))
    if np.any(np.array([z, om, s8, h, distance, K, v]) <= 0) or np.any(om >= 1):
        raise ValueError('Need positive z, OM, S8, h, DA_Mpc, K and variance_eta, with OM < 1')
    cosmologies, index = np.unique(np.column_stack((om, h, w0, s8)), axis=0, return_inverse=True)
    index = index.ravel()
    growth = np.array([growth_today(np.array([o]), np.array([w]))[0] for o, _, w, _ in cosmologies])[index]
    sigma8 = s8 * np.sqrt(0.3 / om)
    endpoint = 5 * np.log1p(K) / np.log(10)
    std = first_order_std(K**2 * v, mean_kappa)
    mean_distance = endpoint - 5 * np.log1p(-mean_kappa) / np.log(10)
    if np.any(mean_distance <= 0):
        raise ValueError('The first-order mean must lie above the empty beam')
    reference = np.array([_mean_shape(ratio) for ratio in std / mean_distance])

    L, B, Z, U = np.log(v / 0.1), np.log(K / 0.1), np.log(z), np.log(endpoint / 0.2)
    features = {
        'L': L, 'L^2': L**2, 'L^3': L**3, 'B': B, 'B^2': B**2, 'L*B': L*B,
        'Z': Z, 'Z^2': Z**2, 'U': U, 'ln DA': np.log(distance), 'ln V': np.log(K**2 * v),
        'ln OM': np.log(om), 'ln S8': np.log(s8), 'ln h': np.log(h), 'w0': w0,
        'ln sigma8': np.log(sigma8), 'ln OMh': np.log(om*h), 'ln OMh2': np.log(om*h**2),
        'ln g': np.log(growth), 'ln S8/g': np.log(s8 / growth), 'ln sigma8/g': np.log(sigma8 / growth),
        'M': logit(2 * reference), 'U*ln S8/g': U * np.log(s8 / growth),
    }
    for key in ('high_k_fraction', 'k_effective', 'slope_effective', 'z_effective', 'z_width'):
        if key in rows[0]:
            features[key] = column(key)
    if 'variance_eta_pixel2' in rows[0]:
        features['pixel ratio'] = column('variance_eta_pixel2') / v
    if include_sigma1:
        sigma1 = [linear_sigma1(o, hubble, w, s * np.sqrt(0.3 / o)) for o, hubble, w, s in cosmologies]
        features['ln sigma1'] = np.log(np.array(sigma1)[index])
        features['U*ln sigma1'] = U * features['ln sigma1']
        features['U*ln g'] = U * features['ln g']
    if not np.isfinite(list(features.values())).all():
        raise ValueError('Invalid derived cosmology predictor')
    return features, endpoint, std


def _laws(features):
    cosmology = ('ln OM', 'ln S8', 'ln h', 'w0')
    curve = ('L', 'L^2', 'L^3')
    geometry = (*curve, 'B', 'B^2', 'L*B')
    controls = {'Constant': (), 'Redshift': ('Z', 'Z^2'), 'Distance': ('ln DA',),
                'Empty beam': ('U',), 'Convergence variance': ('ln V',), 'Log v': ('L',)}
    additions = ('Z', 'B', 'ln DA', *cosmology, 'ln sigma8', 'ln OMh', 'ln OMh2', 'ln g',
                 'ln sigma8/g', 'ln S8/g', 'ln sigma1', 'high_k_fraction', 'k_effective',
                 'slope_effective', 'z_effective', 'z_width', 'pixel ratio')
    screen = {key: (*curve, key) for key in additions if key in features}
    candidates = {
        'Mean closure': ('M',),
        'Calibrated mean': ('M', 'L', 'B', 'L*B'),
        'v curve': curve,
        'v and K': geometry,
        'Redshift + wCDM': ('Z', 'Z^2', *cosmology),
        'E x S8/g': ('U', 'ln S8/g', 'U*ln S8/g'),
        'v and K + wCDM': (*geometry, *cosmology),
    }
    if 'ln sigma1' in features:
        candidates['E x (sigma1, g)'] = ('U', 'ln sigma1', 'ln g', 'U*ln sigma1', 'U*ln g')
    for label, keys in [('spectrum', ('high_k_fraction', 'k_effective', 'slope_effective')),
                        ('kernel', ('z_effective', 'z_width'))]:
        if all(key in features for key in keys):
            candidates[f'v and K + {label}'] = (*geometry, *keys)
    return controls, screen, candidates


def _regress(x, y, weights):
    """Equal total weight per cosmology, training-only scaling, unpenalised intercept."""
    w = weights / weights.sum()
    centre, intercept = w @ x, w @ y
    scale = np.sqrt(w @ (x - centre)**2)
    scale[scale < 1e-12] = 1
    design = (x - centre) / scale
    gram = design.T @ (w[:, None] * design)
    slopes = np.linalg.solve(gram + 1e-4 * np.eye(len(scale)),
                             design.T @ (w[:, None] * (y - intercept))) / scale[:, None]
    return np.vstack((intercept - centre @ slopes, slopes))


def _parameters(log_odds, endpoint, std):
    xi = 0.5 * expit(log_odds)
    bounded = np.clip(xi, *variance_xi_bounds)
    sigma = sigma_from_std(std, bounded)
    return np.column_stack((-endpoint + sigma / bounded, sigma, bounded)), xi != bounded


def histogram_distances(parameters, histograms):
    """Hellinger distance on the original x = -delta_mu bins including both tails."""
    if len(parameters) != len(histograms):
        raise ValueError('Need one parameter triple per histogram')
    distances = np.array([binned_scores(counts, gev_cdf(edges, *params))[0]
                          for params, (edges, counts) in zip(parameters, histograms)])
    if not np.isfinite(distances).all():
        raise ValueError('Non-finite histogram distance; check bin counts and predicted parameters')
    return distances


def _ranges(features, terms, train):
    # Powers and products can have extrema inside the range of their inputs, e.g. (ln z)^2 at z=1.
    keys = dict.fromkeys(('Z', 'ln OM', 'ln S8', 'ln h', 'w0', 'L', 'B', *terms))
    return {key: (float(features[key][train].min()), float(features[key][train].max()))
            for key in keys if '^' not in key and '*' not in key}


def _outside(features, ranges):
    return np.any([(features[key] < low - 1e-10) | (features[key] > high + 1e-10)
                   for key, (low, high) in ranges.items()], axis=0)


def validate_shapes(rows, free_xi, fitted_xi, histograms, *, mean_kappa=0., include_sigma1=False):
    """Leave whole cosmologies out, including during selection of the constrained PDF predictor.

    All inputs must have the same plane order and already satisfy the desired redshift cut.
    Only fitted_xi (the positive one-parameter fit) trains the PDF law. The signed free
    shape is a parallel regression target, never an input or a selection criterion.
    """
    features, endpoint, std = theory_features(rows, mean_kappa, include_sigma1)
    free_xi, fitted_xi = np.asarray(free_xi), np.asarray(fitted_xi)
    if (free_xi.shape != (len(rows),) or fitted_xi.shape != free_xi.shape or len(histograms) != len(rows)
            or not np.isfinite([free_xi, fitted_xi]).all() or np.any((fitted_xi <= 0) | (fitted_xi >= 0.5))):
        raise ValueError('Need one histogram, finite free shape and 0 < fitted xi < 1/2 per plane')
    targets = np.column_stack((free_xi, logit(2 * fitted_xi)))
    labels, group, counts = np.unique([row['realisation'] for row in rows], return_inverse=True, return_counts=True)
    folds = [np.flatnonzero(group == i) for i in range(len(labels))]
    coords = np.column_stack([features[key] for key in ('ln OM', 'ln S8', 'ln h', 'w0')])
    if (len(labels) < 3 or len(np.unique(coords, axis=0)) != len(labels)
            or any(np.any(coords[fold] != coords[fold[0]]) for fold in folds)):
        raise ValueError('Need at least three cosmologies and one distinct cosmology per realisation')
    weights = 1 / (len(labels) * counts[group])
    controls, screen, candidates = _laws(features)
    results, inner_losses = {}, {}

    def evaluate(name, terms):
        x = np.column_stack([features[key] for key in terms]) if terms else np.empty((len(rows), 0))
        predicted = np.empty_like(targets)
        outside = np.zeros(len(rows), dtype=bool)

        def predict_fold(test):
            train = np.ones(len(rows), dtype=bool)
            train[test] = False
            if name == 'Mean closure':
                return np.column_stack((0.5 * expit(x[test, 0]), x[test, 0]))
            coeff = _regress(x[train], targets[train], weights[train])
            return coeff[0] + x[test] @ coeff[1:]

        for i, test in enumerate(folds):
            predicted[test] = predict_fold(test)
            outside[test] = _outside(features, _ranges(features, terms, group != i))[test]
        parameters, clipped = _parameters(predicted[:, 1], endpoint, std)
        H = histogram_distances(parameters, histograms)
        results[name] = dict(free_xi=predicted[:, 0], parameters=parameters, H=H,
                             outside=outside, clipped=clipped)
        if name not in candidates:
            return

        # Each leave-two-out fit scores b for a's inner validation, and vice versa.
        loss = np.zeros(len(folds))
        for a, b in combinations(range(len(folds)), 2):
            test = np.r_[folds[a], folds[b]]
            if name == 'Mean closure':
                distances = H[test]
            else:
                pred = predict_fold(test)
                params, _ = _parameters(pred[:, 1], endpoint[test], std[test])
                distances = histogram_distances(params, [histograms[i] for i in test])
            split = len(folds[a])
            loss[a] += distances[split:].mean()
            loss[b] += distances[:split].mean()
        inner_losses[name] = loss / (len(folds) - 1)

    for name, terms in {**controls, **screen, **candidates}.items():
        evaluate(name, terms)
    choices = [min(candidates, key=lambda name: inner_losses[name][i]) for i in range(len(folds))]
    selected = {key: np.empty_like(value) for key, value in results[choices[0]].items()}
    for test, choice in zip(folds, choices):
        for key in selected:
            selected[key][test] = results[choice][key][test]

    # This full-data refit is for future queries, not for the reported held-out predictions.
    best = min(candidates, key=lambda name: weights @ results[name]['H'])
    terms = candidates[best]
    x = np.column_stack([features[key] for key in terms])
    coefficients = [0., 1.] if best == 'Mean closure' else _regress(x, targets, weights)[:, 1].tolist()
    model = dict(name=best, terms=terms, coefficients=coefficients, mean_kappa=mean_kappa,
                 ranges=_ranges(features, terms, slice(None)))
    return dict(controls=list(controls), screen=list(screen), candidates=list(candidates), results=results,
                weights=weights, selected=selected, choices=dict(zip(labels, choices)), model=model)


def predict_shapes(model, rows, *, allow_extrapolation=False):
    """Apply a calibrated law to theory rows without using any fitted or sampled quantities."""
    features, endpoint, std = theory_features(rows, model['mean_kappa'], 'ln sigma1' in model['terms'])
    outside = _outside(features, model['ranges'])
    if outside.any() and not allow_extrapolation:
        raise ValueError('Target outside the training ranges. Use allow_extrapolation=True only for diagnostics.')
    x = np.column_stack([features[key] for key in model['terms']])
    coeff = np.array(model['coefficients'])
    parameters, clipped = _parameters(coeff[0] + x @ coeff[1:], endpoint, std)
    return dict(parameters=parameters, outside=outside, clipped=clipped)


def predict_cosmology(model, cosmo, redshifts, settings, *, allow_extrapolation=False):
    """Predict (nu, sigma, xi) for new flat wCDM source planes using the training power settings."""
    z = np.atleast_1d(np.asarray(redshifts, dtype=float))
    if z.ndim != 1 or not z.size or not np.isfinite(z).all() or np.any((z <= 0) | (z > 4)):
        raise ValueError('Supply source redshifts 0 < z <= 4')
    if cosmo.get('wa', 0) != 0 or set(cosmo) - {'OM', 'S8', 'sigma8', 'h', 'w0', 'wa'}:
        raise ValueError('This calibration supports flat wCDM only (wa=0)')
    if not {'OM', 'h', 'w0'} <= set(cosmo) or ('S8' in cosmo) == ('sigma8' in cosmo) or cosmo['OM'] <= 0:
        raise ValueError('Supply OM > 0, h, w0 and exactly one of S8 or sigma8')
    c = dict(cosmo, wa=0.)
    if 'S8' in c:
        c['sigma8'] = c['S8'] * np.sqrt(0.3 / c['OM'])
    else:
        c['S8'] = c['sigma8'] * np.sqrt(c['OM'] / 0.3)
    check_cosmology(c)
    power = matter_power(c, z.max(), settings['kmax'])
    rows = [dict(c, redshift=value, **descriptors(value, c, power, settings)) for value in z]
    return predict_shapes(model, rows, allow_extrapolation=allow_extrapolation)
