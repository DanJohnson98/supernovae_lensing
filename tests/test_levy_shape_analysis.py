import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt

from alt_distributions_cosmo_slics import Levy, SETTINGS, row_names
from fit_cosmo_slics import binned_scores, first_order_std, output_name
from levy_shape_analysis import (correlation_diagnostics, features_from_theory, fit_law,
                                 fit_redshift_law_folds, predict_law, prepare_levy_data,
                                 validate_levy_laws)


def synthetic_items():
    model = Levy('levy', SETTINGS)
    items = []
    for group in range(5):
        for index in range(3):
            K = 0.04 + 0.01 * index + 0.002 * group
            v = 0.05 + 0.025 * index + 0.007 * group
            E = 5 * np.log1p(K) / np.log(10)
            s = float(first_order_std(K**2 * v))
            m = np.exp(0.5 + 0.4 * np.log(s / E))
            params = model.from_moments(E, 0, s, m)
            edges = np.r_[-np.inf, np.linspace(-0.75 * E, 2 * s, 12), np.inf]
            counts = 100000 * np.diff(model.cdf(edges, params))
            theory = dict(realisation=str(group), redshift_index=index, redshift=0.5 + 0.3 * index,
                          K=K, variance_eta=v, OM=0.25 + 0.02 * group, S8=0.75 + 0.02 * group,
                          h=0.65 + 0.01 * group, w0=-1.1 + 0.05 * group)
            plane = dict(realisation=str(group), redshift_index=index, z=theory['redshift'],
                         E=E, s=s, K=K, v_eta=v, edges=edges, counts=counts)
            items.append(dict(key=(str(group), index), plane=plane, theory=theory, m=m, n=params[2],
                              H=binned_scores(counts, model.cdf(edges, params))[0], at_bound=False))
    return items


class LevyPredictionTests(unittest.TestCase):
    def test_fixed_redshift_law_recovers_coefficients_and_excludes_entire_target_group(self):
        items = synthetic_items()
        features = features_from_theory([item['theory'] for item in items])
        groups = np.array([item['key'][0] for item in items])
        coefficients = [0.5, -0.4, 0.3]
        target = np.exp(coefficients[0] + coefficients[1] * features['log(s/E)']
                        + coefficients[2] * features['log(z)'])
        held = groups == '0'
        full, folds = fit_redshift_law_folds(features, target, groups)
        np.testing.assert_allclose(full['coefficients'], coefficients, atol=1e-3)
        np.testing.assert_allclose(folds['0']['coefficients'], coefficients, atol=1e-3)
        target[held] = np.nan
        _, without_targets = fit_redshift_law_folds(features, target, groups)
        np.testing.assert_array_equal(folds['0']['coefficients'], without_targets['0']['coefficients'])

    def test_feature_law_and_out_of_range_flags(self):
        items = synthetic_items()
        features = features_from_theory([i['theory'] for i in items])
        m = np.array([i['m'] for i in items])
        groups = np.array([i['key'][0] for i in items])
        law = fit_law(features, m, groups, ('log(s/E)',))
        predicted, clipped, outside = predict_law(law, features)
        np.testing.assert_allclose(predicted, m, rtol=2e-4)
        self.assertFalse(clipped.any())
        self.assertFalse(outside.any())
        altered = dict(features, **{'log(s/E)': features['log(s/E)'] + 100})
        _, clipped, outside = predict_law(law, altered)
        self.assertTrue(clipped.all())
        self.assertTrue(outside.all())
        self.assertTrue(correlation_diagnostics(items))

    def test_nested_validation_holds_out_targets_and_scores_histograms(self):
        items = synthetic_items()
        result = validate_levy_laws(items)
        self.assertEqual(len(result['choices']), 5)
        self.assertLess(np.mean(result['results']['s/E']['H']), 1e-4)
        self.assertLess(np.mean(result['results']['s/E']['H']), np.mean(result['results']['m=1']['H']))
        # Changing held-out targets must not affect that group's predictions or model selection.
        changed = [dict(item, m=item['m'] * 3) if item['key'][0] == '0' else item for item in items]
        changed_result = validate_levy_laws(changed)
        mask = result['groups'] == '0'
        np.testing.assert_allclose(result['results']['nested selected']['m'][mask],
                                   changed_result['results']['nested selected']['m'][mask])
        self.assertEqual(result['choices']['0'], changed_result['choices']['0'])
        self.assertEqual(result['results']['nested selected']['chi2_dof'].shape, (len(items),))

    def test_prepare_excludes_bound_fits_and_detects_stale_theory(self):
        items = synthetic_items()[:2]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'transfer_study_source_z'
            path.mkdir()
            with (path / 'training_summary.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=items[0]['theory'].keys())
                writer.writeheader()
                writer.writerows(item['theory'] for item in items)
            rows, planes = [], {}
            for index, item in enumerate(items):
                plane = item['plane']
                planes[item['key']] = plane
                rows.append(dict(plane, model='levy', form='moments', status='ok', at_bound=index == 1,
                                 params=[plane['E'], 1, item['n'], item['m']], H=item['H']))
            selected, excluded = prepare_levy_data(rows, planes, Path(tmp))
            self.assertEqual(len(selected), 1)
            self.assertEqual(len(excluded), 1)
            rows[0] = dict(rows[0], s=2 * rows[0]['s'])
            with self.assertRaisesRegex(ValueError, 'recompute scores'):
                prepare_levy_data(rows, planes, Path(tmp))

    def test_notebook_plots_and_nested_validation_run(self):
        items = synthetic_items()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'transfer_study_source_z'
            path.mkdir()
            with (path / 'training_summary.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=items[0]['theory'].keys())
                writer.writeheader()
                writer.writerows(item['theory'] for item in items)
            rows = []
            for item in items:
                plane = item['plane']
                rows.append(dict(plane, model='levy', form='moments', status='ok', at_bound=False,
                                 params=[plane['E'], 1, item['n'], item['m']], H=item['H']))
            context = dict(np=np, plt=plt, alt_rows=rows, settings={'data_dir': Path(tmp)},
                           alt_planes={item['key']: item['plane'] for item in items},
                           alt_select=lambda model, form: [r for r in rows if r['model'] == model and r['form'] == form])
            notebook = json.loads(Path('alt_distributions-COSMO_SLICS.ipynb').read_text(encoding='utf-8'))
            cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
            with patch.object(plt, 'show') as show, redirect_stdout(StringIO()) as output:
                for name in ('levy-parameter-plots', 'levy-cross-validation', 'levy-prediction-plots'):
                    exec(cells[name], context)
            self.assertEqual(show.call_count, 2)
            self.assertIn('Per held-out cosmology', output.getvalue())
            self.assertEqual(len(context['levy_cv']['choices']), 5)
        plt.close('all')

    def test_standalone_notebook_loads_cache_and_scores_every_plane(self):
        self.addCleanup(plt.close, 'all')
        items = synthetic_items()
        model = Levy('levy', SETTINGS)

        def write_csv(path, fields, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            theory = [item['theory'] for item in items]
            write_csv(root / 'transfer_study_source_z' / 'training_summary.csv', theory[0].keys(), theory)
            fits, bins, scores = [], [], []
            for item in items:
                name, index = item['key']
                plane = item['plane']
                key = dict(realisation=name, redshift_index=index)
                fits.append(dict(key, redshift=plane['z'], delta_mu_empty=plane['E'],
                                 gev_nu=0., gev_sigma=0.1, gev_xi=0.2, gev_hellinger=0.2))
                bins.extend(dict(key, x_left=left, x_right=right, count=count)
                            for left, right, count in zip(plane['edges'][:-1], plane['edges'][1:], plane['counts']))
                params = model.from_moments(plane['E'], 0., plane['s'], item['m'])
                for form in ('free', 'moments'):
                    scores.append(dict(key, **{k: plane[k] for k in ('E', 'z', 'K', 's', 'v_eta')},
                                       model='levy', form=form, status='ok', at_bound=False,
                                       H=item['H'], params=json.dumps(params.tolist())))
            write_csv(root / output_name / 'fit_parameters.csv', fits[0].keys(), fits)
            write_csv(root / output_name / 'histograms.csv', bins[0].keys(), bins)
            write_csv(root / 'cached' / 'scores.csv', row_names, scores)
            settings = dict(SETTINGS, data_dir=root, output_dir=root / 'cached')
            notebook = json.loads(Path('levy_redshift_prediction-COSMO_SLICS.ipynb').read_text(encoding='utf-8'))
            context = {}
            with patch('alt_distributions_cosmo_slics.SETTINGS', settings), \
                    patch.object(plt, 'show') as show, redirect_stdout(StringIO()) as output:
                for cell in notebook['cells']:
                    if cell['cell_type'] == 'code':
                        source = ''.join(cell['source']).replace("plot_realisation = '00'", "plot_realisation = '0'")
                        exec(source, context)
            self.assertEqual(show.call_count, 3)
            self.assertIn('Full-data constants', output.getvalue())
            self.assertEqual(context['fold_constants'].shape, (5, 3))
            self.assertEqual(set(context['predictions']), {item['key'] for item in items})
            for item in items:
                plane = item['plane']
                prediction = context['predictions'][item['key']]
                self.assertAlmostEqual(prediction['params'][0], plane['E'])
                np.testing.assert_allclose(model.moments(prediction['params']), [0, plane['s']**2], atol=1e-10)
                h, _ = binned_scores(plane['counts'], model.cdf(plane['edges'], prediction['params']))
                self.assertAlmostEqual(prediction['H'], h)


if __name__ == '__main__':
    unittest.main()
