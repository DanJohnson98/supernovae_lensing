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
from scipy.integrate import quad
from scipy.optimize import brentq

from alt_distributions_cosmo_slics import SETTINGS, Model, make_models, run_comparison, score_plane
from fit_cosmo_slics import first_order_std, output_name

K, V_ETA = 0.06, 0.25
E = 5 * np.log1p(K) / np.log(10)
S = float(first_order_std(K**2 * V_ETA))
TRUTH = dict(gev=[-0.03, 0.03, 0.25], shifted_gamma=[0.9 * E, 3., 0.04], shifted_lognormal=[0.9 * E, -2.1, 0.45],
             kappa_lognormal=[1.1 * E, -0.1, 0.45], transformed_lognormal=[0.9 * E, -1.6, 0.4],
             levy=[0.9 * E, 0.15, 5.5, 1.7], magnification_levy=[0.9 * E, 0.4, 1.5],
             gig=[0.9 * E, -0.5, (E / S)**2, E])


def exact_histogram(model, p, bins=40, total=1e6):
    lower = max(model.lower(p), -1)
    edges = [brentq(lambda x: model.cdf(np.array([x]), p)[0] - q, lower + 1e-12, 5)
             for q in np.arange(1, bins) / bins]
    edges = np.r_[-np.inf, edges, np.inf]
    return edges, np.round(total * np.diff(model.cdf(edges, p)))


def plane(edges, counts, realisation='00', index=0, z=1.):
    return dict(realisation=realisation, redshift_index=index, z=z, E=E, s=S, K=K, v_eta=V_ETA,
                edges=edges, counts=counts)


class ModelTests(unittest.TestCase):
    def test_free_fits_recover_every_model(self):
        models = make_models(SETTINGS)
        for key, model in models.items():
            p = np.array(TRUTH[key])
            edges, counts = exact_histogram(model, p)
            rows = score_plane(plane(edges, counts), dict(SETTINGS, models=(key,), forms=('free', 'endpoint')))
            free = rows[0]
            with self.subTest(key):
                self.assertEqual(free['status'], 'ok')
                self.assertLess(free['H'], 1e-6)
                np.testing.assert_allclose(json.loads(free['params']), p, rtol=1e-4, atol=1e-6)
                self.assertAlmostEqual(free['endpoint_offset'], model.lower(p) + E)
                self.assertAlmostEqual(rows[1]['endpoint_offset'], 0, places=12)
                self.assertLessEqual(free['H'], rows[1]['H'])

    def test_predictions_impose_endpoint_zero_mean_and_variance(self):
        models = make_models(SETTINGS)
        theory = dict(E=E, s=S, K=K, v_eta=V_ETA)
        for key in ('gev', 'shifted_gamma', 'shifted_lognormal', 'transformed_lognormal', 'levy'):
            p, _ = models[key].predict(theory)
            mean, var = models[key].moments(p)
            with self.subTest(key):
                self.assertAlmostEqual(models[key].lower(p), -E, places=12)
                self.assertAlmostEqual(mean, 0, places=9)
                self.assertAlmostEqual(np.sqrt(var), S, places=9)
        p, _ = models['kappa_lognormal'].predict(theory)
        np.testing.assert_allclose(p, [E, -np.log1p(V_ETA) / 2, np.sqrt(np.log1p(V_ETA))])
        self.assertAlmostEqual(models['kappa_lognormal'].lower(p), -E)

    def test_gig_prediction_moments_tail_and_support(self):
        model = make_models(SETTINGS)['gig']
        p, solutions = model.predict(dict(E=E, s=S))
        mean, var = model.moments(p)
        self.assertEqual(solutions, 1)
        self.assertAlmostEqual(mean, 0, places=9)
        self.assertAlmostEqual(var, S**2, places=9)
        self.assertAlmostEqual(p[2] / (2 * p[3]), SETTINGS['tail_rate'])
        np.testing.assert_allclose(model.cdf(np.array([-np.inf, -E, np.inf]), p), [0, 0, 1])
        numeric_mean = quad(lambda x: x * model.pdf(x, p), -E, np.inf)[0]
        numeric_var = quad(lambda x: x**2 * model.pdf(x, p), -E, np.inf)[0]
        self.assertAlmostEqual(numeric_mean, 0, places=7)
        self.assertAlmostEqual(numeric_var, var, places=7)
        narrow, _ = model.predict(dict(E=0.1, s=0.01))
        np.testing.assert_allclose(model.moments(narrow), [0, 0.01**2], atol=1e-9)

    def test_analytic_moments_match_numerical_integration(self):
        levy = make_models(SETTINGS)['levy']
        p = np.array(TRUTH['levy'])
        np.testing.assert_allclose(levy.moments(p), Model.moments(levy, p), rtol=1e-6)
        p = levy.from_moments(E, 0., S, 2.)
        np.testing.assert_allclose(levy.moments(p), [0, S**2], atol=1e-12)

    def test_magnification_levy_unit_mean_and_variance_floor(self):
        model = make_models(SETTINGS)['magnification_levy']
        wide = dict(E=E, s=0.15, K=K, v_eta=V_ETA)
        p, roots = model.predict(wide)
        self.assertGreaterEqual(roots, 1)
        self.assertAlmostEqual(np.sqrt(model.moments(p)[1]), 0.15, places=8)
        A_min = 10**(-0.4 * E)
        mean_A = A_min + quad(lambda A: model.sf(np.array([2.5 * np.log10(A)]), p)[0], A_min, np.inf, limit=400)[0]
        self.assertAlmostEqual(mean_A, 1, places=6)
        with self.assertRaisesRegex(RuntimeError, 'smallest sd'):
            model.predict(dict(E=E, s=S, K=K, v_eta=V_ETA))

    def test_moments_form_only_for_levy_and_failures_are_recorded(self):
        model = make_models(SETTINGS)['shifted_gamma']
        edges, counts = exact_histogram(model, np.array(TRUTH['shifted_gamma']))
        rows = score_plane(plane(edges, counts), SETTINGS)
        found = {(r['model'], r['form']) for r in rows}
        self.assertIn(('levy', 'moments'), found)
        self.assertNotIn(('gev', 'moments'), found)
        failed = [r for r in rows if r['status'] != 'ok']
        self.assertEqual([(r['model'], r['form']) for r in failed], [('magnification_levy', 'predicted')])
        levy = [r for r in rows if r['model'] == 'levy']
        self.assertEqual([r['n_fit'] for r in levy], [4, 3, 1, 0])
        for r in levy:
            self.assertEqual(r['dof'], len(counts) - 1 - r['n_fit'])


class RunAndNotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, 'all')
        root = Path(self.tmp.name)
        fit_dir, theory_dir = root / output_name, root / 'transfer_study_source_z'
        fit_dir.mkdir()
        theory_dir.mkdir()
        gamma = make_models(SETTINGS)['shifted_gamma']
        edges, counts = exact_histogram(gamma, np.array(TRUTH['shifted_gamma']), bins=30, total=1e5)
        planes = [('00', 0, 0.2), ('00', 1, 0.8), ('01', 0, 0.9), ('01', 1, 1.4)]
        with (fit_dir / 'fit_parameters.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('realisation', 'redshift_index', 'redshift', 'delta_mu_empty', 'gev_nu', 'gev_sigma',
                             'gev_xi', 'gev_hellinger'))
            writer.writerows((name, index, z, E, -0.03, 0.03, 0.25, 0.1) for name, index, z in planes)
        with (theory_dir / 'training_summary.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('realisation', 'redshift_index', 'redshift', 'K', 'variance_eta', 'OM', 'S8', 'h', 'w0'))
            writer.writerows((name, index, z, K, V_ETA, 0.3, 0.8, 0.7, -1.) for name, index, z in planes)
        with (fit_dir / 'histograms.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('realisation', 'redshift_index', 'x_left', 'x_right', 'count'))
            for name, index, _ in planes:
                writer.writerows((name, index, left, right, count)
                                 for left, right, count in zip(edges[:-1], edges[1:], counts))
        self.settings = dict(SETTINGS, models=('gev', 'shifted_gamma', 'levy', 'magnification_levy'),
                             processes=1, data_dir=root, output_dir=root / 'out')

    def test_run_caches_and_notebook_cells_execute(self):
        with redirect_stdout(StringIO()):
            rows = run_comparison(self.settings)
        self.assertEqual({(r['realisation'], r['redshift_index']) for r in rows}, {('00', 1), ('01', 0), ('01', 1)})
        self.assertEqual(len(rows), 3 * (3 + 3 + 4 + 3))
        gamma_free = [r for r in rows if r['model'] == 'shifted_gamma' and r['form'] == 'free']
        self.assertTrue(all(r['H'] < 1e-6 for r in gamma_free))
        with patch('alt_distributions_cosmo_slics.score_plane', side_effect=AssertionError('recomputed')), \
                redirect_stdout(StringIO()) as out:
            cached = run_comparison(self.settings)
        self.assertIn('Loaded cached', out.getvalue())
        self.assertEqual(len(cached), len(rows))

        notebook = json.loads(Path('alt_distributions-COSMO_SLICS.ipynb').read_text(encoding='utf-8'))
        cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
        context = {}
        shown = []
        with patch.object(plt, 'show', side_effect=lambda: shown.append(plt.gcf())), \
                redirect_stdout(StringIO()) as out:
            for cell in cells:
                source = ''.join(cell['source'])
                if cell['id'] == 'alt-load':
                    source = source.replace('settings = dict(SETTINGS, processes=1)', 'settings = test_settings')
                    context['test_settings'] = self.settings
                if cell['id'] == 'levy-cross-validation':
                    source = source.replace('levy_include_bound = False', 'levy_include_bound = True')
                exec(source, context)
        self.assertEqual(len(shown), 6)
        self.assertIn('Magnification Levy (n=3) (predicted): 3 failed', out.getvalue())

    def test_new_model_extends_existing_cache_without_refitting(self):
        settings = dict(self.settings, models=('levy',), forms=('predicted',))
        with redirect_stdout(StringIO()):
            old = run_comparison(settings)
        expanded = dict(settings, models=('levy', 'shifted_gamma'))
        import alt_distributions_cosmo_slics as module
        score = module._score_job

        def check_new_only(job):
            self.assertEqual(job[1]['models'], ('shifted_gamma',))
            return score(job)

        with patch.object(module, '_score_job', side_effect=check_new_only), redirect_stdout(StringIO()):
            rows = run_comparison(expanded)
        self.assertEqual(len(rows), len(old) * 2)
        for before, after in zip(old, [r for r in rows if r['model'] == 'levy']):
            self.assertEqual(before['H'], after['H'])
            np.testing.assert_array_equal(before['params'], after['params'])


if __name__ == '__main__':
    unittest.main()
