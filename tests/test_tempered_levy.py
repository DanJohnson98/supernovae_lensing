import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import quad
from scipy.optimize import least_squares
from scipy.stats import geninvgauss

from fit_cosmo_slics import first_order_std, output_name
from alt_distributions_cosmo_slics import Levy, SETTINGS as ALT_SETTINGS
from tempered_levy_cosmo_slics import (MEAN_MODEL, SETTINGS, TemperedLevy, fit_plane, run,
                                     second_order_mean)


class TemperedLevyTests(unittest.TestCase):
    def test_gig_special_case_cdf_pdf_and_moments(self):
        rate = 4 * np.log(10) / 5
        model = TemperedLevy(rate)
        p = np.array([0.13, 0.2, 4.5, 1.])
        omega = 2 * np.sqrt(rate * p[1])
        scale = np.sqrt(p[1] / rate)
        x = np.array([-np.inf, -0.13, -0.12, -0.05, 0., 0.2, np.inf])
        np.testing.assert_allclose(model.cdf(x, p), geninvgauss.cdf(x + p[0], 1 - p[2], omega, scale=scale),
                                   atol=1e-10)
        np.testing.assert_allclose(model.pdf(x[2:-1], p),
                                   geninvgauss.pdf(x[2:-1] + p[0], 1 - p[2], omega, scale=scale), rtol=1e-9)
        mean, variance = geninvgauss.stats(1 - p[2], omega, scale=scale, moments='mv')
        np.testing.assert_allclose(model.moments(p), [mean - p[0], variance], rtol=1e-8)

    def test_moment_solver_and_independent_quadrature(self):
        model = TemperedLevy(4 * np.log(10) / 5)
        for E, s, m in ((0.02, 0.005, 1.), (0.1265, 0.065, 2.), (0.4, 0.1, 3.)):
            with self.subTest(E=E, m=m):
                p = model.from_moments(E, 0., s, m)
                np.testing.assert_allclose(model.moments(p), [0, s**2], atol=1e-10)
                _, a, n, _ = p
                density = lambda N: N**(-n) * np.exp(-(a / N)**m - model.rate * N)
                norm = quad(density, 0, np.inf)[0]
                expected = quad(density, 0, E)[0] / norm
                self.assertAlmostEqual(model.cdf(np.array([0.]), p)[0], expected, places=8)
                self.assertEqual(model.cdf(np.array([-np.inf, -E, np.inf]), p).tolist(), [0., 0., 1.])

    def test_long_tail_second_moment_against_gig(self):
        rate = 1e-8
        p = [0.1, 0.2, 3.01, 1.]
        mean, var = TemperedLevy(rate).moments(p)
        expected_mean, expected_var = geninvgauss.stats(
            1 - p[2], 2 * np.sqrt(rate * p[1]), scale=np.sqrt(p[1] / rate), moments='mv')
        np.testing.assert_allclose([mean, var], [expected_mean - p[0], expected_var], rtol=1e-8)

    def test_small_cutoff_approaches_original_levy(self):
        p = [0.12, 0.15, 5.5, 1.7]
        x = np.array([-np.inf, -0.12, -0.08, 0., 0.1, 0.5, np.inf])
        expected = Levy('levy', ALT_SETTINGS).cdf(x, p)
        actual = TemperedLevy(1e-9).cdf(x, p)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_free_and_constrained_fits_recover_synthetic_histogram(self):
        model = TemperedLevy(4 * np.log(10) / 5)
        E, s = 0.1265, 0.065
        p = model.from_moments(E, second_order_mean(s), s, 2.)
        edges = np.r_[-np.inf, np.linspace(-0.11, 0.25, 30), np.inf]
        counts = 1e6 * np.diff(model.cdf(edges, p))
        plane = dict(realisation='00', redshift_index=0, z=1., E=E, s=s, K=.06, v_eta=.25,
                     edges=edges, counts=counts)
        rows = fit_plane(plane, model.rate, forms=('free', 'endpoint', 'moments'))
        for row in rows:
            self.assertEqual(row['status'], 'ok')
            self.assertLess(row['H'], 1e-6)
            np.testing.assert_allclose(json.loads(row['params']), p, rtol=1e-4, atol=1e-6)
        self.assertEqual([r['n_fit'] for r in rows], [4, 3, 1])

    def test_nonconverged_optimizer_start_is_reported(self):
        model = TemperedLevy(SETTINGS['tail_rate'])
        E, s = 0.1265, 0.065
        p = model.from_moments(E, 0., s, 2.)
        edges = np.r_[-np.inf, np.linspace(-0.11, 0.25, 30), np.inf]
        plane = dict(realisation='00', redshift_index=0, z=1., E=E, s=s, K=.06, v_eta=.25,
                     edges=edges, counts=1e5 * np.diff(model.cdf(edges, p)))
        calls = 0

        def sometimes_fails(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return SimpleNamespace(success=False, message='evaluation limit')
            return least_squares(*args, **kwargs)

        with patch('tempered_levy_cosmo_slics.least_squares', side_effect=sometimes_fails):
            row = fit_plane(plane, model.rate, forms=('endpoint',))[0]
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['failed_starts'], 1)
        self.assertEqual(row['fit_warning'], 'evaluation limit')

    def test_runner_writes_separate_cache_without_overwriting(self):
        model = TemperedLevy(SETTINGS['tail_rate'])
        E, s = 0.1265, 0.065
        p = model.from_moments(E, 0., s, 2.)
        edges = np.r_[-np.inf, np.linspace(-0.11, 0.25, 30), np.inf]
        plane = dict(realisation='00', redshift_index=0, z=1., E=E, s=s, K=.06, v_eta=.25,
                     edges=edges, counts=1e5 * np.diff(model.cdf(edges, p)))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'tempered'
            settings = dict(SETTINGS, output_dir=output, processes=1)
            with patch('tempered_levy_cosmo_slics.load_planes', return_value=[plane]), redirect_stdout(StringIO()):
                run(settings)
                with self.assertRaises(FileExistsError):
                    run(settings)
            with (output / 'scores.csv').open(newline='') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r['form'] for r in rows], ['free', 'moments'])
            self.assertTrue(all(r['status'] == 'ok' for r in rows))
            self.assertEqual(json.loads((output / 'settings.json').read_text())['tail_rate'], model.rate)

    def test_notebook_end_to_end(self):
        self.addCleanup(plt.close, 'all')
        model = TemperedLevy(SETTINGS['tail_rate'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'tempered'
            output.mkdir()
            settings = dict(SETTINGS, data_dir=str(root), output_dir=str(output), processes=1)
            (output / 'settings.json').write_text(json.dumps(
                dict({k: v for k, v in settings.items() if k != 'processes'}, mean_model=MEAN_MODEL)))
            fit_rows, theory_rows, bins, scores = [], [], [], []
            for group in range(4):
                for index in range(2):
                    name, z = str(group), 0.5 + 0.3 * index
                    K, v = 0.04 + .01 * index + .002 * group, 0.06 + .02 * index + .004 * group
                    E = 5 * np.log1p(K) / np.log(10)
                    s = float(first_order_std(K**2 * v))
                    m = np.exp(.5 + .4 * np.log(s / E) + .1 * np.log(z))
                    p = model.from_moments(E, second_order_mean(s), s, m)
                    edges = np.r_[-np.inf, np.linspace(-.9 * E, 3 * s, 16), np.inf]
                    counts = 1e5 * np.diff(model.cdf(edges, p))
                    base = dict(realisation=name, redshift_index=index)
                    fit_rows.append(dict(base, redshift=z, delta_mu_empty=E, gev_nu=0., gev_sigma=.1,
                                         gev_xi=.2, gev_hellinger=.2))
                    theory_rows.append(dict(base, redshift=z, K=K, variance_eta=v, OM=.25 + .02 * group,
                                            S8=.75 + .02 * group, h=.65 + .01 * group, w0=-1.))
                    bins.extend(dict(base, x_left=l, x_right=r, count=c)
                                for l, r, c in zip(edges[:-1], edges[1:], counts))
                    for form in ('free', 'moments'):
                        scores.append(dict(base, z=z, E=E, s=s, K=K, v_eta=v, model='tempered_levy',
                                           form=form, status='ok', at_bound=False, H=0., params=json.dumps(p.tolist())))

            def write(path, rows):
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('w', newline='') as file:
                    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)

            write(root / output_name / 'fit_parameters.csv', fit_rows)
            write(root / output_name / 'histograms.csv', bins)
            write(root / 'transfer_study_source_z' / 'training_summary.csv', theory_rows)
            write(output / 'scores.csv', scores)
            notebook = json.loads(Path('tempered_levy_prediction-COSMO_SLICS.ipynb').read_text(encoding='utf-8'))
            context = {}
            with patch('tempered_levy_cosmo_slics.SETTINGS', settings), patch.object(plt, 'show') as show, \
                    redirect_stdout(StringIO()) as text:
                for cell in notebook['cells']:
                    if cell['cell_type'] == 'code':
                        source = ''.join(cell['source']).replace("plot_realisation = '00'", "plot_realisation = '0'")
                        exec(source, context)
            self.assertEqual(show.call_count, 4)
            self.assertEqual(len(context['predictions']), 8)
            self.assertEqual(context['fold_constants'].shape, (4, 3))
            self.assertIn('0 held-out predictions failed', text.getvalue())


if __name__ == '__main__':
    unittest.main()
