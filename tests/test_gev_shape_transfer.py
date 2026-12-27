import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
from scipy.special import expit
from scipy.stats import genextreme

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize

from fit_cosmo_slics import binned_scores, first_order_std, gev_cdf, sigma_from_std
from gev_shape_transfer import (fit_relaxed_endpoint, predict_cosmology, predict_shapes,
                                validate_shapes, zero_mean_parameters)
from transfer_cosmo_slics import default_settings


class ShapeTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Interleave unequal redshift grids so a row split would leak the test cosmology.
        cls.rows = [dict(realisation=str(i), redshift=z, OM=0.22 + i*0.03, S8=0.75 + i*0.02,
                         h=0.7, w0=-1., K=0.04*z**1.6*(1 + i/8), DA_Mpc=1800*z/(1+z),
                         variance_eta=0.12/z**1.2*(1 + i/12), sample_std_mag=99.)
                    for z in (0.35, 0.6, 1., 1.5, 2.4) for i in range(6) if z < 2 or i % 2]
        v, K = (np.array([row[key] for row in cls.rows]) for key in ('variance_eta', 'K'))
        cls.free = 0.1 * np.log(v/0.1)
        cls.star = 0.5 * expit(-0.8 + 0.5 * np.log(v/0.1))
        cls.endpoint = 5 * np.log1p(K) / np.log(10)
        cls.std = first_order_std(v * K**2)
        cls.bins = []
        for xi, E, std in zip(cls.star, cls.endpoint, cls.std):
            scale = sigma_from_std(std, xi)
            inner = genextreme.ppf(np.arange(1, 40)/40, -xi, loc=-E+scale/xi, scale=scale)
            cls.bins.append((np.r_[-np.inf, inner, np.inf], np.full(40, 1000)))
        cls.study = validate_shapes(cls.rows, cls.free, cls.star, cls.bins)

    def test_nested_choice_matches_calibration_with_whole_cosmology_removed(self):
        test = np.array([row['realisation'] == '5' for row in self.rows])
        other = validate_shapes([r for r, keep in zip(self.rows, ~test) if keep],
                                self.free[~test], self.star[~test],
                                [b for b, keep in zip(self.bins, ~test) if keep])
        self.assertEqual(self.study['choices']['5'], other['model']['name'])
        query = [dict(row, sample_std_mag=-1.) for row, keep in zip(self.rows, test) if keep]
        prediction = predict_shapes(other['model'], query, allow_extrapolation=True)
        self.assertTrue(prediction['outside'].all())
        with self.assertRaisesRegex(ValueError, 'outside'):
            predict_shapes(other['model'], query)
        np.testing.assert_allclose(prediction['parameters'], self.study['selected']['parameters'][test])
        self.assertAlmostEqual(self.study['weights'][test].sum(), 1/6)

    def test_signed_free_shape_does_not_enter_the_constrained_pdf(self):
        changed = validate_shapes(self.rows, -self.free + 0.2, self.star, self.bins)
        original = self.study['selected']
        np.testing.assert_array_equal(original['parameters'], changed['selected']['parameters'])
        self.assertFalse(np.allclose(self.study['results']['Log v']['free_xi'],
                                     changed['results']['Log v']['free_xi']))
        nu, scale, xi = original['parameters'].T
        np.testing.assert_allclose(nu - scale/xi, -self.endpoint)
        np.testing.assert_allclose(genextreme.std(-xi, scale=scale), self.std)
        np.testing.assert_allclose(xi, self.star, atol=1e-4)
        self.assertLess(original['H'].max(), 0.002)

    def test_held_out_histograms_and_shapes_cannot_choose_their_own_model(self):
        test = np.array([row['realisation'] == '5' for row in self.rows])
        target = self.star.copy()
        target[test] = 0.475
        bins = list(self.bins)
        for i in np.flatnonzero(test):
            edges, counts = bins[i]
            bins[i] = edges, np.arange(1, len(counts) + 1)**3
        changed = validate_shapes(self.rows, self.free, target, bins)
        self.assertEqual(changed['choices']['5'], self.study['choices']['5'])
        np.testing.assert_array_equal(changed['selected']['parameters'][test],
                                      self.study['selected']['parameters'][test])
        self.assertGreater(changed['selected']['H'][test].min(), 0.1)

    def test_no_fit_reference_matches_the_first_order_mean_and_variance(self):
        reference = self.study['results']['Mean closure']
        nu, scale, xi = reference['parameters'].T
        np.testing.assert_allclose(genextreme.mean(-xi, loc=nu, scale=scale), 0, atol=1e-10)
        np.testing.assert_allclose(genextreme.std(-xi, scale=scale), self.std)
        for (edges, counts), params, score in zip(self.bins, reference['parameters'], reference['H']):
            loc, sigma, shape = params
            prob = np.diff(genextreme.cdf(edges, -shape, loc=loc, scale=sigma))
            self.assertAlmostEqual(score, np.linalg.norm(np.sqrt(prob) - np.sqrt(counts/counts.sum())) / np.sqrt(2))

    def test_zero_mean_prediction_uses_only_theory_and_is_not_clipped(self):
        K = np.array([0.1, 0.3])
        variance = K**2 * np.array([0.04, 1000000.])
        parameters = zero_mean_parameters(K, variance)
        nu, sigma, xi = parameters.T
        self.assertGreater(xi[1], 0.499)
        np.testing.assert_allclose(nu - sigma/xi, -5*np.log1p(K)/np.log(10), atol=1e-14)
        np.testing.assert_allclose(genextreme.mean(-xi, loc=nu, scale=sigma), 0, atol=1e-12)
        np.testing.assert_allclose(genextreme.std(-xi, scale=sigma), first_order_std(variance), rtol=2e-8)
        with self.assertRaisesRegex(ValueError, 'positive finite'):
            zero_mean_parameters([0, 0.1], variance)

    def test_relaxed_endpoint_recovers_known_pdf_and_reports_bounds(self):
        baseline, truth, std = 0.25, 0.15, 0.06
        K = np.expm1(truth * np.log(10) / 5)
        variance_kappa = (std * np.log(10) / 5)**2
        nu, sigma, xi = zero_mean_parameters(K, variance_kappa)[0]
        inner = genextreme.ppf(np.arange(1, 40)/40, -xi, loc=nu, scale=sigma)
        edges = np.r_[-np.inf, inner, np.inf]
        counts = np.full(40, 1000.)
        fit = fit_relaxed_endpoint(edges, counts, baseline, std)
        self.assertAlmostEqual(fit['endpoint'], -truth, places=6)
        self.assertLess(fit['H'], 1e-7)
        self.assertFalse(fit['at_bound'])
        fitted_nu, fitted_sigma, fitted_xi = fit['parameters']
        self.assertAlmostEqual(genextreme.mean(-fitted_xi, loc=fitted_nu, scale=fitted_sigma), 0)
        self.assertAlmostEqual(genextreme.std(-fitted_xi, scale=fitted_sigma), std)
        self.assertAlmostEqual(fitted_nu - fitted_sigma/fitted_xi, fit['endpoint'])
        self.assertIn(1., fit['ratios'])
        self.assertLess(fit['H'], fit['profile_H'][fit['ratios'] == 1][0])
        bounded = fit_relaxed_endpoint(edges, counts, baseline, std, ratio_bounds=(0.8, 2.))
        self.assertTrue(bounded['at_bound'])
        self.assertAlmostEqual(bounded['endpoint'], -baseline * 0.8)
        with self.assertRaisesRegex(ValueError, 'straddle 1'):
            fit_relaxed_endpoint(edges, counts, baseline, std, ratio_bounds=(1., 2.))

    def test_new_cosmology_uses_theory_only_and_converts_amplitude(self):
        # The pivots are inside the training ranges, even if no training row has L^2 = 0.
        row = dict(self.rows[2], redshift=1., K=0.1, variance_eta=0.1)
        cosmo = {key: row[key] for key in ('OM', 'S8', 'h', 'w0')}
        theory = {key: row[key] for key in ('K', 'variance_eta', 'DA_Mpc')}
        model = self.study['model']
        expected = predict_shapes(model, [row])
        with patch('gev_shape_transfer.matter_power') as power, \
                patch('gev_shape_transfer.descriptors', return_value=theory) as describe:
            result = predict_cosmology(model, cosmo, [row['redshift']], default_settings)
        np.testing.assert_allclose(result['parameters'], expected['parameters'])
        self.assertAlmostEqual(power.call_args.args[0]['sigma8'], cosmo['S8'] * np.sqrt(0.3 / cosmo['OM']))
        self.assertEqual(describe.call_args.args[0], row['redshift'])
        self.assertEqual(describe.call_args.args[3], default_settings)
        with self.assertRaisesRegex(ValueError, 'wa=0'):
            predict_cosmology(model, dict(cosmo, wa=0.2), [1.], default_settings)


class ClosureNotebookTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, 'all')
        root = Path(self.tmp.name)
        notebook = json.loads(Path('gev_cosmology_dependence-COSMO_SLICS.ipynb').read_text(encoding='utf-8'))
        self.cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
        keys = [('01', 1), ('00', 0), ('01', 0), ('00', 1), ('01', 2), ('00', 2)]
        redshifts = [0.8, 0.2, 0.2, 0.8, 1.3, 1.3]
        edges = np.array([-np.inf, -0.22, -0.15, -0.08, -0.01, 0.06, 0.13, 0.20, np.inf])
        values = np.linspace(-0.25, 0.25, 101)
        counts = np.diff(np.searchsorted(values, edges, side='left'))
        free = (-0.01, 0.08, 0.1)
        H, _ = binned_scores(counts, gev_cdf(edges, *free))
        fit_rows = {key: {'redshift': str(z), 'lens_redshift': str(z - 0.1),
                          'n_samples': str(len(values)), 'gev_hellinger': str(H)}
                    for key, z in zip(keys, redshifts)}
        hist_path = root / 'histograms.csv'
        with hist_path.open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(('realisation', 'redshift_index', 'x_left', 'x_right', 'count'))
            for name, index in reversed(keys):
                writer.writerows((name, index, left, right, count)
                                 for left, right, count in zip(edges[:-1], edges[1:], counts))
        for name in ('00', '01'):
            with (root / f'{name}_results').open('wb') as file:
                pickle.dump([{'delta_mus': -values} for _ in range(3)], file)
            with (root / f'{name}_results.csv').open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(('redshift_index', 'redshift', 'lens_redshift', 'delta_mus'))
                for index in range(3):
                    row = fit_rows[(name, index)]
                    writer.writerows((index, row['redshift'], row['lens_redshift'], value) for value in -values)
        theory_path = root / 'theory.csv'
        theory_path.touch()
        self.context = dict(csv=csv, np=np, plt=plt, Normalize=Normalize, genextreme=genextreme,
                            gev_cdf=gev_cdf, binned_scores=binned_scores, data_dir=root,
                            histogram_path=hist_path, theory_path=theory_path, fit_rows=fit_rows,
                            z=np.array(redshifts), in_range=np.array(redshifts) >= 0.3,
                            K=np.full(6, 0.1), v_eta=np.full(6, 0.04),
                            empty_beam=np.full(6, 5*np.log1p(0.1)/np.log(10)),
                            nu=np.full(6, free[0]), sigma=np.full(6, free[1]), xi=np.full(6, free[2]),
                            minimum_abs_xi=1e-3)
        source = self.cells['xi-only-fit']
        reader = source[source.index('def read_histograms'):source.index("if score_metric not in")]
        exec(reader, self.context)
        self.edges, self.counts = edges, counts

    def test_all_selected_planes_scores_tails_and_grid_curves(self):
        score_source = self.cells['closure-histogram-scores'].replace(
            "closure_input = 'saved'", "closure_input = 'pickle'")
        exec(score_source, self.context)
        records = self.context['closure_records']
        self.assertEqual({r['key'] for r in records}, {('00', 1), ('00', 2), ('01', 1), ('01', 2)})
        for r in records:
            self.assertTrue(np.isinf(r['predicted_chi2_dof']))
            for label in ('free', 'predicted'):
                cdf = gev_cdf(self.edges, *r[label])
                H, chi = binned_scores(self.counts, cdf)
                self.assertAlmostEqual(r[label + '_H'], H)
                self.assertAlmostEqual(r[label + '_chi2_dof'], chi / (len(self.counts) - 1 - (3 if label == 'free' else 0)))
                self.assertAlmostEqual(r[label + '_D_bin'],
                                       np.max(np.abs(np.cumsum(self.counts)/self.counts.sum() - cdf[1:])))
        figures = []
        plot_source = (self.cells['closure-histogram-plots']
                       .replace("closure_realisation = '00'", 'closure_realisation = None')
                       .replace('closure_columns = 4', 'closure_columns = 1')
                       .replace('closure_panels_per_page = 12', 'closure_panels_per_page = 1'))
        with patch.object(plt, 'show', side_effect=lambda: figures.append(plt.gcf())):
            exec(plot_source, self.context)
        self.assertEqual(len(figures), 1 + len(records))
        ordered = sorted(records, key=lambda r: (r['key'][0], r['z']))
        for figure, r in zip(figures[1:], ordered):
            lines = {line.get_label(): line for line in figure.axes[0].lines}
            for label in ('free', 'predicted'):
                line = lines[label]
                loc, scale, shape = r[label]
                np.testing.assert_allclose(line.get_ydata(),
                                           genextreme.pdf(line.get_xdata(), -shape, loc=loc, scale=scale))

    def test_raw_mismatch_and_missing_inputs_are_explicit(self):
        path = self.context['data_dir'] / '00_results'
        with path.open('wb') as file:
            pickle.dump([{'delta_mus': np.linspace(-1, 1, 101)} for _ in range(3)], file)
        source = self.cells['closure-histogram-scores'].replace(
            "closure_input = 'saved'", "closure_input = 'pickle'")
        with self.assertRaisesRegex(ValueError, 'raw samples do not reproduce'):
            exec(source, self.context)
        self.context['theory_path'] = self.context['data_dir'] / 'missing.csv'
        exec(self.cells['closure-histogram-scores'], self.context)
        self.assertEqual(self.context['closure_records'], [])

    def test_csv_samples_reproduce_saved_counts(self):
        source = self.cells['closure-histogram-scores'].replace(
            "closure_input = 'saved'", "closure_input = 'csv'")
        exec(source, self.context)
        self.assertEqual(len(self.context['closure_records']), 4)

    def test_relaxed_comparison_and_constraint_plot_cover_selected_planes(self):
        exec(self.cells['closure-histogram-scores'], self.context)
        exec(self.cells['relaxed-endpoint-fit'], self.context)
        records = self.context['relaxed_records']
        self.assertEqual({r['key'] for r in records}, {('00', 1), ('00', 2), ('01', 1), ('01', 2)})
        for r in records:
            self.assertLessEqual(r['relaxed_H'], r['predicted_H'] + 1e-9)
            loc, scale, shape = r['relaxed']
            self.assertAlmostEqual(loc - scale/shape, r['relaxed_endpoint'])
            self.assertAlmostEqual(genextreme.mean(-shape, loc=loc, scale=scale), 0)
            self.assertAlmostEqual(genextreme.std(-shape, scale=scale),
                                   first_order_std(0.1**2 * 0.04))
        figures, seen = [], set()

        def capture_figures():
            for number in plt.get_fignums():
                if number not in seen:
                    figures.append(plt.figure(number))
                    seen.add(number)

        source = (self.cells['relaxed-endpoint-plots']
                  .replace("relaxed_realisation = '00'", 'relaxed_realisation = None')
                  .replace('relaxed_columns = 4', 'relaxed_columns = 1')
                  .replace('relaxed_panels_per_page = 12', 'relaxed_panels_per_page = 1'))
        with patch.object(plt, 'show', side_effect=capture_figures):
            exec(source, self.context)
        self.assertEqual(len(figures), 1 + 2 * len(records))
        ordered = sorted(records, key=lambda r: (r['key'][0], r['z']))
        for figure, r in zip(figures[1::2], ordered):
            lines = {line.get_label(): line for line in figure.axes[0].lines}
            for label in ('free', 'predicted', 'relaxed'):
                loc, scale, shape = r[label]
                line = lines[label]
                with np.errstate(over='ignore', under='ignore'):
                    expected = genextreme.pdf(line.get_xdata(), -shape, loc=loc, scale=scale)
                np.testing.assert_allclose(line.get_ydata(), expected)
        for r, shape in zip(self.context['closure_records'], (-0.2, 0.2, 0.6, 1.1)):
            r['free'] = np.array([0., 0.08, shape])
        with patch.object(plt, 'show'), patch.object(
                genextreme, '_stats', side_effect=ValueError('Legacy SciPy moment broadcast error')):
            exec(self.cells['closure-relationship-plots'], self.context)
        np.testing.assert_array_equal(self.context['mean_mask'], [True, True, True, False])
        np.testing.assert_array_equal(self.context['variance_mask'], [True, True, False, False])
        np.testing.assert_allclose(self.context['free_mean'][:3],
                                   [genextreme.mean(c, scale=0.08) for c in (0.2, -0.2, -0.6)])
        np.testing.assert_allclose(self.context['free_variance'][:2],
                                   genextreme.var([0.2, -0.2], scale=0.08))
        np.testing.assert_array_equal(self.context['endpoint_mask'], [False, True, True, True])
        np.testing.assert_allclose(self.context['predicted_variance'], first_order_std(0.1**2 * 0.04)**2)
        self.assertAlmostEqual(self.context['free_endpoint'][1], -0.08/0.2)
        for r, shape in zip(self.context['closure_records'], (0., 0.0001, -0.1, 0.001)):
            r['free'] = np.array([0., 0.08, shape])
        with patch.object(plt, 'show'):
            exec(self.cells['closure-relationship-plots'], self.context)
        self.assertAlmostEqual(self.context['free_mean'][0], 0.08 * np.euler_gamma)
        np.testing.assert_array_equal(self.context['endpoint_mask'], [False, False, False, True])

    def test_new_cells_skip_when_closure_scores_are_missing(self):
        self.context['closure_records'] = []
        exec(self.cells['relaxed-endpoint-fit'], self.context)
        exec(self.cells['relaxed-endpoint-plots'], self.context)
        exec(self.cells['closure-relationship-plots'], self.context)
        self.assertEqual(self.context['relaxed_records'], [])
