import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import genextreme, norm

from convert_cosmo_slics_to_csv import realisations
from explore_gev_cosmology import growth_today
from fit_cosmo_slics_old import fit_names


class GEVPDFCrossValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook_path = Path(__file__).resolve().parents[1] / 'transfer_study-COSMO_SLICS.ipynb'
        notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
        cls.selected_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                 if 'def fit_cv_gev_model(' in ''.join(cell['source']))
        cls.all_cell = next(''.join(cell['source']) for cell in notebook['cells']
                            if ''.join(cell['source']).startswith('gev_cv_models = {}'))
        cls.two_selected_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                     if 'two_model = fit_cv_gev_model(' in ''.join(cell['source']))
        cls.two_all_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                if ''.join(cell['source']).startswith('two_cv_models = {}'))
        cls.fit_cells = [next(''.join(cell['source']) for cell in notebook['cells'] if marker in ''.join(cell['source']))
                         for marker in ('def positive_power_law_empty_beam(', 'def linear_mu_empty_beam(',
                                        'sigma_eb_fits = {}', 'xi_eb_fits = {}')]
        cls.export_cell = next(''.join(cell['source']) for cell in notebook['cells']
                               if 'def export_fit_columns(' in ''.join(cell['source']))
        cls.pivot_setup = next(''.join(cell['source']).split('def curve_errors', 1)[0]
                               for cell in notebook['cells'] if 'pivot_E = np.sqrt(' in ''.join(cell['source']))
        cls.xi_variance_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                    if 'xi_variance_groups = ' in ''.join(cell['source']))
        cls.variance_fit_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                     if 'def fit_shared_variance_models(' in ''.join(cell['source']))
        cls.variance_cv_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                    if 'shared_variance_cv_scores = []' in ''.join(cell['source']))
        cls.shared_grid_cell = next(''.join(cell['source']) for cell in notebook['cells']
                                   if 'shared_xi_model = ' in ''.join(cell['source']))
        cosmologies = np.array([[0.2 + i * 0.01, 0.7 + i * 0.006, -1] for i in range(26)])
        X = np.log(cosmologies[:, 1] / growth_today(cosmologies[:, 0], cosmologies[:, 2]))
        rows, theory, values, redshifts, quantities, histogram = [], [], [], [], [], []
        for i, group in enumerate(realisations):
            A, B, m, c = 0.13 + 0.05*X[i], 0.78 + 0.1*X[i], -0.17 - 0.04*X[i], 0.004 + 0.15*X[i]
            for index, (z, E) in enumerate(zip((0.1, 0.3, 0.6, 1, 1.5, 2),
                                                (0.004, 0.03, 0.08, 0.2, 0.32, 0.45))):
                mu, sigma, xi = 0.94*E**1.03, A*E**B, m*np.log10(E) + c
                edges = np.unique(np.r_[-np.inf, 0, genextreme.ppf(
                    np.linspace(0.02, 0.98, 20), -xi, loc=mu, scale=sigma), np.inf])
                counts = np.rint(1e6 * np.diff(genextreme.cdf(edges, -xi, loc=mu, scale=sigma))).astype(int)
                rows.append(dict(realisation=group, redshift_index=index, delta_mu_empty=E,
                                 n_samples=int(counts.sum())))
                theory.append(dict(realisation=group, OM=cosmologies[i, 0],
                                   S8=cosmologies[i, 1], w0=-1, h=0.7, sigma8=0.8,
                                   variance_eta=0.02 + 0.001*i + 0.03*z))
                values.append([0, 1, 1, mu, sigma, xi])
                redshifts.append(z)
                quantities.append([1000, 0.001, E])
                histogram.extend((group, index, left, right, int(count))
                                 for left, right, count in zip(edges[:-1], edges[1:], counts))
        cls.directory = tempfile.TemporaryDirectory()
        cls.fit_dir = Path(cls.directory.name)
        with (cls.fit_dir / 'histograms.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['realisation', 'redshift_index', 'N_left', 'N_right', 'count'])
            writer.writerows(histogram)
        cls.namespace = dict(
            np=np, plt=plt, csv=csv, fit_dir=cls.fit_dir, fit_names=fit_names,
            parameter_rows=rows, matched_theory=theory, fitted_parameters=np.array(values),
            fit_source_redshift=np.array(redshifts), cosmological_quantities=np.array(quantities),
            maximum_redshift=1.5, output_dir=cls.fit_dir,
            plane_key=lambda row: (row['realisation'], int(row['redshift_index'])),
            power_law_empty_beam=lambda E, A, B: A*np.asarray(E)**B,
            positive_power_law_empty_beam=lambda E, A, log_B: A*np.asarray(E)**np.exp(log_B),
            xi_empty_beam=lambda log_E, m, c: m*log_E + c,
        )
        with patch.object(plt, 'show'), redirect_stdout(io.StringIO()):
            exec(compile(cls.selected_cell, 'selected GEV CV cell', 'exec'), cls.namespace)
        plt.close('all')

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        plt.close('all')

    def test_prediction_excludes_all_held_out_parameters_and_refits_location(self):
        ns = self.namespace
        original = ns['fit_cv_gev_model']('00')
        held_out = ns['cv_groups'] == '00'
        parameters = ns['cv_parameters'].copy()
        try:
            ns['cv_parameters'][held_out] += np.array([1, 2, 3])
            unchanged = ns['fit_cv_gev_model']('00')
            np.testing.assert_array_equal(original['lines'], unchanged['lines'])
            self.assertEqual((original['mu_A'], original['mu_B']), (unchanged['mu_A'], unchanged['mu_B']))
            ns['cv_parameters'][~held_out, 0] *= 0.8
            changed = ns['fit_cv_gev_model']('00')
            self.assertAlmostEqual(changed['mu_A'], 0.8*original['mu_A'], places=6)
        finally:
            ns['cv_parameters'][:] = parameters
        self.assertNotIn('00', original['training_groups'])
        scores = ns['score_cv_cosmology']('00', original)
        self.assertEqual(len(scores), 6)
        self.assertFalse(scores[-2]['extrapolated'])
        self.assertTrue(scores[-1]['extrapolated'])
        self.assertLess(max(score['H'] for score in scores), 1e-4)

    def test_redshift_cut_applies_to_fits_and_export(self):
        ns = self.namespace
        with patch.object(plt, 'show'), redirect_stdout(io.StringIO()):
            for cell in self.fit_cells:
                exec(compile(cell, 'GEV parameter fits', 'exec'), ns)
                plt.close('all')
            exec(compile(self.export_cell, 'GEV fit export', 'exec'), ns)
        selected = ns['fit_source_redshift'] <= 1.5
        for key in ('mu_eb_selected', 'sigma_eb_selected', 'xi_eb_selected'):
            np.testing.assert_array_equal(ns[key], selected)
        self.assertEqual(ns['mu_eb_fit']['n_points'], 26 * 5)
        with (self.fit_dir / 'gev_empty_beam_fit_coefficients.csv').open(newline='') as file:
            exported = list(csv.DictReader(file))
        for row in exported:
            for prefix in ('mu_global', 'sigma', 'xi'):
                self.assertEqual(float(row[f'{prefix}_maximum_redshift']), 1.5)
                self.assertEqual(float(row[f'{prefix}_z_max']), 1.5)
        model = ns['fit_cv_gev_model']('00')
        self.assertEqual(model['n_training_planes'], 25 * 5)
        saved = ns['cv_parameters'].copy()
        try:
            ns['cv_parameters'][ns['fit_source_redshift'] > 1.5] += [1, 2, 3]
            unchanged = ns['fit_cv_gev_model']('00')
            np.testing.assert_array_equal(model['lines'], unchanged['lines'])
            self.assertEqual((model['mu_A'], model['mu_B']), (unchanged['mu_A'], unchanged['mu_B']))
            ns['cv_parameters'][ns['fit_source_redshift'] == 1.5, 0] *= 0.8
            included = ns['fit_cv_gev_model']('00')
            self.assertNotEqual(model['mu_A'], included['mu_A'])
        finally:
            ns['cv_parameters'][:] = saved

    def test_pivot_uses_common_range_after_redshift_cut(self):
        bounds = {
            'sigma_E_min_mag': [0.01, 0.02], 'xi_E_min_mag': [0.015, 0.01],
            'sigma_E_max_mag': [0.13, 0.18], 'xi_E_max_mag': [0.12, 0.16],
        }
        ns = dict(np=np, coefficient_column=lambda key: np.array(bounds[key]))
        exec(compile(self.pivot_setup, 'pivot setup', 'exec'), ns)
        self.assertAlmostEqual(ns['pivot_E'], np.sqrt(0.02 * 0.12))
        bounds['xi_E_min_mag'] = [0.2, 0.2]
        with self.assertRaisesRegex(ValueError, 'No common fitted E range'):
            exec(compile(self.pivot_setup, 'pivot setup', 'exec'), ns)

    def test_xi_reduced_variance_grid_uses_matched_planes_and_redshift_cut(self):
        ns = self.namespace
        with patch.object(plt, 'show'):
            exec(compile(self.xi_variance_cell, 'xi reduced variance plot', 'exec'), ns)
        for group, ax in zip(realisations, ns['axes'].flat):
            selected = ((ns['cv_groups'] == group) & (ns['fit_source_redshift'] >= 0.1)
                        & (ns['fit_source_redshift'] <= 1.5))
            expected_x = [float(row['variance_eta']) for row, keep in zip(ns['matched_theory'], selected) if keep]
            expected_y = ns['fitted_parameters'][selected, fit_names.index('gev_xi')]
            np.testing.assert_allclose(ax.collections[0].get_offsets(), np.column_stack((expected_x, expected_y)))
            np.testing.assert_allclose(ax.collections[0].get_array(), ns['fit_source_redshift'][selected])
            self.assertEqual((ax.get_xscale(), ax.get_yscale()), ('linear', 'linear'))
            self.assertFalse(ax.lines)
        plt.close('all')

    def test_shared_variance_models_predict_held_out_pdfs_without_leakage(self):
        ns = self.namespace
        original_parameters = ns['fitted_parameters'].copy()
        original_cv_parameters = ns['cv_parameters'].copy()
        original_v = [row['variance_eta'] for row in ns['matched_theory']]
        try:
            for i, row in enumerate(ns['matched_theory']):
                z = ns['fit_source_redshift'][i]
                group_index = realisations.index(row['realisation'])
                v = 0.1 / (0.25 + z) * (1 + (25 - group_index) * 0.0003)
                xi = 0.15 + 0.2 * (np.sqrt(v / 0.1) - 1)
                row['variance_eta'] = v
                ns['fitted_parameters'][i, fit_names.index('gev_xi')] = xi
                ns['cv_parameters'][i, 2] = xi
            with patch.object(plt, 'show'), redirect_stdout(io.StringIO()):
                exec(compile(self.xi_variance_cell, 'variance plot', 'exec'), ns)
                plt.close('all')
                for cell in (self.variance_fit_cell, self.variance_cv_cell):
                    exec(compile(cell, 'variance analysis', 'exec'), ns)
                    plt.close('all')
            scores = ns['shared_variance_cv_scores']
            self.assertEqual(len(scores), 26 * 6)
            self.assertEqual(len({(r['realisation'], r['redshift_index']) for r in scores}), 26 * 6)
            self.assertEqual(sum(r['extrapolated'] for r in scores), 28)
            self.assertTrue(scores[0]['extrapolated'])
            self.assertTrue(next(r['extrapolated'] for r in scores
                                 if r['realisation'] == 'FID' and r['redshift'] == 1.5))
            self.assertEqual(ns['shared_variance_cv_models']['00']['n_planes'], 25 * 5)
            np.testing.assert_allclose([r['xi_Power law'] for r in scores],
                                       [r['xi_fitted'] for r in scores], atol=1e-5)
            v = np.array([0.03, 0.1, 0.8])
            expected = 0.15 + 0.1 * np.log(v / 0.1)
            np.testing.assert_allclose(ns['xi_shared_power'](v, 0.15, 0.1, 0), expected)
            np.testing.assert_allclose(ns['xi_shared_power'](v, 0.15, 0.1, 1e-9), expected, atol=1e-9)
            record = scores[0]
            baseline = ns['score_cv_cosmology']('00', ns['fit_cv_gev_model']('00'))[0]
            self.assertEqual(record['H_log_E'], baseline['H'])
            for name in ('Power law', 'Logarithm'):
                parameters = baseline['parameters'].copy()
                parameters[2] = record[f'xi_{name}']
                self.assertAlmostEqual(record[f'H_{name}'],
                                       ns['cv_histogram_score'](baseline['edges'], baseline['counts'], parameters))
            output = io.StringIO()
            with patch.object(plt, 'show'), redirect_stdout(output):
                exec(compile(self.shared_grid_cell, 'shared PDF grid', 'exec'), ns)
            model_name = ns['shared_xi_model']
            score_by_plane = {(r['realisation'], r['redshift_index']): r for r in scores}
            for result, ax in zip(ns['shared_selected_scores'], ns['axes'].flat):
                summary = score_by_plane[(result['realisation'], result['redshift_index'])]
                self.assertEqual(result[f'H_{model_name}'], summary[f'H_{model_name}'])
                parameters = result['predicted_parameters'][model_name]
                np.testing.assert_array_equal(parameters[:2], result['baseline']['parameters'][:2])
                predicted_line = next(line for line in ax.lines if line.get_label().startswith('Predicted: H='))
                np.testing.assert_allclose(predicted_line.get_ydata(), genextreme.pdf(
                    result['baseline']['E'] - predicted_line.get_xdata(), -parameters[2],
                    loc=parameters[0], scale=parameters[1]))
                self.assertEqual(predicted_line.get_label(), f"Predicted: H={summary[f'H_{model_name}']:.3f}")
                self.assertTrue(any(line.get_label().startswith('Gaussian: H=') for line in ax.lines))
                self.assertIn(f"Source z={result['redshift']:.4g}: predicted H=", output.getvalue())
            plt.close('all')
            saved = ns['xi_variance_values'].copy()
            excluded = (ns['cv_groups'] == '00') | (ns['fit_source_redshift'] > 1.5)
            try:
                ns['xi_variance_values'][excluded] += 1000
                unchanged = ns['fit_shared_variance_models']('00')
                for name in ('Power law', 'Logarithm'):
                    np.testing.assert_array_equal(
                        unchanged['fits'][name]['coefficients'],
                        ns['shared_variance_cv_models']['00']['fits'][name]['coefficients'])
            finally:
                ns['xi_variance_values'][:] = saved
            training_point = (ns['cv_groups'] == '01') & (ns['fit_source_redshift'] == 0.6)
            try:
                ns['xi_variance_values'][training_point] += 0.1
                changed = ns['fit_shared_variance_models']('00')
                self.assertFalse(np.allclose(changed['fits']['Power law']['coefficients'],
                                             ns['shared_variance_cv_models']['00']['fits']['Power law']['coefficients']))
            finally:
                ns['xi_variance_values'][:] = saved
        finally:
            ns['fitted_parameters'][:] = original_parameters
            ns['cv_parameters'][:] = original_cv_parameters
            for row, v in zip(ns['matched_theory'], original_v):
                row['variance_eta'] = v
            plt.close('all')

    def test_hellinger_includes_both_tail_bins_and_rejects_invalid_scale(self):
        score = self.namespace['cv_histogram_score']
        probabilities = np.array([np.exp(-1), 1 - np.exp(-1)])
        expected = np.sqrt(0.5*np.sum((np.sqrt([0.25, 0.75]) - np.sqrt(probabilities))**2))
        self.assertAlmostEqual(score([-np.inf, 0, np.inf], [1, 3], [0, 1, 0]), expected)
        with self.assertRaises(ValueError):
            score([-np.inf, 0, np.inf], [1, 3], [0, 0, 0])
        with self.assertRaises(ValueError):
            score([-1, 0, 1], [1, 3], [0, 1, 0])

    def test_gaussian_score_uses_reflected_full_histogram(self):
        score = self.namespace['cv_gaussian_score']
        edges = np.array([-np.inf, 0, 0.1, np.inf])
        counts = np.array([2, 3, 5])
        endpoint, redshift = 0.05, 0.8
        probabilities = np.diff(norm.cdf((edges - endpoint) / (0.053 * redshift)))
        expected = np.sqrt(0.5 * np.sum((np.sqrt(counts / counts.sum()) -
                                          np.sqrt(probabilities))**2))
        self.assertAlmostEqual(score(edges, counts, endpoint, redshift), expected)
        with self.assertRaises(ValueError):
            score(edges, counts, endpoint, 0)

    def test_both_pdf_grids_show_and_print_gaussian_scores(self):
        ns = self.namespace
        output = io.StringIO()
        with patch.object(plt, 'show'), redirect_stdout(output):
            exec(compile(self.selected_cell, 'selected GEV CV cell', 'exec'), ns)
        for result, ax in zip(ns['cv_selected_scores'], ns['axes'].flat):
            line = next(line for line in ax.lines if line.get_label().startswith('Gaussian: H='))
            np.testing.assert_allclose(line.get_ydata(), norm.pdf(
                line.get_xdata(), scale=0.053 * result['redshift']))
            score = ns['cv_gaussian_score'](result['edges'], result['counts'], result['E'], result['redshift'])
            self.assertEqual(line.get_label(), f'Gaussian: H={score:.3f}')
            self.assertIn(f"Source z={result['redshift']:.4g}: Gaussian H={score:.4f}", output.getvalue())
        plt.close('all')

        output = io.StringIO()
        with patch('explore_gev_cosmology.linear_sigma1',
                   side_effect=lambda om, h, w0, sigma8: 2.5 * np.exp(0.3 * (om - 0.33)**2 + 0.1 * om)), \
                patch.object(plt, 'show'), redirect_stdout(output):
            exec(compile(self.two_selected_cell, 'two-predictor selected cell', 'exec'), ns)
        for result, ax in zip(ns['two_selected_scores'], ns['axes'].flat):
            line = next(line for line in ax.lines if line.get_label().startswith('Gaussian: H='))
            np.testing.assert_allclose(line.get_ydata(), norm.pdf(
                line.get_xdata(), scale=0.053 * result['redshift']))
            score = ns['cv_gaussian_score'](result['edges'], result['counts'], result['E'], result['redshift'])
            self.assertEqual(line.get_label(), f'Gaussian: H={score:.3f}')
            self.assertIn(f"Source z={result['redshift']:.4g}: Gaussian H={score:.4f}", output.getvalue())
        plt.close('all')

    def test_all_cosmologies_and_source_planes_are_scored_once(self):
        with patch.object(plt, 'show'), redirect_stdout(io.StringIO()):
            exec(compile(self.all_cell, 'all GEV CV cell', 'exec'), self.namespace)
        scores = self.namespace['gev_cv_scores']
        self.assertEqual(len(scores), 26*6)
        self.assertEqual(len({(score['realisation'], score['redshift_index']) for score in scores}), 26*6)
        self.assertEqual(sum(score['extrapolated'] for score in scores), 26)
        self.assertTrue(np.isfinite([score['H'] for score in scores]).all())
        self.assertLess(max(score['H'] for score in scores), 1e-4)
        plt.close('all')

    def test_two_predictors_refit_each_fold_and_score_all_planes(self):
        ns = self.namespace
        original = ns['cv_parameters'].copy()

        def sigma1(om, h, w0, sigma8):
            return 2.5 * np.exp(0.3 * (om - 0.33)**2 + 0.1 * om)

        try:
            for i, group in enumerate(realisations):
                feature = np.array([np.log(sigma1(0.2 + i * 0.01, 0.7, -1, 0.8) / 2.5),
                                    np.log(ns['cv_growth'][i] / 0.78)])
                A, B, m, c = np.array([0.13, 0.78, -0.17, 0.004]) + feature @ np.array(
                    [[0.08, 0.1, -0.04, 0.1], [0.03, -0.06, 0.02, 0.05]])
                selected = ns['cv_groups'] == group
                E = ns['cv_E'][selected]
                ns['cv_parameters'][selected, 1] = A * E**B
                ns['cv_parameters'][selected, 2] = m * np.log10(E) + c
            with patch('explore_gev_cosmology.linear_sigma1', side_effect=sigma1), \
                    patch.object(plt, 'show'), redirect_stdout(io.StringIO()):
                exec(compile(self.two_selected_cell, 'two-predictor selected cell', 'exec'), ns)
                exec(compile(self.two_all_cell, 'two-predictor all cell', 'exec'), ns)
            self.assertEqual(len(ns['two_cv_scores']), 26 * 6)
            self.assertEqual(len({(r['realisation'], r['redshift_index'])
                                  for r in ns['two_cv_scores']}), 26 * 6)
            self.assertTrue(np.isfinite([r['H'] for r in ns['two_cv_scores']]).all())
            for result in ns['two_cv_scores']:
                index = np.flatnonzero((ns['cv_groups'] == result['realisation']) &
                                       (ns['fit_source_redshift'] == result['redshift']))[0]
                np.testing.assert_allclose(result['parameters'], ns['cv_parameters'][index], rtol=1e-5, atol=1e-7)
            model = ns['two_cv_models']['00']
            ns['cv_parameters'][ns['cv_groups'] == '00'] += [1, 2, 3]
            unchanged = ns['fit_cv_gev_model']('00', ns['two_predictors'])
            np.testing.assert_array_equal(model['lines'], unchanged['lines'])
            self.assertEqual((model['mu_A'], model['mu_B']), (unchanged['mu_A'], unchanged['mu_B']))
            collinear = {group: np.array([1.0, 1.0]) for group in realisations}
            with self.assertRaisesRegex(ValueError, 'span the linear fit'):
                ns['fit_cv_gev_model']('00', collinear)
        finally:
            ns['cv_parameters'][:] = original
            plt.close('all')


if __name__ == '__main__':
    unittest.main()
