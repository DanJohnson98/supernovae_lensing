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

from fit_cosmo_slics import quantile_histogram
from resolution_cosmo_slics import analyse_plane, read_rows
from tempered_resolution_m_cosmo_slics import run as run_m_only
from tempered_levy_cosmo_slics import (MEAN_MODEL, SETTINGS as NATIVE_SETTINGS, TemperedLevy,
                                     second_order_mean)
from tempered_resolution_cosmo_slics import load_calibration, make_figures, run


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class TemperedResolutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, 'all')
        self.root = Path(self.tmp.name)
        self.reference = self.root / 'reference'
        self.native = self.root / 'native'
        self.output = self.root / 'output'
        self.names = ['00', '01', '02']
        self.kappa = np.random.default_rng(42).normal(0., 0.015, size=(16, 16))
        K, v = 0.06, 0.16
        E = 5 * np.log1p(K) / np.log(10)
        self.old_settings = dict(data_dir=str(self.root), maps_dir=str(self.root), realisations=self.names,
                                 factors=[1, 2], repeats=1, samples=300, bins=20, seed=7)
        self.reference.mkdir()
        (self.reference / 'settings.json').write_text(json.dumps(self.old_settings), encoding='utf-8')
        (self.root / 'COSMO-SLICS_redshifts.csv').write_text('0.4\n' * 26, encoding='utf-8')
        desc = {block: (4.6 * block, dict(endpoint=E, K=K, variance_eta=v / block,
                                         variance_eta_khalf=0.8 * v / block)) for block in (1, 2)}
        old_rows = [dict(realisation='00', redshift_index=0, lens_redshift=0.4, redshift=0.8, **row)
                    for row in analyse_plane(self.kappa, (1, 2), 300, 1, [7, 0, 0], 20, .001, desc)]
        write_rows(self.reference / '00' / 'resolution_summary.csv', old_rows)
        native_meta = dict(data_dir=str(self.root), tail_rate=NATIVE_SETTINGS['tail_rate'], mean_model=MEAN_MODEL)
        self.native.mkdir()
        (self.native / 'settings.json').write_text(json.dumps(native_meta), encoding='utf-8')
        theory, scores = [], []
        model = TemperedLevy(NATIVE_SETTINGS['tail_rate'])
        for i, name in enumerate(self.names):
            for index, z in enumerate((0.8, 2.3, 2.31)):
                ki = K if name == '00' and index == 0 else K + 0.003 * i + 0.002 * index
                vi = v if name == '00' and index == 0 else v + 0.02 * i + 0.01 * index
                ei = 5 * np.log1p(ki) / np.log(10)
                si = 5 / np.log(10) * ki * np.sqrt(vi)
                p = model.from_moments(ei, second_order_mean(si), si, 1.4 + 0.1 * i)
                theory.append(dict(realisation=name, redshift_index=index, redshift=z, K=ki, variance_eta=vi,
                                   OM=.28 + .02 * i, S8=.8, h=.7, w0=-1.))
                scores.append(dict(realisation=name, redshift_index=index, z=z, K=ki, v_eta=vi,
                                   model='tempered_levy', form='moments', status='ok', at_bound=False,
                                   params=json.dumps(p.tolist())))
        write_rows(self.root / 'transfer_study_source_z' / 'training_summary.csv', theory)
        write_rows(self.native / 'scores.csv', scores)
        self.settings = dict(resolution_dir=self.reference, native_dir=self.native, output_dir=self.output,
                             maps_dir=self.root)

    def test_native_folds_do_not_use_held_out_cosmology(self):
        first = load_calibration(self.native, self.names)
        path = self.native / 'scores.csv'
        with path.open(newline='') as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            if row['realisation'] == '00':
                p = json.loads(row['params'])
                p[3] *= 3
                row['params'] = json.dumps(p)
        write_rows(path, rows)
        second = load_calibration(self.native, self.names)
        np.testing.assert_array_equal(first['folds']['00']['coefficients'], second['folds']['00']['coefficients'])
        self.assertFalse(np.array_equal(first['full']['coefficients'], second['full']['coefficients']))

    def test_native_calibration_includes_upper_boundary_but_not_higher_planes(self):
        calibration = load_calibration(self.native, self.names)
        self.assertEqual(calibration['usable'], 6)
        self.assertEqual(calibration['excluded'], 3)
        for law in (calibration['full'], *calibration['folds'].values()):
            self.assertAlmostEqual(np.exp(law['ranges']['log(z)'][1]), 2.3)
        self.assertIn(('00', 2), calibration['theory'])

    def test_array_run_matches_old_sweep_and_notebook_displays(self):
        with patch.dict('os.environ', {'SLURM_ARRAY_TASK_ID': '0'}), \
                patch('tempered_resolution_cosmo_slics.load_convergence_map', return_value=self.kappa), \
                redirect_stdout(StringIO()):
            run(self.settings)
            run(self.settings)
        rows = read_rows(self.output / '00' / 'resolution_summary.csv')
        self.assertEqual(len(rows), 2)
        self.assertEqual({row['block'] for row in rows}, {1, 2})
        for row in rows:
            self.assertEqual(row['status_predicted'], 'ok')
            self.assertTrue(np.isfinite(row['H_predicted']))
            self.assertAlmostEqual(row['variance_x_pred'],
                                   (5 / np.log(10))**2 * row['variance_kappa_pred'])
            self.assertEqual(row['status_endpoint'], 'ok')
            self.assertEqual(row['status_moments'], 'ok')
            if row['status_free'] == 'ok':
                self.assertTrue(np.isfinite(row['endpoint_free']))
                self.assertTrue(np.isfinite(row['endpoint_penalty']))
            else:
                self.assertIn('No Hellinger fit converged', row['status_free'])
                self.assertTrue(np.isnan(row['endpoint_free']))
                self.assertTrue(np.isnan(row['endpoint_penalty']))
        self.assertNotEqual(rows[0]['variance_x_pred'], rows[1]['variance_x_pred'])
        self.assertEqual(len(make_figures(rows)), 3)

        notebook = json.loads(Path('tempered_levy_resolution-COSMO_SLICS.ipynb').read_text(encoding='utf-8'))
        context = {}
        with patch('tempered_resolution_cosmo_slics.SETTINGS', self.settings), \
                patch('builtins.display', create=True) as display, redirect_stdout(StringIO()) as text:
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code' and cell['id'] != 'predicted-m':
                    source = ''.join(cell['source']).replace('selected_cosmologies = None',
                                                              "selected_cosmologies = ['00']")
                    exec(source, context)
        self.assertEqual(display.call_count, 3)
        self.assertIn('2 matched draws', text.getvalue())

        m_settings = dict(self.settings, output_dir=self.root / 'm_only')
        with patch.dict('os.environ', {'SLURM_ARRAY_TASK_ID': '0'}), \
                patch('tempered_resolution_m_cosmo_slics.load_convergence_map', return_value=self.kappa), \
                redirect_stdout(StringIO()):
            run_m_only(m_settings)
        m_rows = read_rows(m_settings['output_dir'] / '00' / 'm_only_summary.csv')
        self.assertEqual([row['block'] for row in m_rows], [1, 2])
        law = load_calibration(self.native, self.names)['full']
        for row, sweep in zip(m_rows, rows):
            self.assertEqual(row['status'], 'ok')
            self.assertEqual(row['pixel_arcsec'], sweep['pixel_arcsec'])
            self.assertTrue(np.isfinite(row['fitted_m']))
        self.assertNotEqual(m_rows[0]['predicted_m'], m_rows[1]['predicted_m'])

        def external_planes(series, directory, redshifts, nside_at_z, bins):
            x = np.sort(np.random.default_rng(1).normal(0., .03, 500))
            edges, counts = quantile_histogram(x, bins)
            theory = dict(redshift=.8, OM=.3, S8=.8, h=.7, w0=-1., K=.06, variance_eta=.16)
            E = 5 * np.log1p(.06) / np.log(10)
            # The planes outside the window would fail to fit if they were kept.
            return [dict(series=series, z=z, E=E, s=.052, theory=theory, edges=edges, counts=counts,
                         pixel_arcsec=12.) for z in (.2, .8, 3.)]

        with patch('tempered_resolution_cosmo_slics.SETTINGS', self.settings), \
                patch('tempered_resolution_m_cosmo_slics.SETTINGS', m_settings), \
                patch('tempered_levy_simulation_comparison.load_external_planes', external_planes), \
                patch('tempered_levy_simulation_comparison.takahashi_redshifts', return_value={}), \
                patch.object(plt, 'show'), redirect_stdout(StringIO()) as text:
            cells = {cell['id']: ''.join(cell['source']) for cell in notebook['cells']}
            exec(cells['predicted-m'], context)
        np.testing.assert_array_equal(law['coefficients'], context['calibration']['full']['coefficients'])
        np.testing.assert_allclose(context['median'], [row['fitted_m'] / row['predicted_m'] for row in m_rows])
        self.assertEqual(set(context['external_ratios']), {'Euclid Flagship', 'Takahashi all-sky'})
        self.assertIn('Euclid Flagship: 1/1 usable fits', text.getvalue())

        with (self.native / 'scores.csv').open('a') as file:
            file.write('\n')
        with patch.dict('os.environ', {'SLURM_ARRAY_TASK_ID': '0'}), \
                self.assertRaisesRegex(ValueError, 'inputs or settings changed'):
            run(self.settings)

    def test_changed_map_fails_reference_verification(self):
        with patch.dict('os.environ', {'SLURM_ARRAY_TASK_ID': '0'}), \
                patch('tempered_resolution_cosmo_slics.load_convergence_map', return_value=self.kappa * 2), \
                self.assertRaisesRegex(ValueError, 'map does not reproduce'):
            run(self.settings)


if __name__ == '__main__':
    unittest.main()
