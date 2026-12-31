import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
from astropy.io import fits as astrofits

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from fit_cosmo_slics import binned_scores, first_order_std, output_name
from LOS_sampling_RayGalGroup import map_name
from scipy.optimize import least_squares
from scipy.stats import norm
from tempered_levy_cosmo_slics import MEAN_MODEL, SETTINGS, TemperedLevy, second_order_mean
from tempered_levy_simulation_comparison import (
    EXTERNAL_COSMOLOGIES, external_plane_theory, fit_individual_parameters, fit_parameter_pairs,
)


ROOT = Path(__file__).resolve().parents[1]


class ConstantPower:
    def P(self, z, k, grid=True):
        return np.ones((len(z), len(k))) * 3


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class SimulationComparisonTests(unittest.TestCase):
    def test_external_resolution_changes_theory_width_not_endpoint(self):
        cosmo = EXTERNAL_COSMOLOGIES['RayGalGroup']
        coarse = external_plane_theory(5., 2048, cosmo, ConstantPower(), 9.5)
        fine = external_plane_theory(5., 8192, cosmo, ConstantPower(), 9.5)
        self.assertEqual(coarse['E'], fine['E'])
        self.assertLess(coarse['s'], fine['s'])

    def test_individual_fits_recover_one_changed_parameter(self):
        rate = SETTINGS['tail_rate']
        model = TemperedLevy(rate)
        predicted = np.array([.1, .08, 3., 1.4])
        score = dict(zip(('E', 'a', 'n', 'm'), predicted))
        edges = np.r_[-np.inf, np.linspace(-.11, .45, 80), np.inf]
        for index, changed in enumerate((.11, .09, 3.3, 1.5)):
            with self.subTest(parameter=index):
                actual = predicted.copy()
                actual[index] = changed
                plane = dict(edges=edges, counts=1e5 * np.diff(model.cdf(edges, actual)))
                result = fit_individual_parameters(plane, score, rate)[index]
                self.assertEqual(result['status'], 'ok')
                self.assertAlmostEqual(result['value'], changed, delta=1e-4)
                self.assertAlmostEqual(result['difference'], changed - predicted[index], delta=1e-4)
                np.testing.assert_array_equal(np.delete(result['params'], index),
                                              np.delete(predicted, index))
                self.assertLess(result['H'], 1e-5)

    def test_pair_fits_hold_other_parameters_and_recover_joint_change(self):
        rate = SETTINGS['tail_rate']
        model = TemperedLevy(rate)
        predicted = np.array([.1, .08, 3., 1.4])
        actual = np.array([.11, .08, 3., 1.5])
        score = dict(zip(('E', 'a', 'n', 'm'), predicted))
        edges = np.r_[-np.inf, np.linspace(-.11, .45, 80), np.inf]
        plane = dict(edges=edges, counts=1e5 * np.diff(model.cdf(edges, actual)))
        individual = fit_individual_parameters(plane, score, rate)
        results = fit_parameter_pairs(plane, score, rate, individual)
        names = ('D', 'a', 'n', 'm')
        self.assertEqual([row['pair'] for row in results],
                         [('D', 'a'), ('D', 'n'), ('D', 'm'),
                          ('a', 'n'), ('a', 'm'), ('n', 'm')])
        for row in results:
            with self.subTest(pair=row['pair']):
                self.assertEqual(row['status'], 'ok')
                indices = [names.index(name) for name in row['pair']]
                fixed = [i for i in range(4) if i not in indices]
                np.testing.assert_array_equal(row['params'][fixed], predicted[fixed])
                np.testing.assert_allclose(row['differences'], row['params'][indices] - predicted[indices])
                self.assertLessEqual(row['H'], min(individual[i]['H'] for i in indices) + 1e-6)
        recovered = next(row for row in results if row['pair'] == ('D', 'm'))
        np.testing.assert_allclose(recovered['params'], actual, atol=1e-4)
        self.assertLess(recovered['H'], 1e-5)

    def test_pair_fits_report_a_failed_start_and_continue(self):
        rate = SETTINGS['tail_rate']
        predicted = np.array([.1, .08, 3., 1.4])
        score = dict(zip(('E', 'a', 'n', 'm'), predicted))
        edges = np.r_[-np.inf, np.linspace(-.11, .45, 80), np.inf]
        plane = dict(edges=edges, counts=1e5 * np.diff(TemperedLevy(rate).cdf(edges, predicted)))
        individual = fit_individual_parameters(plane, score, rate)
        calls = 0

        def sometimes_fails(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('synthetic start failure')
            return least_squares(*args, **kwargs)

        with patch('tempered_levy_simulation_comparison.least_squares', side_effect=sometimes_fails):
            results = fit_parameter_pairs(plane, score, rate, individual)
        self.assertEqual(results[0]['status'], 'ok')
        self.assertEqual(results[0]['failed_starts'], 1)
        self.assertIn('synthetic start failure', results[0]['fit_warning'])

    def test_notebook_uses_in_window_full_law_and_plots_out_of_window_scores(self):
        self.addCleanup(plt.close, 'all')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            native = root / 'native'
            native.mkdir()
            rate = SETTINGS['tail_rate']
            (native / 'settings.json').write_text(json.dumps(
                dict(data_dir=str(root), tail_rate=rate, mean_model=MEAN_MODEL)))
            model = TemperedLevy(rate)
            fits, hist, theory, scores = [], [], [], []
            redshifts = (0.2, 0.3, 1., 2.3, 3.)
            for group in range(3):
                for index, z in enumerate(redshifts):
                    key = dict(realisation=f'0{group}', redshift_index=index)
                    K, v = .04 + .01 * index, .04 + .01 * group
                    E = 5 * np.log1p(K) / np.log(10)
                    s = float(first_order_std(K**2 * v))
                    m = np.exp(.5) * (s / E)**.4 * z**.1
                    p = model.from_moments(E, second_order_mean(s), s, m)
                    edges = np.r_[-np.inf, np.linspace(-.9 * E, 3 * s, 9), np.inf]
                    counts = 1e5 * np.diff(model.cdf(edges, p))
                    fits.append(dict(key, redshift=z, delta_mu_empty=E, gev_nu=0., gev_sigma=.1,
                                     gev_xi=.2, gev_hellinger=.2))
                    theory.append(dict(key, redshift=z, K=K, variance_eta=v, OM=.28, S8=.8, h=.7, w0=-1.))
                    hist.extend(dict(key, x_left=l, x_right=r, count=c)
                                for l, r, c in zip(edges[:-1], edges[1:], counts))
                    if z >= .3:
                        if z > 2.3:
                            p[3] = 15.
                        scores.append(dict(key, z=z, E=E, s=s, K=K, v_eta=v, model='tempered_levy',
                                           form='moments', status='ok', at_bound=False, params=json.dumps(p.tolist())))
            write_rows(root / output_name / 'fit_parameters.csv', fits)
            write_rows(root / output_name / 'histograms.csv', hist)
            write_rows(root / 'transfer_study_source_z' / 'training_summary.csv', theory)
            write_rows(native / 'scores.csv', scores)

            external = {
                'raygal_dir': [('z0.200000', .2), ('z9.500000', 9.5)],
                'takahashi_dir': [('z1', None), ('z3', None), ('z38', None)],
                'euclid_dir': [('z200', .003281504775), ('z164', .29214552436), ('z63', 7.379750197998)],
            }
            redshift_csv = root / 'takahasi_redshifts.csv'
            write_rows(redshift_csv, [dict(ID='zs1', Redshift=.05), dict(ID='zs3', Redshift=.15),
                                      dict(ID='zs38', Redshift=5.3)])
            for folder, planes in external.items():
                directory = root / folder
                directory.mkdir()
                for label, z in planes:
                    result = dict(delta_mus=np.linspace(-.1, .1, 200),
                                  sampled_kappas=np.linspace(-.05, .05, 200))
                    if z is not None:
                        result['source_redshift'] = z
                    with (directory / f'{label}_results').open('wb') as file:
                        pickle.dump(result, file)

            for group in range(3):
                with (root / f'0{group}_results').open('wb') as file:
                    pickle.dump([dict(delta_mus=np.linspace(-.1, .1, 200) * (i + 1),
                                      sampled_kappas=np.linspace(-.05, .05, 200) * (i + 1))
                                 for i in range(len(redshifts))], file)

            maps = root / 'maps'
            maps.mkdir()
            for label, nside in (('0.200000', 4), ('0.250000', 2)):
                hdu = astrofits.BinTableHDU.from_columns(
                    [astrofits.Column(name='KAPPA', format='E', array=np.zeros(12 * nside**2))])
                hdu.header['NSIDE'] = nside
                hdu.writeto(maps / map_name(label))
            (maps / map_name('0.200000').replace('nside2048', 'nside4096')).touch()

            notebook = json.loads((ROOT / 'tempered_levy_cross_simulation.ipynb').read_text(encoding='utf-8'))
            cells = {c['id']: ''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'}
            context = {}
            exec(cells['settings'], context)
            context.update(native_fit_dir=native, takahashi_redshift_file=redshift_csv,
                           euclid_redshift_file=ROOT / 'redshifts.txt',
                           **{name: root / name for name in external})
            with patch('tempered_levy_simulation_comparison.matter_power', return_value=ConstantPower()), \
                    patch.object(plt, 'show'):
                exec(cells['score'], context)
                exec(cells['plot'], context)
                checks = dict(context, maps_dir=maps, map_nside=lambda z: 4)
                exec(cells['raygal-resolution-check'].replace("Path('..', 'weak_lensing_maps')", 'maps_dir'), checks)
                exec(cells['raygal-diagnostics'], context)
                exec(cells['parameter-comparison'], context)
                exec(cells['parameter-pairs'], context)
                exec(cells['low-z-histograms'], context)
                exec(cells['width-check'], context)
                exec(cells['mean-check'], context)

        self.assertEqual(len(context['mean_figure'].axes), 8)
        for line in context['mean_figure'].axes[1].lines[:1]:
            np.testing.assert_allclose(line.get_ydata(), 0, atol=1e-12)
        self.assertAlmostEqual(context['width_rows'][0]['dmu_mean'], 0)
        self.assertEqual(context['width_rows'][0]['n_samples'], 200)

        widths = context['width_rows']
        self.assertEqual(len(widths), 3 * len(redshifts) + 6)
        first = widths[0]
        self.assertAlmostEqual(first['kappa_meas'], np.linspace(-.05, .05, 200).std())
        self.assertAlmostEqual(first['dmu_meas'], np.linspace(-.1, .1, 200).std())
        self.assertAlmostEqual(first['dmu_pred'], context['native_planes'][0]['s'])
        self.assertAlmostEqual(first['kappa_pred'], first['dmu_pred'] * np.log(10) / 5)
        self.assertAlmostEqual(first['dmu_linear'], first['kappa_meas'] * 5 / np.log(10))

        panels = context['histogram_panels']
        self.assertEqual([p['series'] for p in panels],
                         ['COSMO-SLICS (00)'] * 5 + ['RayGalGroup'] * 2
                         + ['Takahashi all-sky'] * 2 + ['Euclid Flagship'] * 2)
        self.assertEqual([p['z'] for p in panels[:5]], list(redshifts))
        for index, p in enumerate(panels[:5]):
            self.assertAlmostEqual(p['sample_min'], -.1 * (index + 1))
        self.assertEqual(len(context['histogram_figure'].axes), 20)

        by_z = {row['z']: row for row in checks['resolution_checks']}
        self.assertEqual(by_z[.2]['problems'], [])
        self.assertEqual(by_z[.2]['others'], [map_name('0.200000').replace('nside2048', 'nside4096')])
        self.assertEqual(by_z[.25]['nside_pix'], 2)
        self.assertEqual(len(by_z[.25]['problems']), 2)
        self.assertTrue(by_z[.3]['problems'][0].startswith('missing'))
        native = [r for r in context['parameter_rows'] if r['series'] == 'COSMO-SLICS']
        self.assertTrue(native)
        self.assertTrue({r['z'] for r in native} <= {.2, .3})
        for r in native:
            for name in ('D', 'a', 'n', 'm'):
                self.assertLess(abs(r[f'd{name}']), 1e-2)
        self.assertTrue(all(r['z'] <= .5 for r in context['parameter_rows']))

        figures = context['parameter_figures']
        self.assertEqual(list(figures), ['D', 'a', 'n', 'm'])
        groups = [('COSMO-SLICS', group) for group in sorted({r['group'] for r in native})]
        groups += [('Takahashi all-sky', None), ('Euclid Flagship', None)]
        for parameter, figure in figures.items():
            left, right = figure.axes
            self.assertEqual(len(right.lines), len(groups))
            for index, (series, group) in enumerate(groups):
                rows = sorted((r for r in context['parameter_rows'] if r['series'] == series
                               and (group is None or r['group'] == group)), key=lambda r: r['z'])
                np.testing.assert_allclose(left.lines[index].get_ydata(), [r[f'd{parameter}'] for r in rows])
                fitted = right.lines[index]
                np.testing.assert_allclose(fitted.get_xdata(), [r['z'] for r in rows])
                np.testing.assert_allclose(fitted.get_ydata(), [r[f'H_{parameter}'] for r in rows])
                self.assertEqual(left.lines[index].get_color(), fitted.get_color())
                self.assertEqual(left.lines[index].get_linestyle(), fitted.get_linestyle())
            self.assertEqual(right.get_xlim(), (.1, .5))
            self.assertEqual(right.get_ylim(), figures['D'].axes[1].get_ylim())

        pair_figures = context['pair_figures']
        self.assertEqual(list(pair_figures), [('D', 'a'), ('D', 'n'), ('D', 'm'),
                                              ('a', 'n'), ('a', 'm'), ('n', 'm')])
        for pair, figure in pair_figures.items():
            left, middle, right = figure.axes
            self.assertEqual(len(right.lines), len(groups))
            for index, (series, group) in enumerate(groups):
                rows = sorted((r for r in context['pair_rows'] if r['series'] == series
                               and (group is None or r['group'] == group)), key=lambda r: r['z'])
                for position, panel in enumerate((left, middle)):
                    np.testing.assert_allclose(panel.lines[index].get_ydata(),
                                               [r['fits'][pair]['differences'][position] for r in rows])
                fitted = right.lines[index]
                np.testing.assert_allclose(fitted.get_xdata(), [r['z'] for r in rows])
                np.testing.assert_allclose(fitted.get_ydata(), [r['fits'][pair]['H'] for r in rows])
                self.assertEqual(left.lines[index].get_color(), fitted.get_color())
                self.assertEqual(left.lines[index].get_linestyle(), fitted.get_linestyle())
            self.assertEqual(right.get_xlim(), (.1, .5))
            self.assertEqual(right.get_ylim(), pair_figures[('D', 'a')].axes[2].get_ylim())

        self.assertEqual([row['series'] for row in context['diagnostics']],
                         ['RayGalGroup'] * 2 + ['Takahashi all-sky', 'Euclid Flagship'])
        np.testing.assert_allclose(context['law']['coefficients'], [.5, .4, .1], atol=5e-4)
        ax = context['ax']
        self.assertEqual(len(ax.lines), 12)
        for line in ax.lines[:6:2]:
            np.testing.assert_array_equal(line.get_xdata(), redshifts)
            self.assertLess(max(line.get_ydata()), 1e-3)
        for line, scores in zip(ax.lines[6::2], context['external_scores'].values()):
            np.testing.assert_array_equal(line.get_xdata(), [row['z'] for row in scores])
            self.assertEqual(len(scores), 2)
            self.assertTrue(all(np.isfinite(row['H']) for row in scores))
            self.assertGreater(line.get_linewidth(), ax.lines[0].get_linewidth())
        planes = context['external_planes']['RayGalGroup']
        expected = [binned_scores(p['counts'], norm.cdf(p['edges'], scale=.055 * p['z']))[0] for p in planes]
        np.testing.assert_allclose(ax.lines[7].get_ydata(), expected)
        with patch.object(plt, 'show'):
            exec(cells['plot'].replace('SHOW_RAYGAL = True', 'SHOW_RAYGAL = False'), context)
        self.assertEqual(len(context['ax'].lines), 10)
        self.assertFalse(any('RayGal' in line.get_label() for line in context['ax'].lines))
        plt.close(context['fig'])
