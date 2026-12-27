import csv
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import genextreme

from convert_cosmo_slics_to_csv import realisations
from cosmo_slics_maps import delta_mu, load_convergence_map
from fit_cosmo_slics import fit_free_lower_endpoint, fit_histogram
from resolution_cosmo_slics import matched_maps, run


class ResolutionSweepTests(unittest.TestCase):
    def test_common_footprint_and_matched_draws(self):
        kappa = np.arange(81, dtype=float).reshape(9, 9)
        kappa[0, 0] = -1e30
        kappa[8, :] = 1e6
        results = list(matched_maps(kappa, (1, 2, 4), 100, 2, 17))
        self.assertEqual([len(row[1]) for row in results], [48, 12, 3])
        self.assertEqual([row[3:] for row in results], [(48, 64)] * 3)
        native_draws = results[0][2].astype(int)
        y, x = native_draws // 9, native_draws % 9
        self.assertFalse(np.any((y < 4) & (x < 4)))
        for block, population, draws, _, _ in results:
            self.assertAlmostEqual(population.mean(), results[0][1].mean())
            expected = (y // block * block + (block-1)/2)*9 + x // block * block + (block-1)/2
            np.testing.assert_allclose(draws, expected)

    def test_free_positive_shape_endpoint_recovers_known_cutoff(self):
        shape, loc, scale = 0.24, -0.02, 0.04
        x = genextreme.ppf((np.arange(20000)+0.5)/20000, -shape, loc=loc, scale=scale)
        fixed, edges, counts = fit_histogram(-x, 0.4, 100, constrained=True)
        fit, score, at_bound = fit_free_lower_endpoint(edges, counts, fixed)
        self.assertAlmostEqual(fit[0]-fit[1]/fit[2], loc-scale/shape, delta=0.003)
        self.assertLess(score, 0.1*fixed['gev_hellinger'])
        self.assertFalse(at_bound)

    def test_sweep_reads_map_and_writes_paired_fits_and_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'COSMO-SLICS_parameters.csv').write_text(
                'ID;OM;S8;h;w0\n00;0.3;0.8;0.7;-1\nFID;0.3;0.8;0.7;-1\n')
            (root / 'COSMO-SLICS_redshifts.csv').write_text('0.4\n'*len(realisations))
            raw = np.random.default_rng(9).normal(0, 0.03/64, size=(33, 33)).astype(np.float32)
            for name in ('00', 'FID'):
                (root / name).mkdir()
                (root / f'checkpoints_{name.lower()}').write_text('0.4\n')
                (root / f'checkpoints_{name.lower()}_zs').write_text('0.6\n')
                raw.tofile(root / name / '0.4kappa_weight.dat_LOS_cone1')

            def load_small(*args):
                return load_convergence_map(*args, pixels=33)

            def theory(z, cosmo, power, settings):
                self.assertEqual(z, 0.6)
                width = settings['pixel_arcsec']
                return dict(endpoint=0.2, K=0.1, variance_eta=0.1/width, variance_eta_khalf=0.08/width)

            output = root / 'out'
            args = Namespace(factors=[1, 2, 4], realisations=['00', 'FID'], data_dir=root, maps_dir=root,
                             z_planes_dir=root, output_dir=output, samples=1500, repeats=2,
                             seed=2, min_z=0.3, min_xi=0.001, bins=25, kmax=20., pixel_arcsec=4.)
            with patch('resolution_cosmo_slics.load_convergence_map', side_effect=load_small) as loader, \
                 patch('resolution_cosmo_slics.matter_power'), \
                 patch('resolution_cosmo_slics.descriptors', side_effect=theory):
                for task in ('1', '0', '1'):
                    with patch.dict('os.environ', {'SLURM_ARRAY_TASK_ID': task}):
                        run(Namespace(**vars(args)))
                self.assertEqual([call.args[1] for call in loader.call_args_list], ['FID', '00'])
                with self.assertRaises(ValueError):
                    run(Namespace(**{**vars(args), 'samples': 1000}))
            with (output / 'resolution_summary.csv').open(newline='') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(sorted({row['realisation'] for row in rows}), ['00', 'FID'])
            self.assertEqual(len(rows), 12)
            for row in rows:
                block = int(row['block'])
                coarse = (raw[:32, :32]*64).reshape(32//block, block, 32//block, block).mean(
                    axis=(1, 3), dtype=float)
                self.assertEqual(float(row['pixel_arcsec']), 4*block)
                self.assertEqual(float(row['endpoint_pred']), -0.2)
                self.assertAlmostEqual(float(row['q01_x']), np.quantile(-delta_mu(coarse), 0.01))
                self.assertAlmostEqual(float(row['variance_x_map']), np.var(delta_mu(coarse)))
                self.assertAlmostEqual(float(row['variance_kappa_map']), np.var(coarse))
                self.assertAlmostEqual(float(row['variance_kappa_pred']), 0.1**3/(4*block))
                self.assertGreaterEqual(float(row['endpoint_penalty']), 0)
            for folder in (output, output / '00', output / 'FID'):
                for filename in ('variance_comparison.png', 'endpoint_comparison.png', 'resolution_trends.png'):
                    self.assertGreater((folder / filename).stat().st_size, 1000)

            notebook_path = Path(__file__).resolve().parent.parent / 'gev_cosmology_dependence-COSMO_SLICS.ipynb'
            notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
            cell = next(cell for cell in notebook['cells'] if cell.get('id') == 'resolution-sweep-plots')
            code = ''.join(cell['source']).replace(
                "Path('Data', 'COSMO-SLICS', 'resolution_study')", f"Path({str(output)!r})")
            for selection, expected in [('None', {'00', 'FID'}), ("['FID']", {'FID'})]:
                namespace = {}
                selected_code = code.replace('resolution_cosmologies = None', f'resolution_cosmologies = {selection}')
                with patch('IPython.display.display') as display:
                    exec(compile(selected_code, str(notebook_path), 'exec'), namespace)
                self.assertEqual({row['realisation'] for row in namespace['resolution_rows']}, expected)
                self.assertEqual(display.call_count, 3)

            with patch('pathlib.Path.is_file', autospec=True) as is_file:
                is_file.side_effect = lambda path: path.name == 'settings.json'
                with self.assertRaisesRegex(FileNotFoundError, 'Missing completed per-cosmology CSVs'):
                    exec(compile(code, str(notebook_path), 'exec'), {})
