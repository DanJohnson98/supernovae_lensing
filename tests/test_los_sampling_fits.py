import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from LOS_sampling_euclid import source_planes


ROOT = Path(__file__).resolve().parents[1]


class FitsSamplingTests(unittest.TestCase):
    def run_sampler(self, script, plane_index, map_name, result_name, redshift, column, extra_columns=()):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'results'
            kappa = fits.Column(name=column, format='E',
                                array=[-0.1, 0.2, -1.6375e30, np.nan, np.inf, 1.0])
            fits.BinTableHDU.from_columns([*extra_columns, kappa]).writeto(root / map_name)
            subprocess.run([sys.executable, str(ROOT / script), str(plane_index),
                            '--maps-dir', str(root), '--output-dir', str(output),
                            '--num-samples', '40'], cwd=ROOT, capture_output=True, check=True)
            with (output / result_name).open('rb') as file:
                result = pickle.load(file)

        self.assertEqual(set(result), {'sampled_kappas', 'delta_mus', 'source_redshift'})
        self.assertAlmostEqual(result['source_redshift'], redshift)
        sampled = result['sampled_kappas']
        self.assertEqual(sampled.shape, (40,))
        np.testing.assert_array_equal(np.unique(sampled), np.array([-0.1, 0.2], dtype=np.float32))
        np.testing.assert_allclose(result['delta_mus'], 5 * np.log10(1 - sampled), atol=1e-7)

    def test_euclid_uses_shell_selection_and_named_kappa_column(self):
        shear = fits.Column(name='she1', format='E', array=np.zeros(6))
        self.run_sampler('LOS_sampling_euclid.py', 1, 'wl199.nest.fits', 'z199_results',
                         0.009881770979, 'kappa', (shear,))

    def test_euclid_slurm_array_covers_every_eligible_shell(self):
        redshift_file = ROOT / 'redshifts.txt'
        rows = np.loadtxt(redshift_file, skiprows=1)
        expected = sorted(((int(row[0]), row[4]) for row in rows
                           if 1 <= row[0] <= 200 and 0 < row[4] <= 8), reverse=True)
        self.assertEqual(source_planes(redshift_file), expected)
        launcher = (ROOT / 'LOS_sampling_euclid.sh').read_text(encoding='utf-8')
        self.assertIn(f'#SBATCH --array=0-{len(expected) - 1}%', launcher)

    def test_raygalgroup_uses_first_column_and_resolution_boundary(self):
        self.run_sampler('LOS_sampling_RayGalGroup.py', 5,
                         'catalog_boxlen2625_n4096_lcdmw7v2_00000_nside4096_0_lambda_normal_'
                         '0.000100_z_0.700000_homogeneous.fits',
                         'z0.700000_results', 0.7, 'CONVERGENCE')
