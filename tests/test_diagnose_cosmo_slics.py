import csv
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.cosmology import FlatwCDM
from scipy.optimize import brentq

from diagnose_cosmo_slics import plane_geometry, run, sample_diagnostics


class EmptyBeamDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.cosmo = dict(OM=0.3282, S8=0.8, h=0.74, w0=-1.2376)

    def test_source_redshift_sets_continuous_bound(self):
        from fit_cosmo_slics import empty_beam_delta_mu
        g = plane_geometry(0.042, self.cosmo, 0.085261775149)
        self.assertAlmostEqual(g['endpoint_source'],
                               empty_beam_delta_mu(0.085261775149, self.cosmo['OM'], self.cosmo['w0']))
        with self.assertRaises(ValueError):
            plane_geometry(0.042, self.cosmo, 0.04)

    def test_thin_low_redshift_slabs_recover_analytic_quadrature_bias(self):
        model = FlatwCDM(H0=100*self.cosmo['h'], Om0=self.cosmo['OM'], w0=self.cosmo['w0'])
        for n in (1, 2, 4):
            z = brentq(lambda z: model.comoving_distance(z).value*self.cosmo['h']-(n-0.5), 0, 0.01)
            source = brentq(lambda z: model.comoving_distance(z).value*self.cosmo['h']-n, 0, 0.01)
            g = plane_geometry(z, self.cosmo, source, slab_width=1)
            self.assertAlmostEqual(g['midpoint_over_source'], 1+1/(2*n*n), delta=1e-6)
            self.assertAlmostEqual(g['K_simpson']/g['K_source'], 1, delta=1e-6)

    def test_nonnegative_density_can_fail_continuous_but_obey_midpoint_bound(self):
        g = plane_geometry(0.042, self.cosmo, 0.085261775149)
        kappas = g['K_midpoint']*np.array([-0.9, -0.7, -0.3, 0, 0.5])
        # Include the non-injective magnitude branch as a separate sample.
        kappas = np.append(kappas, 2.1)
        original = kappas.copy()
        delta_mus = 5*np.log10(np.abs(1-kappas))
        d = sample_diagnostics(kappas, delta_mus, g)
        self.assertEqual(d['n_kappa_below_source'], 2)
        self.assertEqual(d['n_kappa_below_midpoint'], 0)
        self.assertEqual(d['n_kappa_below_simpson'], 2)
        self.assertEqual(d['n_kappa_ge_one'], 1)
        self.assertEqual(d['max_abs_dmu_residual'], 0)
        np.testing.assert_array_equal(kappas, original)
        with self.assertRaisesRegex(ValueError, 'matching finite'):
            sample_diagnostics(kappas, delta_mus[:-1], g)

    def test_csv_and_pickle_audits_preserve_samples_and_metadata(self):
        redshifts = [0.218, 0.129, 0.042]
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            with open(data_dir / 'COSMO-SLICS_parameters.csv', 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=['ID', 'OM', 'S8', 'h', 'w0'], delimiter=';')
                writer.writeheader()
                writer.writerow(dict(ID='00', **self.cosmo))
            (data_dir / 'COSMO-SLICS_redshifts.csv').write_text('0.218;0.129;0.042\n'*26)
            (data_dir / 'checkpoints_00').write_text('0.218\n0.129\n0.042\n')
            sources = [0.264587254027, 0.173164242733, 0.085261775149]
            (data_dir / 'checkpoints_00_zs').write_text('\n'.join(map(str, sources)))
            distributions = []
            for z, source in zip(redshifts, sources):
                g = plane_geometry(z, self.cosmo, source)
                kappa = g['K_midpoint']*np.linspace(-0.9, 0.5, 50)
                distributions.append(dict(sampled_kappas=kappa, delta_mus=5*np.log10(1-kappa)))
            with open(data_dir / '00_results', 'wb') as file:
                pickle.dump(distributions, file)
            pickle_results = run(data_dir, data_dir / 'pickle', selected=['00'], z_planes_dir=data_dir)
            with open(data_dir / '00_results.csv', 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['redshift_index', 'redshift', 'sampled_kappas', 'delta_mus'])
                for i, (z, d) in enumerate(zip(redshifts, distributions)):
                    writer.writerows((i, z, k, mu) for k, mu in zip(d['sampled_kappas'], d['delta_mus']))
            original = (data_dir / '00_results.csv').read_bytes()
            csv_results = run(data_dir, data_dir / 'csv', 'csv', ['00'], z_planes_dir=data_dir)
            self.assertEqual(csv_results, pickle_results)
            self.assertEqual([r['candidate_n_slabs'] for r in pickle_results], [3, 2, 1])
            self.assertEqual([r['source_redshift'] for r in pickle_results], sources)
            self.assertEqual((data_dir / '00_results.csv').read_bytes(), original)
            with open(data_dir / 'csv' / 'empty_beam_audit.csv', newline='') as file:
                self.assertEqual(len(list(csv.DictReader(file))), 3)
            rows = original.decode().splitlines()
            rows[1] = rows[1].replace('0,0.218,', '0,0.219,')
            (data_dir / '00_results.csv').write_text('\n'.join(rows))
            with self.assertRaisesRegex(ValueError, 'filename redshift mismatch'):
                run(data_dir, data_dir / 'bad', 'csv', ['00'], z_planes_dir=data_dir)


if __name__ == '__main__':
    unittest.main()
