import csv
import importlib.util
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fit_cosmo_slics
import transfer_cosmo_slics
from convert_cosmo_slics_to_csv import realisations


class SourceRedshiftPipelineTests(unittest.TestCase):
    def test_sampler_uses_lens_filename_and_records_source_without_skipping_missing_map(self):
        script = Path(__file__).resolve().parents[1] / 'LOS_sampling_cosmo-slics.py'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'Data' / 'COSMO-SLICS'
            data.mkdir(parents=True)
            (data / 'COSMO-SLICS_redshifts.csv').write_text('0.043\n')
            map_dir = root / 'maps' / '00'
            map_dir.mkdir(parents=True)
            np.array([0, 0.001, -0.001, 0.002], dtype=np.float32).tofile(
                map_dir / '0.043kappa_weight.dat_LOS_cone1')
            original_cwd = Path.cwd()
            try:
                os.chdir(root)
                spec = importlib.util.spec_from_file_location('sampler_for_test', script)
                sampler = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(sampler)
                sampler.path_data = str(root / 'maps')
                sampler.npix = 2
                kappa = sampler.process_redshift(0, ['0.043'], 0)
                np.testing.assert_allclose(kappa, [0, 0.064, -0.064, 0.128], atol=1e-8)
                result = sampler.process_delta_mu(0, [kappa], ['0.043'], [0.0864253332536], 10, 0)
                self.assertEqual(result['lens_redshift'], 0.043)
                self.assertEqual(result['source_redshift'], 0.0864253332536)
                with self.assertRaisesRegex(RuntimeError, 'Failed to load'):
                    sampler.process_redshift(0, ['0.044'], 0)
            finally:
                os.chdir(original_cwd)

    def test_fit_and_transfer_train_on_checkpoint_source_not_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            planes = root / 'planes'
            planes.mkdir()
            lens = [0.131, 0.043]
            source = [0.177741238651, 0.0864253332536]
            with open(root / 'COSMO-SLICS_parameters.csv', 'w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=['ID', 'OM', 'S8', 'h', 'w0'], delimiter=';')
                writer.writeheader()
                for name in realisations:
                    writer.writerow(dict(ID=name, OM=0.3, S8=0.8, h=0.7, w0=-1))
            (root / 'COSMO-SLICS_redshifts.csv').write_text('0.131;0.043\n'*26)
            for name in realisations:
                (planes / f'checkpoints_{name.lower()}').write_text('0.131\n0.043\n')
                (planes / f'checkpoints_{name.lower()}_zs').write_text('\n'.join(map(str, source)))
                with open(root / f'{name}_results.csv', 'w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(['redshift_index', 'redshift', 'sampled_kappas', 'delta_mus'])
                    for i, z in enumerate(lens):
                        writer.writerows((i, z, k, k) for k in np.linspace(-0.02, 0.02, 30))

            endpoints = []
            def fit(values, endpoint, bins, *, constrained=False):
                endpoints.append((endpoint, constrained))
                return (dict(n_at_or_above_endpoint=0, gev_at_bound=False,
                             gev_nu=1 - endpoint if constrained else 1, gev_sigma=1, gev_xi=1),
                        np.array([-np.inf, np.inf]), np.array([len(values)]))

            fits = root / 'fits'
            with patch.object(fit_cosmo_slics, 'fit_histogram', side_effect=fit), \
                 patch.object(fit_cosmo_slics, 'make_interpolator', return_value={}):
                fit_cosmo_slics.run(root, fits, 'csv', 10, planes)
            with open(fits / 'fit_parameters.csv', newline='') as file:
                fit_rows = list(csv.DictReader(file))
            self.assertEqual(float(fit_rows[0]['redshift']), source[0])
            self.assertEqual(float(fit_rows[0]['lens_redshift']), lens[0])
            self.assertAlmostEqual(endpoints[0][0], fit_cosmo_slics.empty_beam_delta_mu(source[0], 0.3, -1))
            self.assertNotEqual(endpoints[0][0], fit_cosmo_slics.empty_beam_delta_mu(lens[0], 0.3, -1))
            self.assertEqual(endpoints[:2], [(endpoints[0][0], False), (endpoints[0][0], True)])
            bounded_fits = root / fit_cosmo_slics.constrained_output_name
            with (bounded_fits / 'fit_parameters.csv').open(newline='') as file:
                bounded_rows = list(csv.DictReader(file))
            self.assertAlmostEqual(float(bounded_rows[0]['gev_nu']), 1 - endpoints[0][0])
            self.assertEqual((bounded_fits / 'histograms.csv').read_bytes(), (fits / 'histograms.csv').read_bytes())

            descriptor_z = []
            def descriptor(z, cosmo, power, settings):
                descriptor_z.append(z)
                return dict(DA_Mpc=1000*z, K=z, variance_eta=1, endpoint=z)

            out = root / 'transfer'
            with patch.object(transfer_cosmo_slics, 'matter_power'), \
                 patch.object(transfer_cosmo_slics, 'descriptors', side_effect=descriptor), \
                 patch.object(transfer_cosmo_slics, 'validate', return_value=(np.zeros((1, 52, 21)), [
                     dict(realisation='00', redshift=source[0], model='distance')])):
                transfer_cosmo_slics.train(root, out, 'csv',
                                           dict(transfer_cosmo_slics.default_settings, n_quantiles=21),
                                           planes)
            self.assertEqual(descriptor_z[:2], source)
            with np.load(out / 'transfer_model.npz') as data:
                np.testing.assert_array_equal(data['redshift'][:2], source)
                np.testing.assert_array_equal(data['lens_redshift'][:2], lens)


if __name__ == '__main__':
    unittest.main()
