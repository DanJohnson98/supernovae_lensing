import csv
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from convert_cosmo_slics_to_csv import convert_realisation, load_all_redshifts, load_source_redshifts
from fit_cosmo_slics import load_distributions


class ConvertCosmoSlicsTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.data_dir = Path(self.temporary_directory.name)

    def write_results(self, distributions):
        with open(self.data_dir / '00_results', 'wb') as file:
            pickle.dump(distributions, file)

    def test_converts_samples_in_redshift_order_without_overwriting(self):
        redshift_path = self.data_dir / 'COSMO-SLICS_redshifts.csv'
        redshift_path.write_text('0.2; 0.1;\n', encoding='utf-8')
        distributions = [
            {'sampled_kappas': np.array([0.01, -0.02]), 'delta_mus': np.array([0.03, -0.04])},
            {'sampled_kappas': np.array([0.05]), 'delta_mus': np.array([0.06])},
        ]
        self.write_results(distributions)
        redshifts = load_all_redshifts(redshift_path)[0]

        sources = [0.25, 0.15]
        convert_realisation(self.data_dir, '00', redshifts, sources)
        output_path = self.data_dir / '00_results.csv'
        with open(output_path, newline='') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row['redshift_index'] for row in rows], ['0', '0', '1'])
        self.assertEqual([row['lens_redshift'] for row in rows], ['0.2', '0.2', '0.1'])
        self.assertEqual([row['redshift'] for row in rows], ['0.25', '0.25', '0.15'])
        np.testing.assert_array_equal(
            [float(row['sampled_kappas']) for row in rows], [0.01, -0.02, 0.05]
        )
        np.testing.assert_array_equal(
            [float(row['delta_mus']) for row in rows], [0.03, -0.04, 0.06]
        )
        with self.assertRaises(FileExistsError):
            convert_realisation(self.data_dir, '00', redshifts, sources)
        values = list(load_distributions(self.data_dir, '00', [0.2, 0.1], 'csv', sources))
        np.testing.assert_array_equal(values[0], distributions[0]['delta_mus'])
        with self.assertRaisesRegex(ValueError, 'wrong source redshift'):
            list(load_distributions(self.data_dir, '00', [0.2, 0.1], 'csv', [0.26, 0.15]))

    def test_rejects_mismatched_results_and_sample_arrays(self):
        self.write_results([{'sampled_kappas': [1, 2], 'delta_mus': [3]}])
        for redshifts in (['0.1', '0.2'], ['0.1']):
            with self.subTest(redshifts=redshifts):
                with self.assertRaises(ValueError):
                    convert_realisation(self.data_dir, '00', redshifts, [0.3]*len(redshifts))
                self.assertFalse((self.data_dir / '00_results.csv').exists())

    def test_checkpoints_match_order_and_fid_filename(self):
        (self.data_dir / 'checkpoints_fid').write_text('0.131\n0.043\n')
        (self.data_dir / 'checkpoints_fid_zs').write_text('0.177741238651\n0.0864253332536\n')
        sources = load_source_redshifts(self.data_dir, 'FID', [0.131, 0.043])
        np.testing.assert_array_equal(sources, [0.177741238651, 0.0864253332536])
        for labels in ([0.043, 0.131], [0.130, 0.043], [0.131]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                load_source_redshifts(self.data_dir, 'FID', labels)
        (self.data_dir / 'checkpoints_fid_zs').write_text('0.0864253332536\n0.177741238651\n')
        with self.assertRaisesRegex(ValueError, 'unordered'):
            load_source_redshifts(self.data_dir, 'FID', [0.131, 0.043])

    def test_legacy_csv_and_pickle_use_lens_labels_and_preserve_sources(self):
        path = self.data_dir / '00_results.csv'
        path.write_text('redshift_index,redshift,sampled_kappas,delta_mus\n'
                        '0,0.131,0.1,0.2\n1,0.043,0.3,0.4\n')
        before = path.read_bytes()
        lens, sources = [0.131, 0.043], [0.177741238651, 0.0864253332536]
        values = list(load_distributions(self.data_dir, '00', lens, 'csv', sources))
        np.testing.assert_array_equal([x[0] for x in values], [0.2, 0.4])
        self.assertEqual(path.read_bytes(), before)
        data = [dict(delta_mus=[0.2], lens_redshift=lens[0], source_redshift=sources[0]),
                dict(delta_mus=[0.4], lens_redshift=lens[1], source_redshift=sources[1])]
        self.write_results(data)
        self.assertEqual(len(list(load_distributions(self.data_dir, '00', lens, 'pickle', sources))), 2)
        with self.assertRaisesRegex(ValueError, 'source_redshift'):
            list(load_distributions(self.data_dir, '00', lens, 'pickle', [0.18, sources[1]]))


if __name__ == '__main__':
    unittest.main()
