import csv
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from convert_cosmo_slics_to_csv import convert_realisation, load_all_redshifts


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

        convert_realisation(self.data_dir, '00', redshifts)
        output_path = self.data_dir / '00_results.csv'
        with open(output_path, newline='') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row['redshift_index'] for row in rows], ['0', '0', '1'])
        self.assertEqual([row['redshift'] for row in rows], ['0.2', '0.2', '0.1'])
        np.testing.assert_array_equal(
            [float(row['sampled_kappas']) for row in rows], [0.01, -0.02, 0.05]
        )
        np.testing.assert_array_equal(
            [float(row['delta_mus']) for row in rows], [0.03, -0.04, 0.06]
        )
        with self.assertRaises(FileExistsError):
            convert_realisation(self.data_dir, '00', redshifts)

    def test_rejects_mismatched_results_and_sample_arrays(self):
        self.write_results([{'sampled_kappas': [1, 2], 'delta_mus': [3]}])
        for redshifts in (['0.1', '0.2'], ['0.1']):
            with self.subTest(redshifts=redshifts):
                with self.assertRaises(ValueError):
                    convert_realisation(self.data_dir, '00', redshifts)
                self.assertFalse((self.data_dir / '00_results.csv').exists())


if __name__ == '__main__':
    unittest.main()
