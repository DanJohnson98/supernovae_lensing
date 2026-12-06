import csv
import tempfile
import unittest
from pathlib import Path

from explore_gev_cosmology import load_coefficients


class ExploreGEVCosmologyTests(unittest.TestCase):
    def test_loads_exported_cosmologies_and_coefficients_unchanged(self):
        ids = [f'{i:02d}' for i in range(25)] + ['FID']
        expected = [dict(realisation=group, OM=f'{0.2 + i * 0.01:.4f}', sigma_A=f'{0.1 + i * 0.001:.4f}')
                    for i, group in enumerate(ids)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'coefficients.csv'
            with path.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=expected[0])
                writer.writeheader()
                writer.writerows(expected)
            self.assertEqual(load_coefficients(path), expected)


if __name__ == '__main__':
    unittest.main()
