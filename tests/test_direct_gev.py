import unittest

import numpy as np
from scipy.stats import genextreme

from fit_cosmo_slics import fit_histogram, fit_names


class NegatedGevTests(unittest.TestCase):
    def test_recovers_free_location_and_both_shape_signs(self):
        nu, sigma = 0.05, 0.012
        endpoint = -0.04
        probabilities = (np.arange(20_000) + 0.5) / 20_000
        for xi in (-0.3, 0, 0.2):
            with self.subTest(xi=xi):
                x = genextreme.ppf(probabilities, -xi, loc=nu, scale=sigma)
                samples = -x
                fit, edges, counts = fit_histogram(samples, endpoint, 60)
                np.testing.assert_allclose([fit[key] for key in fit_names], [nu, sigma, xi],
                                           rtol=0.01, atol=1e-3)
                np.testing.assert_allclose(edges[1:-1], np.quantile(x, np.arange(1, 60) / 60))
                self.assertEqual(fit['n_at_or_above_endpoint'], np.count_nonzero(samples >= endpoint))
                self.assertEqual(counts.sum(), samples.size)

    def test_empty_beam_changes_only_diagnostics(self):
        samples = np.array([-0.1, -0.05, 0, 0.02, 0.03, 0.04, 0.08])
        fit, edges, counts = fit_histogram(samples, 0.02, 6)
        other, other_edges, other_counts = fit_histogram(samples, samples.min() - 1, 6)
        for key in (*fit_names, 'gev_hellinger'):
            self.assertEqual(fit[key], other[key])
        np.testing.assert_array_equal(edges, other_edges)
        np.testing.assert_array_equal(counts, other_counts)
        self.assertEqual(fit['n_at_or_above_endpoint'], 4)
        self.assertEqual(other['n_at_or_above_endpoint'], samples.size)
