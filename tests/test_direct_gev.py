import unittest

import numpy as np
from scipy.stats import genextreme

from fit_cosmo_slics import fit_histogram, fit_names, gev_cdf


class DirectGevTests(unittest.TestCase):
    def test_recovers_free_location_and_both_shape_signs(self):
        nu, sigma = 0.05, 0.012
        endpoint = 0.04
        probabilities = (np.arange(20_000) + 0.5) / 20_000
        for xi in (-0.3, 0, 0.2):
            with self.subTest(xi=xi):
                samples = genextreme.ppf(probabilities, -xi, loc=nu, scale=sigma)
                fit, edges, counts = fit_histogram(samples, endpoint, 60)
                np.testing.assert_allclose([fit[key] for key in fit_names], [nu, sigma, xi],
                                           rtol=0.01, atol=1e-3)
                self.assertEqual(fit['n_at_or_above_endpoint'], np.count_nonzero(samples >= endpoint))
                self.assertEqual(counts.sum(), samples.size)
                self.assertLess(gev_cdf(endpoint, *[fit[key] for key in fit_names]), 1)
                other, other_edges, _ = fit_histogram(samples, samples.min() - 1, 60)
                np.testing.assert_array_equal([other[key] for key in fit_names],
                                              [fit[key] for key in fit_names])
                np.testing.assert_array_equal(other_edges, edges)
