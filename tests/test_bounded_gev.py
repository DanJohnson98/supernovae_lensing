import unittest

import numpy as np
from scipy.stats import genextreme

from fit_cosmo_slics import fit_histogram, fit_names, gev_cdf


class BoundedGevTests(unittest.TestCase):
    def test_direct_cdf_matches_scipy_and_has_fixed_upper_endpoint(self):
        endpoint, sigma, xi = 0.09, 0.012, -0.3
        x = np.array([-np.inf, 0.02, 0.08, endpoint, 0.11, np.inf])
        expected = genextreme.cdf(x, -xi, loc=endpoint + sigma / xi, scale=sigma)
        np.testing.assert_allclose(gev_cdf(x, endpoint, sigma, xi), expected)
        np.testing.assert_array_equal(gev_cdf(x[-3:], endpoint, sigma, xi), 1)
        with self.assertRaises(ValueError):
            gev_cdf(x, endpoint, sigma, 0)

    def test_recovers_two_parameters_and_retains_boundary_violations(self):
        endpoint, sigma, xi = 0.09, 0.012, -0.3
        probabilities = (np.arange(20_000) + 0.5) / 20_000
        samples = genextreme.ppf(probabilities, -xi, loc=endpoint + sigma / xi, scale=sigma)
        fit, edges, counts = fit_histogram(np.r_[samples, endpoint, endpoint + 0.01], endpoint, 60)
        np.testing.assert_allclose([fit[key] for key in fit_names], [sigma, xi], rtol=0.01)
        self.assertAlmostEqual(fit['gev_mu'], endpoint + fit['gev_sigma'] / fit['gev_xi'])
        self.assertEqual(fit['n_at_or_above_endpoint'], 2)
        self.assertEqual(counts[edges[:-1] >= endpoint].sum(), 2)
        self.assertEqual(counts.sum(), samples.size + 2)
