import unittest

import numpy as np
from scipy.stats import genextreme

from fit_cosmo_slics import coordinates, empty_beam_delta_mu, fit_histogram, fit_names, interpolate_parameters, make_interpolator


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

    def test_constrained_fit_has_empty_beam_as_lower_endpoint(self):
        endpoint, sigma, xi = 0.06, 0.013, 0.25
        nu = -endpoint + sigma / xi
        p = (np.arange(20_000) + 0.5) / 20_000
        samples = -genextreme.ppf(p, -xi, loc=nu, scale=sigma)
        samples = np.r_[samples, np.full(50, endpoint + 0.001)]
        fit, edges, counts = fit_histogram(samples, endpoint, 60, constrained=True)
        actual_nu, actual_sigma, actual_xi = (fit[key] for key in fit_names)
        self.assertGreater(actual_xi, 0)
        np.testing.assert_allclose([actual_nu, actual_sigma, actual_xi], [nu, sigma, xi],
                                   rtol=0.04, atol=1e-3)
        self.assertAlmostEqual(actual_nu - actual_sigma / actual_xi, -endpoint)
        q = [-endpoint - 0.001, -endpoint, nu]
        pdf = genextreme.pdf(q, -actual_xi, loc=actual_nu, scale=actual_sigma)
        np.testing.assert_allclose(pdf[:2], 0, atol=1e-12)
        self.assertGreater(pdf[2], 0)
        self.assertEqual(counts.sum(), samples.size)
        self.assertEqual(fit['n_at_or_above_endpoint'], 50)
        free, free_edges, free_counts = fit_histogram(samples, endpoint, 60)
        np.testing.assert_array_equal(edges, free_edges)
        np.testing.assert_array_equal(counts, free_counts)
        self.assertGreaterEqual(fit['gev_hellinger'] + 1e-8, free['gev_hellinger'])

    def test_constrained_interpolation_recomputes_query_endpoint(self):
        base = np.array([0.3, 0.8, 0.7, -1])
        rows = [dict(zip(coordinates, [z, *cosmo]), gev_sigma=sigma, gev_xi=xi)
                for cosmo in np.vstack([base, base + np.eye(4) * 0.05])
                for z, sigma, xi in [(0.5, 0.02, 0.1), (1.5, 0.06, 0.3)]]
        interpolator = make_interpolator(rows, constrained=True)
        result = interpolate_parameters(interpolator, [[1, *base], [2, *base]])
        nu, sigma, xi = result[0]
        np.testing.assert_allclose([sigma, xi], [0.04, 0.2])
        self.assertAlmostEqual(nu - sigma / xi, -empty_beam_delta_mu(1, base[0], base[-1]))
        self.assertTrue(np.isnan(result[1]).all())
