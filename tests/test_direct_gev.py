import unittest

import numpy as np
from scipy.stats import genextreme, invweibull, norm

from fit_cosmo_slics import (binned_scores, coordinates, empty_beam_delta_mu, first_order_std, fit_histogram,
                             fit_names, fit_xi_only, gev_cdf, gev_variance_factor, interpolate_parameters,
                             make_interpolator, sigma_from_std)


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


class VarianceConstrainedFitTests(unittest.TestCase):
    def test_variance_factor_matches_scipy_and_is_undefined_from_one_half(self):
        xi = np.array([-0.4, -0.05, 0.001, 0.2, 0.45])
        np.testing.assert_allclose(gev_variance_factor(xi), genextreme.var(-xi), rtol=1e-10)
        np.testing.assert_allclose(gev_variance_factor([-1e-6, 0, 1e-6]), np.pi**2 / 6, rtol=1e-5)
        self.assertTrue(np.isnan(gev_variance_factor([0.5, 0.8])).all())

    def test_predicted_sigma_gives_the_requested_standard_deviation(self):
        for xi in (-0.2, 0, 0.3):
            with self.subTest(xi=xi):
                self.assertAlmostEqual(genextreme.std(-xi, scale=sigma_from_std(0.03, xi)), 0.03)

    def test_first_order_std_includes_the_mean_convergence_factor(self):
        mean, scatter = 0.2, 0.002
        kappa = mean + scatter * norm.ppf((np.arange(100_000) + 0.5) / 100_000)
        exact = np.std(5 * np.log10(1 - kappa))
        self.assertAlmostEqual(first_order_std(scatter**2, mean) / exact, 1, delta=5e-3)

    def test_binned_scores_match_hand_calculation(self):
        hellinger, chi_squared = binned_scores([10, 30, 60], [0, 0.2, 0.5, 1])
        self.assertAlmostEqual(chi_squared, 100 / 20 + 100 / 50)
        self.assertAlmostEqual(hellinger, np.sqrt(0.5 * ((np.sqrt(0.1) - np.sqrt(0.2))**2
                                                         + (np.sqrt(0.6) - np.sqrt(0.5))**2)))
        hellinger, chi_squared = binned_scores([5, 5], [0, 0, 1])
        self.assertTrue(np.isinf(chi_squared) and np.isfinite(hellinger))

    def test_recovers_shape_with_nu_and_sigma_predicted(self):
        endpoint, std, n, bins = 0.08, 0.02, 100_000, 80
        for xi in (0.01, 0.1, 0.4):
            with self.subTest(xi=xi):
                sigma = sigma_from_std(std, xi)
                model = invweibull(1 / xi, scale=sigma / xi)
                edges = np.r_[-np.inf, model.ppf(np.arange(1, bins) / bins) - endpoint, np.inf]
                counts = np.full(bins, n / bins)
                fit = fit_xi_only(edges, counts, endpoint, std)
                self.assertAlmostEqual(fit['gev_xi'], xi, places=4)
                self.assertAlmostEqual(fit['gev_sigma'] / sigma, 1, places=4)
                self.assertAlmostEqual(fit['gev_nu'] - fit['gev_sigma'] / fit['gev_xi'], -endpoint)
                self.assertFalse(fit['gev_at_bound'])
                parameters = [fit[key] for key in fit_names]
                np.testing.assert_allclose(genextreme.std(-parameters[2], scale=parameters[1]), std)
                hellinger, chi_squared = binned_scores(counts, gev_cdf(edges, *parameters))
                self.assertAlmostEqual(hellinger, fit['gev_hellinger'], places=6)
                self.assertLess(chi_squared, 1e-3)

    def test_flags_a_fit_that_reaches_the_xi_bound(self):
        endpoint, std, xi = 0.08, 0.02, 0.2
        model = invweibull(1 / xi, scale=sigma_from_std(std, xi) / xi)
        edges = np.r_[-np.inf, model.ppf(np.arange(1, 60) / 60) - endpoint, np.inf]
        fit = fit_xi_only(edges, np.full(60, 100.0), endpoint, std / 1000)
        self.assertTrue(fit['gev_at_bound'])
        self.assertAlmostEqual(fit['gev_xi'], 1e-3, places=6)
        self.assertGreater(fit['gev_hellinger'], 0.1)

    def test_rejects_histograms_with_closed_outer_bins(self):
        with self.assertRaisesRegex(ValueError, 'from -inf to inf'):
            fit_xi_only([-1, 0, 1], [10, 10], 0.1, 0.02)
