import pickle
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import genextreme, gengamma, gumbel_r

from fit_cosmo_slics_old import (
    coordinates, empty_beam_delta_mu, fit_histogram, fit_names, gev_cdf, interpolate_parameters,
    make_interpolator,
)


class MagnitudeFitTests(unittest.TestCase):
    def test_empty_beam_endpoint(self):
        # Einstein-de Sitter has 1+z(chi) = (1-chi/2)**-2 in units of c/H0.
        z = 1.5
        chi_s = 2 * (1 - 1 / np.sqrt(1 + z))
        integral = quad(lambda chi: chi * (1 - chi / chi_s) / (1 - chi / 2)**2, 0, chi_s)[0]
        self.assertAlmostEqual(empty_beam_delta_mu(z, 1, -1), 5 * np.log10(1 + 1.5 * integral))

    def test_levy_fit_recovers_paper_parameters_in_magnitude_units(self):
        p = (np.arange(10000) + 0.5) / 10000
        scale, n, m = 0.015, 4, 2
        N = gengamma.ppf(p, (n - 1) / m, -m, scale=scale)
        fit, _, counts = fit_histogram(0.09 - N, 0.09, 60)
        np.testing.assert_allclose([fit[key] for key in fit_names[:3]],
                                   [np.log(2 * scale**m) / 2, n, m], rtol=0.005)
        self.assertEqual(counts.sum(), len(p))
        self.assertLess(fit['levy_hellinger'], fit['gev_hellinger'])

    def test_gev_shape_convention_and_outside_samples(self):
        p = (np.arange(10000) + 0.5) / 10000
        N = genextreme.ppf(p, 0.17, loc=0.014, scale=0.005)
        values = 0.09 - N
        fit, _, counts = fit_histogram(values, 0.09, 60)
        self.assertGreater(fit['n_outside_levy'], 0)
        self.assertEqual(fit['n_outside_levy'], (values >= 0.09).sum())
        self.assertEqual(counts.sum(), len(p))
        np.testing.assert_allclose([fit[key] for key in fit_names[3:]],
                                   [0.014, 0.005, -0.17], rtol=0.01)
        np.testing.assert_allclose(gev_cdf(N, 0.014, 0.005, 0), gumbel_r.cdf(N, loc=0.014, scale=0.005))

    def test_saved_joint_interpolator(self):
        cosmologies = np.vstack([np.zeros(4), np.eye(4)])
        points = np.array([[z, *cosmo] for i, cosmo in enumerate(cosmologies)
                           for z in [1.5 + i/10, 0.1 + i/10]])
        values = points @ np.arange(30).reshape(5, 6)
        rows = [{**dict(zip(coordinates, p)), **dict(zip(fit_names, v))}
                for p, v in zip(points, values)]
        saved = pickle.loads(pickle.dumps(make_interpolator(rows)))
        np.testing.assert_allclose(interpolate_parameters(saved, points), values)
        np.testing.assert_allclose(interpolate_parameters(saved, points.mean(axis=0))[0],
                                   values.mean(axis=0))
        outside = [[1, 1, 1, 1, 1], [0.2, 0.2, 0.2, 0.2, 0.2]]
        self.assertTrue(np.isnan(interpolate_parameters(saved, outside)).all())


if __name__ == '__main__':
    unittest.main()
