import unittest
from unittest.mock import patch

import numpy as np
from astropy.cosmology import Flatw0waCDM
from scipy.integrate import simpson
from scipy.stats import norm

from fit_cosmo_slics import empty_beam_delta_mu
from transfer_cosmo_slics import (
    background, convolved_pdf, default_settings, descriptors, matter_power, model_names,
    predict, quantile_statistics, transfer, validate,
)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.cosmo = dict(OM=0.2905, h=0.6898, sigma8=0.826, w0=-1, wa=0)
        self.p = np.linspace(0, 1, 101)
        self.training = dict(
            p=self.p, quantiles=np.array([self.p * width - 0.5 * width for width in (0.1, 0.2, 0.4)]),
            descriptor=np.array([[1000, 0.03, 0.1], [1200, 0.05, 0.2], [1400, 0.08, 0.5]]),
            realisation=np.array(['00', '01', '02']), redshift=np.array([0.5, 0.7, 1.0]),
        )

    def test_background_matches_astropy_and_previous_endpoint(self):
        for wa in (-0.4, 0, 0.3):
            c = dict(self.cosmo, wa=wa)
            astro = Flatw0waCDM(H0=100*c['h'], Om0=c['OM'], w0=c['w0'], wa=wa, Tcmb0=0)
            for z in (0.08, 1, 3.5):
                bg = background(z, c)
                np.testing.assert_allclose(bg['DA_Mpc'], astro.angular_diameter_distance(z).value, rtol=1e-7)
                if wa == 0:
                    self.assertAlmostEqual(bg['endpoint'], empty_beam_delta_mu(z, c['OM'], c['w0']), places=8)
        with self.assertRaises(ValueError):
            background(1, dict(self.cosmo, w0=-0.4, wa=1))

    def test_projected_variance_units_against_constant_power(self):
        class ConstantPower:
            def P(self, z, k, grid):
                return np.ones((len(z), len(k)))

        settings = dict(default_settings, pixel_arcsec=1e-9, nk=1024, kmax=2)
        result = descriptors(1, self.cosmo, ConstantPower(), settings)
        bg = background(1, self.cosmo)
        expected = np.sum(bg['W']**2 * bg['dchi']) * (2**2 - (2*np.pi/505)**2) / (4*np.pi)
        np.testing.assert_allclose(result['variance_eta'] * bg['K']**2, expected, rtol=1e-7)
        kmin, kmax = 2*np.pi/505, settings['kmax']
        primitive = lambda k: k**2 * (np.log(k)/2 - 1/4)
        expected_log_k = (primitive(kmax) - primitive(kmin)) / ((kmax**2 - kmin**2)/2)
        np.testing.assert_allclose(result['k_effective'], np.exp(expected_log_k), rtol=1e-7)
        self.assertAlmostEqual(result['slope_effective'], 0, places=12)
        lens_weights = bg['W']**2 * bg['dchi']
        expected_z = np.average(bg['z_lens'], weights=lens_weights)
        expected_width = np.sqrt(np.average((bg['z_lens'] - expected_z)**2, weights=lens_weights))
        np.testing.assert_allclose([result['z_effective'], result['z_width']],
                                   [expected_z, expected_width], rtol=1e-12)

    def test_spectral_descriptors_track_slope_not_power_amplitude(self):
        class PowerLaw:
            def __init__(self, amplitude):
                self.amplitude = amplitude

            def P(self, z, k, grid):
                return self.amplitude * np.exp(-np.asarray(z))[:, None] * np.asarray(k)[None, :]**-1.5

        settings = dict(default_settings, kmax=2)
        result = descriptors(1, self.cosmo, PowerLaw(1), settings)
        increased = descriptors(1, self.cosmo, PowerLaw(3), settings)
        self.assertAlmostEqual(result['slope_effective'], -1.5, places=12)
        for key in ('k_effective', 'slope_effective', 'z_effective', 'z_width', 'high_k_fraction'):
            self.assertAlmostEqual(result[key], increased[key], places=12)
        self.assertAlmostEqual(increased['variance_eta'] / result['variance_eta'], 3, places=12)

    def test_quantile_closure_monotonicity_and_out_of_range_flag(self):
        for name in model_names:
            q, _, outside = transfer(self.training, self.training['descriptor'], name)
            np.testing.assert_allclose(q, self.training['quantiles'], atol=1e-15)
            self.assertFalse(outside.any())
            nearby, _, _ = transfer(self.training, self.training['descriptor'] * (1 + 1e-8), name)
            np.testing.assert_allclose(nearby, q, atol=1e-8)
            q, _, outside = transfer(self.training, np.array([[1700, 0.1, 0.8]]), name)
            self.assertTrue(outside[0])
            self.assertTrue((np.diff(q) >= 0).all())
        mean, std, skewness = quantile_statistics(np.array([0., 1.]), np.array([-1., 1.]))
        self.assertAlmostEqual(float(mean), 0)
        self.assertAlmostEqual(float(std), np.sqrt(1/3))
        self.assertAlmostEqual(float(skewness), 0)

    def test_whole_cosmology_holdout_has_no_shape_leakage(self):
        original, _ = validate(self.training, 2)
        changed = dict(self.training, quantiles=self.training['quantiles'].copy())
        changed['quantiles'][0] += 10
        modified, _ = validate(changed, 2)
        np.testing.assert_array_equal(modified[:, 0], original[:, 0])
        self.assertFalse(np.allclose(modified[:, 1], original[:, 1]))

    def test_gaussian_convolution_normalisation_and_translation(self):
        p, q = np.array([0., 1.]), np.array([-0.03, 0.07])
        x = np.linspace(-1, 1, 2001)
        y = convolved_pdf(x, p, q, 0.1)
        exact = (norm.cdf((x+0.03)/0.1) - norm.cdf((x-0.07)/0.1)) / 0.1
        np.testing.assert_allclose(y, exact, atol=1e-7)
        self.assertAlmostEqual(simpson(y, x=x), 1, places=8)
        np.testing.assert_allclose(convolved_pdf(x+0.5, p, q+0.5, 0.1), y, atol=1e-14)
        with self.assertRaises(ValueError):
            convolved_pdf(x, p, q, 0)

    def test_predict_rejects_outside_training_range(self):
        import json
        training = dict(self.training, settings=json.dumps(default_settings))
        with patch('transfer_cosmo_slics.matter_power'), patch('transfer_cosmo_slics.descriptors') as desc:
            desc.return_value = dict(DA_Mpc=10000, K=0.5, variance_eta=5)
            with self.assertRaisesRegex(ValueError, 'outside'):
                predict(training, self.cosmo, [1])
            _, info = predict(training, dict(self.cosmo, wa=-0.1), [1], allow_extrapolation=True)
            self.assertTrue(info[0]['unvalidated_wa'])
            self.assertTrue(info[0]['outside_feature_box'])


class PowerTests(unittest.TestCase):
    def test_actual_camb_cpl_variance_and_amplitude_response(self):
        cosmo = dict(OM=0.2905, h=0.6898, sigma8=0.826, w0=-1, wa=-0.3)
        settings = dict(default_settings, kmax=10)
        values = []
        for amplitude in (1, 1.1):
            c = dict(cosmo, sigma8=cosmo['sigma8']*amplitude)
            power = matter_power(c, 1, settings['kmax'])
            values.append(descriptors(1, c, power, settings))
        self.assertEqual(values[0]['K'], values[1]['K'])
        self.assertEqual(values[0]['DA_Mpc'], values[1]['DA_Mpc'])
        self.assertGreater(values[1]['variance_eta'], values[0]['variance_eta'])
        self.assertGreater(values[0]['variance_eta'], values[0]['variance_eta_khalf'])
        self.assertGreater(values[0]['variance_eta'], values[0]['variance_eta_pixel2'])
        fine = descriptors(1, c, power, dict(settings, nk=512, nz=128))
        np.testing.assert_allclose(fine['variance_eta'], values[1]['variance_eta'], rtol=1e-3)


if __name__ == '__main__':
    unittest.main()
