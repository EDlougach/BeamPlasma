import unittest

import numpy as np

from beamplasma import MillerBoundary, MillerEquilibrium


class MillerGeometryTests(unittest.TestCase):
    def test_signed_triangularity_and_closed_contour(self):
        for delta in (-0.4, 0.0, 0.4):
            with self.subTest(delta=delta):
                boundary = MillerBoundary(0.65, 0.35, 2.2, delta, z0=0.1)
                r, z = boundary.contour(401)
                np.testing.assert_array_equal((r[0], z[0]), (r[-1], z[-1]))
                np.testing.assert_allclose(r[[100, 300]], 0.65 - 0.35 * delta, atol=1e-15, rtol=0)
                np.testing.assert_allclose(z[[100, 300]], (0.87, -0.67), atol=1e-15, rtol=0)
                np.testing.assert_allclose(boundary.bounds, (0.30, 1.0, -0.67, 0.87), atol=1e-15, rtol=0)
                self.assertTrue(boundary.contains(r, z).all())
                np.testing.assert_array_equal(MillerEquilibrium(boundary).surface(1.0, 401), (r, z))

    def test_inversion_of_nested_surfaces(self):
        for delta in (-0.999, -0.4, 0.0, 0.4, 0.999):
            with self.subTest(delta=delta):
                equilibrium = MillerEquilibrium(MillerBoundary(0.8, 0.5, 1.9, delta, z0=-0.1))
                for label in (0.0, 0.01, 0.2, 0.6, 0.95, 1.0):
                    r, z = equilibrium.surface(label, 503)
                    np.testing.assert_allclose(equilibrium.rho(r, z), label, atol=2e-13, rtol=0)
                self.assertEqual(equilibrium.rho(*equilibrium.axis), 0.0)

    def test_containment_and_broadcasting(self):
        boundary = MillerBoundary(0.65, 0.35, 2.2, -0.4)
        equilibrium = MillerEquilibrium(boundary)
        r = [[0.35], [0.65], [0.79], [1.01], [np.nan]]
        z = [0.0, 0.77]
        expected = [[True, False], [True, False], [True, True], [False, False], [False, False]]
        np.testing.assert_array_equal(boundary.contains(r, z), expected)
        np.testing.assert_array_equal(np.isfinite(equilibrium.rho(r, z)), expected)
        self.assertFalse(boundary.contains(np.inf, 0.0))
        self.assertTrue(np.isnan(equilibrium.rho(0.65, -np.inf)))
        ellipse = MillerEquilibrium(MillerBoundary(0.65, 0.35, 2.2, 0.0))
        with np.errstate(invalid="raise"):
            self.assertTrue(np.isnan(ellipse.rho(0.65, np.inf)))

    def test_shell_volumes_match_contours(self):
        levels = np.linspace(0.0, 1.0, 51)
        for delta in (-0.999, -0.4, 0.0, 0.4, 0.999):
            with self.subTest(delta=delta):
                boundary = MillerBoundary(0.65, 0.35, 2.2, delta)
                equilibrium = MillerEquilibrium(boundary)
                volumes = equilibrium.enclosed_volume(levels)
                self.assertEqual(volumes[0], 0.0)
                self.assertTrue(np.all(np.diff(volumes) > 0.0))
                for label in (0.3, 0.7, 1.0):
                    r, z = equilibrium.surface(label, 8193)
                    # The toroidal volume via the polygon cross section's first radial moment.
                    volume = (np.pi / 3.0) * np.sum(
                        (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2) * np.diff(z))
                    np.testing.assert_allclose(equilibrium.enclosed_volume(label), volume, rtol=2e-7)
                if delta == 0.0:
                    elliptic = 2.0 * np.pi**2 * 0.65 * 0.35**2 * 2.2 * levels**2
                    np.testing.assert_allclose(volumes, elliptic, rtol=2e-15)
                if delta == -0.4:
                    self.assertAlmostEqual(volumes[-1], 3.5660987, places=6)

    def test_invalid_inputs(self):
        for geometry in ((0.35, 0.35, 2.2, 0.0), (0.65, 0.0, 2.2, 0.0),
                         (0.65, 0.35, -1.0, 0.0), (0.65, 0.35, 2.2, 1.0),
                         (0.65, 0.35, 2.2, np.nan)):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                MillerBoundary(*geometry)
        boundary = MillerBoundary(0.65, 0.35, 2.2, 0.0)
        equilibrium = MillerEquilibrium(boundary)
        with self.assertRaises(ValueError):
            boundary.contour(3)
        with self.assertRaises(ValueError):
            equilibrium.surface([0.3, 0.6])
        for label in (-0.1, 1.1, np.nan):
            with self.subTest(label=label), self.assertRaises(ValueError):
                equilibrium.enclosed_volume(label)
