import unittest

import numpy as np

from beamplasma import MillerBoundary, MillerEquilibrium
from beamplasma.deposition import FluxTrace, Ray


class NeutralDepositionTests(unittest.TestCase):
    def setUp(self):
        equilibrium = MillerEquilibrium(MillerBoundary(1.0, 0.4, 1.5, 0.0), 1e6, 2.0)
        self.trace = FluxTrace(equilibrium, np.linspace(0.0, 1.0, 21))

    def test_two_intervals_and_no_attenuation_in_gap(self):
        ray = Ray(0.5, 0.0, 0.0, 1)
        tracks = self.trace.sample([(ray, 1.0)])
        self.assertEqual(len(tracks[0].intervals), 2)
        length = 2 * (np.sqrt(1.4**2 - .5**2) - np.sqrt(.6**2 - .5**2))
        component = self.trace.deposit(tracks, 1e6, 1e-14, lambda rho: .6)
        np.testing.assert_allclose(component.transmitted_w, 1e6*np.exp(-.6*length), rtol=1e-12)
        np.testing.assert_allclose(component.birth_rate_m3_s @ self.trace.shell_volume_m3 * 1e-14,
                                   component.captured_w, rtol=1e-14)
        np.testing.assert_allclose(component.captured_w + component.transmitted_w, 1e6, rtol=1e-13)
        self.assertTrue(np.all(np.abs(component.pitch[np.isfinite(component.pitch)]) <= 1))

    def test_post_intercepts_surviving_neutrals_and_miss_transmits(self):
        rays = [(Ray(.4, 0, 0, 1), .75), (Ray(1.5, 0, 0, 1), .25)]
        tracks = self.trace.sample(rays, .6)
        self.assertEqual(len(tracks[0].intervals), 1)
        self.assertEqual(len(tracks[1].intervals), 0)
        captured = self.trace.deposit(tracks, 2e6, 1e-14, lambda rho: .5)
        self.assertEqual(captured.transmitted_w, .5e6)
        self.assertGreater(captured.intercepted_w, 0)
        np.testing.assert_allclose(captured.captured_w + captured.transmitted_w + captured.intercepted_w,
                                   2e6, rtol=1e-14)

    def test_tilted_crossings_and_tangent_apex(self):
        ray = Ray(.95, .15, 23.0, -1)
        intervals, post = self.trace.intervals(ray)
        self.assertIsNone(post)
        self.assertEqual(len(intervals), 1)
        r, z = ray.position(np.array(intervals[0]))
        np.testing.assert_allclose(np.hypot((r-1)/.4, z/.6), 1.0, atol=4e-6)
        apex = Ray(1.0, 0.6000000000000001, 0.0, 1)
        self.assertEqual(self.trace.intervals(apex), ([], None))

    def test_energy_components_share_one_trace(self):
        tracks = self.trace.sample([(Ray(1.0, 0, 0, -1), 1.0)])
        first = self.trace.deposit(tracks, 2e6, 2e-14, lambda rho: .4)
        second = self.trace.deposit(tracks, 1e6, 1e-14, lambda rho: .7)
        self.assertGreater(second.captured_w / second.injected_w, first.captured_w / first.injected_w)
        self.assertTrue(np.all(first.pitch[np.isfinite(first.pitch)] < 0))

    def test_capture_is_stable_under_ray_step_refinement(self):
        equilibrium = MillerEquilibrium(MillerBoundary(.65, .35, 2.2, -.4), 1e6, 1.5)
        edge = np.linspace(0.0, 1.0, 26)
        rays = [(Ray(.51, .02, 12, 1), .65), (Ray(.46, -.05, 12, 1), .35)]
        captured = []
        for resolution in (64, 128, 256):
            trace = FluxTrace(equilibrium, edge, samples_per_minor_radius=resolution)
            data = trace.deposit(trace.sample(rays), 1.0, 1e-14,
                                 lambda rho: .8 * (1.0 - rho**2)**.56)
            captured.append(data.captured_w)
        np.testing.assert_allclose(captured[:2], captured[2], rtol=2e-4)
