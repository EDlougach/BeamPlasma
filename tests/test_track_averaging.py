"""Hybrid GC residence, terminal phase and direct guards on a closed orbit."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from hotjass import physics

from beamplasma.track_averaging import OrbitAverager
from beamplasma.track_drifts import drift_track


class HybridTrackingTests(unittest.TestCase):
    def setUp(self):
        def magnetic(x):
            r = np.hypot(*x[:2])
            poloidal = np.r_[-x[2] * x[:2] / r, r - 2.]
            return poloidal / np.linalg.norm(poloidal)

        field = SimpleNamespace(dr=.02, dz=.02, magnetic=magnetic,
                                guiding_field=lambda x: (1., magnetic(x), np.zeros(3), np.zeros(3)),
                                signed_distance=lambda x: 1. - np.hypot(np.hypot(*x[:2]) - 2., x[2]))
        equilibrium = SimpleNamespace(axis=(2., 0.), rho=lambda r, z: np.hypot(r - 2., z),
                                      psi=lambda r, z: (r - 2.)**2 + z**2)
        self.model = SimpleNamespace(equilibrium=equilibrium, volume_radius=lambda rho: rho)
        self.field = field
        self.spec = SimpleNamespace(Eb_keV=120., species="D")
        self.background = np.array([[0., 1.], [1e17, 1e17], [4., 4.], [1., 1.], [1e17, 1e17]])
        self.speed = physics.beam_velocity(self.spec.Eb_keV, self.spec.species)

    def run_marker(self, radius, horizon, hybrid, *, progress=None):
        stats = {}
        samples, outcome, remaining, point = drift_track(
            self.field, self.model, (2. + radius, 0., 0., 0., 1.), self.spec, self.background,
            horizon, hybrid=hybrid, diagnostics=stats, progress=progress,
        )
        return np.asarray(samples), outcome, remaining, point, stats

    def test_complete_cycle_weights_and_partial_final_cycle(self):
        horizon = 72.3 * 2 * np.pi * .404 / self.speed
        direct, reference, e_ref, ref_rz, ref_stats = self.run_marker(.404, horizon, False)
        stages = set()
        hybrid, outcome, energy, rz, stats = self.run_marker(
            .404, horizon, True, progress=lambda stage, *_: stages.add(stage))
        self.assertTrue({"tracing", "averaging", "direct", "sampling"} <= stages)
        self.assertEqual(outcome, reference)
        self.assertGreater(stats["averaged_cycles"], 60)
        self.assertLess(stats["rhs_calls"], ref_stats["rhs_calls"] / 10)
        self.assertAlmostEqual(hybrid[:, 7].sum() / horizon, 1.)
        np.testing.assert_allclose(hybrid[:, 8:10].sum(axis=0), direct[:, 8:10].sum(axis=0), rtol=.002)
        self.assertAlmostEqual(energy + hybrid[:, 8:10].sum(), self.spec.Eb_keV)
        self.assertAlmostEqual(energy, e_ref, places=4)
        np.testing.assert_allclose(rz, ref_rz, atol=1e-3)

    def test_deep_bounce_reuses_full_cycles_and_marginal_pitch_stays_direct(self):
        def magnetic(x):
            return np.array([0., 0., 1 + (x[2] / .20)**2])

        self.field.magnetic = magnetic
        self.field.dr = self.field.dz = .003
        self.field.guiding_field = lambda x: (
            magnetic(x)[2], np.array([0., 0., 1.]), np.array([0., 0., 50 * x[2]]), np.zeros(3),
        )
        for pitch, expected_reason in ((.30, "partial-cycle"), (.54, "trapped-passing-guard")):
            with self.subTest(pitch=pitch):
                marker = (2.404, 0., np.sqrt(1 - pitch**2), 0., pitch)
                period = 2 * np.pi * .20 / (self.speed * np.sqrt(1 - pitch**2))
                stats = {}
                samples, outcome, remaining, point = drift_track(
                    self.field, self.model, marker, self.spec, self.background, 6.5 * period,
                    hybrid=True, diagnostics=stats,
                )
                self.assertEqual(outcome, "horizon")
                self.assertEqual(stats["direct_reason"], expected_reason)
                self.assertEqual(stats["averaged_cycles"] > 0, pitch == .30)
                self.assertAlmostEqual(sum(row[7] for row in samples) / (6.5 * period), 1.)
                self.assertAlmostEqual(remaining + sum(row[8] + row[9] for row in samples), self.spec.Eb_keV)

    def test_rejected_post_skip_trace_replays_without_double_counting(self):
        observe = OrbitAverager.observe

        def reject_confirmation(averager, *args):
            if averager.period is not None:
                return "shell-residence-change"
            return observe(averager, *args)

        horizon = 12.5 * 2 * np.pi * .404 / self.speed
        direct, _, e_ref, ref_rz, ref_stats = self.run_marker(.404, horizon, False)
        with patch.object(OrbitAverager, "observe", reject_confirmation):
            hybrid, outcome, energy, rz, stats = self.run_marker(.404, horizon, True)
        self.assertEqual(stats["averaged_cycles"], 0)
        self.assertEqual(stats["direct_reason"], "rejected-shell-residence-change")
        self.assertEqual(outcome, "horizon")
        self.assertGreater(stats["rhs_calls"], ref_stats["rhs_calls"])
        self.assertAlmostEqual(hybrid[:, 7].sum() / horizon, 1.)
        np.testing.assert_allclose(hybrid[:, 8:10].sum(axis=0), direct[:, 8:10].sum(axis=0), rtol=.002)
        self.assertAlmostEqual(energy, e_ref, places=7)
        np.testing.assert_allclose(rz, ref_rz, atol=1e-3)

    def test_edge_and_short_horizon_stay_direct(self):
        for radius, cycles, reason in ((.93, .3, "near-lcfs"), (.4, .25, "partial-cycle")):
            with self.subTest(reason=reason):
                horizon = cycles * 2 * np.pi * radius / self.speed
                direct, reference, energy_ref, point_ref, _ = self.run_marker(radius, horizon, False)
                hybrid, outcome, energy, point, stats = self.run_marker(radius, horizon, True)
                self.assertEqual(stats["averaged_cycles"], 0)
                self.assertEqual(stats["direct_reason"], reason)
                self.assertEqual(outcome, reference)
                self.assertEqual(energy, energy_ref)
                self.assertEqual(point, point_ref)
                np.testing.assert_array_equal(hybrid, direct)


if __name__ == "__main__":
    unittest.main()
