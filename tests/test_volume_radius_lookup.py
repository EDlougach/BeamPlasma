"""Checks for the screened direct-GC interpolation table."""

from types import SimpleNamespace
import unittest

import numpy as np

from beamplasma.track_drifts import VolumeRadiusLookup


class VolumeRadiusLookupTests(unittest.TestCase):
    def make_lookup(self, *, mismatch=0., with_hole=False):
        r = np.linspace(1., 2., 11)
        z = np.linspace(-1., 1., 11)
        values = np.broadcast_to(r[None, :] - 1., (len(z), len(r))).copy()
        if with_hole:
            values[4:6, 5:7] = np.nan
        model = SimpleNamespace(
            equilibrium=SimpleNamespace(rho=lambda radius, height: radius - 1. + mismatch),
            volume_radius=lambda rho: rho,
        )
        return VolumeRadiusLookup(dict(r_m=r, z_m=z, rho_volume=values), model, np.linspace(0, 1, 41))

    def test_interpolates_interior_with_shell_boundary_guard(self):
        lookup = self.make_lookup()
        self.assertAlmostEqual(lookup(1.412, .07, preserve_shell=True), .412)
        for radius in (1.39995, 1.4, 1.40005):
            self.assertAlmostEqual(lookup(radius, .07), radius - 1.)
            self.assertIsNone(lookup(radius, .07, preserve_shell=True))

    def test_axis_boundary_and_unverified_stencils_use_exact_lookup(self):
        lookup = self.make_lookup(with_hole=True)
        for r, z in ((1.02, .07), (1.97, .07), (1.55, -.1), (2.01, .07), (1.42, 1.01)):
            with self.subTest(r=r, z=z):
                self.assertIsNone(lookup(r, z))
        self.assertIsNone(self.make_lookup(mismatch=1e-4)(1.412, .07))

    def test_thermal_event_uses_exact_cutoff_with_cached_lookup(self):
        from hotjass import physics

        from beamplasma.track_drifts import drift_track

        unit = np.array([0., 0., 1.])
        zeros = np.zeros(3)
        field = SimpleNamespace(dr=100., dz=100., magnetic=lambda _: unit,
                                guiding_field=lambda _: (1., unit, zeros, zeros),
                                signed_distance=lambda _: 1.)
        model = SimpleNamespace(equilibrium=SimpleNamespace(rho=lambda r, z: r / 2),
                                volume_radius=lambda rho: rho)
        marker = (.8, 0., 0., 0., 1.)
        spec = SimpleNamespace(Eb_keV=100., species="D")
        background = ([0., 1.], [1e20, 1e20], [4., 4.], [1., 3.], [0., 0.])
        horizon = physics.thermalization_time(1e20, 4., 100., "D")
        results = []
        for lookup in (None, lambda r, z, **_: .40005):
            diagnostics = {}
            _, outcome, _, _ = drift_track(field, model, marker, spec, background, horizon,
                                          radial_lookup=lookup, diagnostics=diagnostics)
            self.assertEqual(outcome, "thermal")
            self.assertAlmostEqual(diagnostics["terminal_kinetic_keV"], 1.8)
            results.append(diagnostics)
        self.assertAlmostEqual(results[0]["elapsed_s"], results[1]["elapsed_s"])
        self.assertGreater(results[1]["radial_lookup_hits"], 0)
