"""Manufactured fixed-boundary and current-input regression cases."""

import unittest

import numpy as np
from scipy.integrate import quad

from beamplasma import (
    MillerBoundary, current_fit_equilibrium, force_balance_equilibrium, prescribed_current_equilibrium,
)
from beamplasma.equilibrium import MU0
from beamplasma.grid import PolygonBoundary


class FixedBoundaryTests(unittest.TestCase):
    def test_exact_pressure_and_f_with_grid_refinement(self):
        # psi = C (1 - ((R^2 - R0^2)/b)^2 - (Z/h)^2).
        r0, b, h, c = 1.0, 0.65, 0.45, 0.06
        angle = np.linspace(0, 2 * np.pi, 241)
        boundary = PolygonBoundary(np.sqrt(r0**2 + b * np.cos(angle)), h * np.sin(angle))
        u = np.linspace(0, 1, 7)
        p = 8 * c**2 / (MU0 * b**2) * (1 - u)
        f = -np.sqrt(2.0**2 + 4 * c**2 / h**2 * (1 - u))
        coarse, fine = [
            force_balance_equilibrium(boundary, u, p, f, seed_current_A=400_000, grid_size=n)
            for n in (33, 65)
        ]
        self.assertLess(abs(fine.psi_axis - c), abs(coarse.psi_axis - c))
        self.assertLess(fine.edge_max_residual, coarse.edge_max_residual)
        self.assertLess(fine.edge_max_residual, 0.003)
        np.testing.assert_allclose(fine.axis, [r0, 0], atol=5e-5)
        r, z = np.array([0.85, 1.05, 1.15]), np.array([0.1, 0.0, -0.2])
        exact_flux = c * (1 - ((r**2 - r0**2) / b)**2 - (z / h)**2)
        np.testing.assert_allclose(fine.psi(r, z), exact_flux, atol=8e-5)
        np.testing.assert_allclose(fine.f_at_normalized_flux(1), f[-1])
        current = quad(lambda radius: 2 * h * np.sqrt(max(0, 1 - ((radius**2 - r0**2) / b)**2))
                       * c / MU0 * (8 * radius / b**2 + 2 / (h**2 * radius)),
                       np.sqrt(r0**2 - b), np.sqrt(r0**2 + b))[0]
        np.testing.assert_allclose(fine.plasma_current_A, current, rtol=0.01)

    def test_signed_map_normalization_and_pressure_provenance(self):
        boundary = MillerBoundary(0.65, 0.35, 1.8, -0.25)
        r, z = np.linspace(0.3, 1.0, 7), np.linspace(-0.63, 0.63, 7)
        j = -1e6 * np.ones((len(z), len(r)))
        pressure = 2000 * np.ones_like(j)
        preserve = prescribed_current_equilibrium(boundary, r, z, j, f_T_m=-0.9, grid_size=65,
                                                   pressure_Pa=pressure)
        match = prescribed_current_equilibrium(boundary, r, z, j, f_T_m=-0.9, grid_size=65,
                                                normalization="match_total", target_current_A=-450000)
        r_edge, z_edge = boundary.contour(501)
        area = 0.5 * abs(np.dot(r_edge[:-1], z_edge[1:]) - np.dot(r_edge[1:], z_edge[:-1]))
        np.testing.assert_allclose(preserve.plasma_current_A, -1e6 * area, rtol=0.01)
        np.testing.assert_allclose(match.plasma_current_A, -450000, rtol=1e-13)
        np.testing.assert_allclose(match.psi(0.75, 0.1), preserve.psi(0.75, 0.1)
                                   * match.diagnostics["current_scale"], rtol=1e-10)
        self.assertLess(match.psi_axis, 0)
        self.assertLess(float(match.field(0.75, 0.1)[1]), 0)
        np.testing.assert_array_equal(preserve.pressure_map.pressure_Pa, pressure)
        self.assertFalse(preserve.diagnostics["pressure_map"]["enters_magnetic_solve"])
        with self.assertRaisesRegex(ValueError, "sign differs"):
            prescribed_current_equilibrium(boundary, r, z, j, f_T_m=-0.9, grid_size=33,
                                            normalization="match_total", target_current_A=450000)

    def test_current_target_fit_and_edge_f(self):
        boundary = MillerBoundary(0.65, 0.35, 1.8, -0.25)
        eq = current_fit_equilibrium(
            boundary, [0, 0.5, 1], [8000, 4000, 0], [0, 0.33, 0.67, 1],
            [1e6, 9e5, 8e5], edge_f_T_m=-1.0, seed_current_A=650000, grid_size=65,
        )
        self.assertEqual(eq.f_at_normalized_flux(1), -1.0)
        self.assertGreater(eq.plasma_current_A, 0)
        self.assertLess(eq.diagnostics["relative_flux_fixed_point_residual"], 1e-6)
        np.testing.assert_allclose(eq.diagnostics["fit_residual_A_m2"], 0, atol=10)
        self.assertLess(eq.edge_max_residual, 0.004)

    def test_current_fit_checks_the_reconstructed_field_after_convergence(self):
        boundary = MillerBoundary(0.65, 0.35, 1.8, -0.25)
        args = (boundary, [0, .5, 1], [50000, 25000, 0], [0, .33, .67, 1], [1e6, 9e5, 8e5])
        options = dict(seed_current_A=250000, grid_size=65, tolerance=1e-4)
        # This seed has nonpositive F² at an early iterate but recovers.
        equilibrium = current_fit_equilibrium(*args, edge_f_T_m=.1, **options)
        self.assertGreater(min(equilibrium.diagnostics["f_at_shell_edges_T_m"]), 0)
        with self.assertRaisesRegex(ValueError, "converged fit gives F².*edge .*F.* must exceed"):
            current_fit_equilibrium(*args, edge_f_T_m=.02, **options)
