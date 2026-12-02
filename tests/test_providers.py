from pathlib import Path
import tempfile
import unittest

import numpy as np

from beamplasma import CalculatedEquilibrium, GEQDSKEquilibrium, MillerBoundary, MillerEquilibrium
from beamplasma.equilibrium import MU0
from beamplasma.grid import PolygonBoundary


def write_equilibrium(path, *, nr=65, nz=49, exp="E", psi_scale=1.0):
    """Write a synthetic circular equilibrium with known signed fields."""
    r_min, width, height = 0.4, 1.2, 1.2
    r = np.linspace(r_min, r_min + width, nr)
    z = np.linspace(-height / 2.0, height / 2.0, nz)
    psi = (1.0 - ((r[None, :] - 1.0)**2 + z[:, None]**2) / 0.4**2) * psi_scale
    theta = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    boundary = np.column_stack((1.0 + 0.4 * np.cos(theta), 0.4 * np.sin(theta))).ravel()
    f = -np.full(nr, 1.5)
    values = np.r_[width, height, 1.0, r_min, 0.0,
                   1.0, 0.0, psi_scale, 0.0, -1.5, 1e6, np.zeros(9),
                   f, np.zeros(3 * nr), psi.ravel(), np.ones(nr)]

    def records(data):
        return ["".join(f"{n:16.9E}".replace("E", exp) for n in data[i:i+5])
                for i in range(0, len(data), 5)]

    lines = [f'{"Synthetic test case":48}{0:4d}{nr:4d}{nz:4d}', *records(values),
             f"{len(theta):5d}{1:5d}", *records(np.r_[boundary, 1.6, 0.6])]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


class EquilibriumProviderTests(unittest.TestCase):
    def test_miller_field_matches_flux_and_seed_current(self):
        equilibrium = MillerEquilibrium(MillerBoundary(.65, .35, 2.2, -.4), 1.5e6, -1.5)
        r, z = equilibrium.surface(1, 2001)
        br, bt, bz = equilibrium.field(r, z)
        circulation = (np.sum(0.5 * (br[:-1] + br[1:]) * np.diff(r))
                       + np.sum(0.5 * (bz[:-1] + bz[1:]) * np.diff(z)))
        np.testing.assert_allclose(circulation, -MU0 * 1.5e6, rtol=3e-6)
        np.testing.assert_allclose(bt * r, -.65 * 1.5, rtol=1e-14)
        r, z, h = .77, .23, 1e-6
        br, _, bz = equilibrium.field(r, z)
        np.testing.assert_allclose([br, bz], [
            -(equilibrium.psi(r, z+h) - equilibrium.psi(r, z-h)) / (2*h*r),
            (equilibrium.psi(r+h, z) - equilibrium.psi(r-h, z)) / (2*h*r),
        ], rtol=1e-8)

    def test_calculated_boundary_refinement_and_signs(self):
        boundary = MillerBoundary(.65, .35, 2.2, -.4)
        coarse = CalculatedEquilibrium.from_boundary(boundary, 1e6, 1.5, grid_size=33)
        fine = CalculatedEquilibrium.from_boundary(boundary, 1e6, 1.5, grid_size=65)
        reverse = CalculatedEquilibrium.from_boundary(boundary, -1e6, -1.5, grid_size=65)
        self.assertLess(fine.edge_max_residual, coarse.edge_max_residual)
        self.assertLess(fine.edge_max_residual, .002)
        self.assertIs(fine.boundary, boundary)
        np.testing.assert_allclose(fine.plasma_current_A, 1e6, rtol=1e-14)
        np.testing.assert_allclose(reverse.axis, fine.axis, atol=1e-12)
        np.testing.assert_allclose(reverse.field(.85, .2), -np.asarray(fine.field(.85, .2)), rtol=1e-10)
        self.assertTrue(np.all(np.diff(fine.enclosed_volume(np.linspace(0, 1, 26))) > 0))
        with self.assertRaisesRegex(ValueError, "did not converge"):
            CalculatedEquilibrium.from_boundary(boundary, 1e6, 1.5, grid_size=33, max_iterations=2)

    def test_import_reads_fortran_exponents_and_converts_flux(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.geqdsk"
            write_equilibrium(path, exp="D", psi_scale=-2*np.pi)
            eq = GEQDSKEquilibrium.from_file(path, flux_scale=-1/(2*np.pi))
            np.testing.assert_allclose(eq.rho([1.0, 1.2, 1.5], 0.0), [0.0, 0.5, np.nan], atol=1e-8)
            np.testing.assert_allclose(eq.field(1.2, 0.1), [1.25/1.2, -1.5/1.2, -2.5/1.2], atol=1e-7)
            self.assertLess(eq.edge_max_residual, 1e-7)
            np.testing.assert_array_equal(eq.q_profile, 1.0)
            self.assertEqual(len(eq.limiter), 1)
            volumes = eq.enclosed_volume(np.linspace(0, 1, 26))
            self.assertTrue(np.all(np.diff(volumes) > 0))
            np.testing.assert_allclose(volumes[-1], 2*np.pi**2 * .4**2, rtol=.0003)

    def test_import_uses_fixed_width_and_rejects_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tall.geqdsk"
            write_equilibrium(path, nr=19, nz=1000)
            eq = GEQDSKEquilibrium.from_file(path)
            self.assertEqual(eq.axis, (1.0, 0.0))
            path.write_text("\n".join(path.read_text().splitlines()[:6]), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Truncated"):
                GEQDSKEquilibrium.from_file(path)

    def test_boundary_validation(self):
        with self.assertRaisesRegex(ValueError, "crossing"):
            PolygonBoundary([.5, 1.0, .5, 1.0], [-.5, .5, .5, -.5])
        p = PolygonBoundary([.5, 1., 1., .5], [-1., -1., 1., 1.])
        np.testing.assert_array_equal(p.contains([.3, .5, .75, 1.1], 0.0), [False, True, True, False])
