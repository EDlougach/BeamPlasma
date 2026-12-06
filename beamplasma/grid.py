"""Numerical surfaces and signed fields on an axisymmetric R–Z grid."""

from dataclasses import dataclass

import contourpy
import numpy as np
from scipy.interpolate import RectBivariateSpline

from .miller import _validate_rho


def polygon_volume(r, z):
    """Toroidal volume from the first radial moment of a closed polygon."""
    return float(abs((np.pi / 3.0) * np.sum(
        (r[:-1]**2 + r[:-1] * r[1:] + r[1:]**2) * np.diff(z))))


class PolygonBoundary:
    """An ordered, simple LCFS polygon in metres."""

    def __init__(self, r, z):
        points = np.column_stack((r, z)).astype(float)
        if not 3 <= len(points) <= 4096 or not np.isfinite(points).all() or np.any(points[:, 0] <= 0):
            raise ValueError("LCFS must have 3–4096 finite points at positive R")
        points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0.0, axis=1)]]
        scale = np.ptp(points, axis=0).max()
        if scale <= 0:
            raise ValueError("LCFS has no extent")
        if np.linalg.norm(points[0] - points[-1]) <= 1e-12 * scale:
            points = points[:-1]
        if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("LCFS must have at least three distinct, non-repeated vertices")
        self._points = np.vstack((points, points[0]))
        r, z = self._points.T
        self._bounds = (float(r.min()), float(r.max()), float(z.min()), float(z.max()))
        self._validate_edges(points / scale)
        if polygon_volume(r, z) <= 0:
            raise ValueError("LCFS has zero enclosed volume")

    @staticmethod
    def _validate_edges(points):
        def cross(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        vertices = np.vstack((points, points[0]))
        for i in range(len(points) - 2):
            a, b = vertices[i:i + 2]
            end = len(points) - (i == 0)
            c, d = vertices[i + 2:end], vertices[i + 3:end + 1]
            overlap = (np.maximum(np.minimum(a, b), np.minimum(c, d))
                       <= np.minimum(np.maximum(a, b), np.maximum(c, d))).all(axis=1)
            first = cross(b - a, c - a) * cross(b - a, d - a)
            second = cross(d - c, a - c) * cross(d - c, b - c)
            if np.any(overlap & (first <= 0.0) & (second <= 0.0)):
                raise ValueError("LCFS polygon has crossing or touching non-adjacent edges")

    @property
    def bounds(self):
        return self._bounds

    def contour(self, n_points=400):
        # Keep the original corners so containment and rendering use the identical polygon.
        return tuple(self._points.T.copy())

    def contains(self, r, z):
        r, z = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(z, dtype=float))
        r0, r1, z0, z1 = self.bounds
        tol = 32 * np.finfo(float).eps * max(abs(r0), abs(r1), abs(z0), abs(z1))
        possible = (r >= r0 - tol) & (r <= r1 + tol) & (z >= z0 - tol) & (z <= z1 + tol)
        indices = np.flatnonzero(possible)
        inside = np.zeros(r.size, dtype=bool)
        x0, y0 = self._points[:-1].T
        x1, y1 = self._points[1:].T
        dx, dy = x1 - x0, y1 - y0
        for start in range(0, indices.size, 1024):
            chunk = indices[start:start + 1024]
            x = r.ravel()[chunk, None]
            y = z.ravel()[chunk, None]
            # Half-open crossing rule avoids counting vertices twice.
            cross = (x - x0) * dy - (y - y0) * dx
            crossings = ((y0 > y) != (y1 > y)) & ((cross < 0) == (dy > 0))
            on_edge = ((np.abs(cross) <= tol * (np.abs(dx) + np.abs(dy)))
                       & (x >= np.minimum(x0, x1) - tol) & (x <= np.maximum(x0, x1) + tol)
                       & (y >= np.minimum(y0, y1) - tol) & (y <= np.maximum(y0, y1) + tol))
            inside[chunk] = ((crossings.sum(axis=1) % 2) != 0) | np.any(on_edge, axis=1)
        return inside.reshape(r.shape)


@dataclass(frozen=True)
class GridData:
    r: np.ndarray
    z: np.ndarray
    psi: np.ndarray  # shape (len(z), len(r)), Wb/rad with B_Z = psi_R/R
    axis: tuple[float, float]
    psi_axis: float
    psi_edge: float
    f_profile: np.ndarray  # signed R B_phi, from axis to edge


class GridEquilibrium:
    """Grid-based equilibrium with a separate, authoritative LCFS."""

    radial_coordinate = "sqrt_normalized_poloidal_flux"

    def __init__(self, boundary, data):
        self.boundary = boundary
        self.axis = tuple(data.axis)
        self.psi_axis = float(data.psi_axis)
        self.psi_edge = float(data.psi_edge)
        self._delta_psi = self.psi_edge - self.psi_axis
        r = np.array(data.r, dtype=float, copy=True)
        z = np.array(data.z, dtype=float, copy=True)
        psi = np.array(data.psi, dtype=float, copy=True)
        self._f = np.array(data.f_profile, dtype=float, copy=True)
        if (r.ndim != 1 or z.ndim != 1 or min(r.size, z.size) < 4
                or psi.shape != (z.size, r.size) or not np.all(np.diff(r) > 0)
                or not np.all(np.diff(z) > 0) or not np.isfinite(psi).all()
                or r[0] <= 0.0 or not np.isfinite(self._delta_psi) or self._delta_psi == 0.0
                or self._f.ndim != 1 or self._f.size < 2 or not np.isfinite(self._f).all()):
            raise ValueError("Invalid equilibrium grid, flux range or toroidal field profile")
        if not bool(boundary.contains(*self.axis)):
            raise ValueError("Magnetic axis lies outside the LCFS")
        r0, r1, z0, z1 = boundary.bounds
        if not (r[0] <= r0 <= r1 <= r[-1] and z[0] <= z0 <= z1 <= z[-1]):
            raise ValueError("LCFS lies outside the equilibrium grid")
        self.r_m, self.z_m = r, z
        self.r_m.setflags(write=False)
        self.z_m.setflags(write=False)
        self._spline = RectBivariateSpline(z, r, psi)
        self._normalized = (psi - self.psi_axis) / self._delta_psi
        self._contours = contourpy.contour_generator(x=r, y=z, z=self._normalized)
        self._axis_residual = abs(float(self._spline.ev(self.axis[1], self.axis[0]))
                                  - self.psi_axis) / abs(self._delta_psi)
        edge_r, edge_z = self.boundary.contour(801)
        edge_residual = (self._spline.ev(edge_z, edge_r) - self.psi_edge) / self._delta_psi
        self.edge_rms_residual = float(np.sqrt(np.mean(edge_residual**2)))
        self.edge_max_residual = float(np.max(np.abs(edge_residual)))
        self._edge_volume = polygon_volume(edge_r, edge_z)
        self._f_nodes = np.linspace(0.0, 1.0, self._f.size)

    def __getstate__(self):
        # The contour generator is rebuilt in spawned tracking workers.
        state = self.__dict__.copy()
        del state["_contours"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._contours = contourpy.contour_generator(x=self.r_m, y=self.z_m, z=self._normalized)

    @property
    def axis_flux_residual(self):
        return self._axis_residual

    def _evaluate(self, r, z, *, dz=0, dr=0, inside=None):
        r, z = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(z, dtype=float))
        if inside is None:
            inside = self.boundary.contains(r, z)
        values = np.full(r.shape, np.nan)
        if inside.any():
            values[inside] = self._spline.ev(z[inside], r[inside], dx=dz, dy=dr)
        return values

    def psi(self, r, z):
        return self._evaluate(r, z)

    def rho(self, r, z):
        # Finite grid spacing means the interpolant and the explicit edge can differ.
        # Report that difference separately and keep the LCFS authoritative.
        normalized = (self.psi(r, z) - self.psi_axis) / self._delta_psi
        return np.sqrt(np.clip(normalized, 0.0, 1.0))

    def field(self, r, z):
        return self.field_at_rho(r, z, self.rho(r, z))

    def f_at_normalized_flux(self, psi_n):
        """Return signed R B_phi [T m] at the requested normalized flux."""
        return np.interp(psi_n, self._f_nodes, self._f)

    def field_at_rho(self, r, z, rho):
        toroidal = self.f_at_normalized_flux(np.asarray(rho)**2)
        inside = np.isfinite(rho)
        radius = np.where(inside, r, np.nan)
        return (-self._evaluate(r, z, dz=1, inside=inside) / radius, toroidal / radius,
                self._evaluate(r, z, dr=1, inside=inside) / radius)

    def surface(self, rho, n_points=400):
        label = _validate_rho(rho)
        if label.ndim != 0:
            raise ValueError("Contour sampling requires one radial label")
        if label == 0.0:
            return tuple(np.full(n_points, x) for x in self.axis)
        if label == 1.0:
            return self.boundary.contour(n_points)
        def enclosing_loops(contours):
            return [points for points in contours.lines(float(label**2))
                    if len(points) >= 4 and np.array_equal(points[0], points[-1])
                    and PolygonBoundary(points[:, 0], points[:, 1]).contains(*self.axis)]

        loops = enclosing_loops(self._contours)
        if not loops and label <= 0.1:
            # A sub-grid axis extremum can enclose surfaces smaller than a
            # native cell. Sample the same flux spline on a local finer grid.
            z_knots, r_knots = self._spline.get_knots()
            axes = []
            for location, knots in zip(self.axis, (r_knots, z_knots)):
                knots = np.unique(knots)
                i = np.searchsorted(knots, location)
                axes.append(np.linspace(knots[max(0, i - 3)], knots[min(len(knots) - 1, i + 2)], 129))
            r, z = axes
            local = (self._spline(z, r) - self.psi_axis) / self._delta_psi
            loops = enclosing_loops(contourpy.contour_generator(x=r, y=z, z=local))
        if not loops:
            raise ValueError(f"No closed flux surface around the magnetic axis at rho={label:.4f}")
        return tuple(max(loops, key=lambda p: polygon_volume(*p.T)).T)

    def enclosed_volume(self, rho):
        labels = _validate_rho(rho)
        values = np.empty_like(labels)
        for index, label in np.ndenumerate(labels):
            if label == 0.0:
                values[index] = 0.0
            elif label == 1.0:
                values[index] = self._edge_volume
            else:
                r, z = self.surface(label)
                if not self.boundary.contains(r, z).all():
                    raise ValueError(f"Flux surface at rho={label:.4f} crosses the supplied LCFS")
                values[index] = polygon_volume(r, z)
        return values
