"""Prescribed nodal R-Z thermal fields and their reduced flux-shell projection."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


class ThermalBackground:
    """Bilinear [Z,R] samples of ne [m^-3], Te and Ti [keV]."""

    def __init__(self, r_m, z_m, ne, te, ti, *, valid=None):
        r, z = (np.array(axis, dtype=float, copy=True) for axis in (r_m, z_m))
        for axis in (r, z):
            if (axis.ndim != 1 or not 2 <= len(axis) <= 1024 or not np.isfinite(axis).all()
                    or not np.all(np.diff(axis) > 0)):
                raise ValueError("Thermal map axes must be finite and strictly increasing (2–1024 nodes)")
        if r[0] <= 0:
            raise ValueError("Thermal map R must be positive")
        shape = (len(z), len(r))
        mask = np.ones(shape, dtype=bool) if valid is None else np.asarray(valid)
        if mask.shape != shape or mask.dtype != bool:
            raise ValueError("Thermal map valid mask must be boolean and have shape [Z,R]")
        values = np.asarray((ne, te, ti), dtype=float)
        if values.shape != (3, *shape) or not np.all(np.isfinite(values[:, mask]) & (values[:, mask] >= 0)):
            raise ValueError("Thermal maps must have shape [Z,R] and finite nonnegative valid samples")
        self.r_m, self.z_m = r, z
        self._fields = RegularGridInterpolator((z, r), np.moveaxis(np.where(mask, values, 0), 0, -1))
        self._valid = RegularGridInterpolator((z, r), mask.astype(float))
        r.setflags(write=False)
        z.setflags(write=False)

    def sample(self, r, z):
        points = np.column_stack((z, r))
        if np.any(self._valid(points) < 1 - 1e-12):
            raise ValueError("A thermal interpolation stencil uses invalid nodes inside the LCFS")
        return self._fields(points).T

    def project(self, model):
        """Return reduced nodal profiles and auditable midpoint weights."""
        r0, r1, z0, z1 = model.equilibrium.boundary.bounds
        if not (self.r_m[0] <= r0 and self.r_m[-1] >= r1 and self.z_m[0] <= z0 and self.z_m[-1] >= z1):
            raise ValueError("Thermal map must cover the entire LCFS bounding box")
        edges = model.trace.edges
        for size in (129, 257, 513):
            dr, dz = (r1 - r0) / size, (z1 - z0) / size
            r = r0 + (np.arange(size) + 0.5) * dr
            z = z0 + (np.arange(size) + 0.5) * dz
            rr, zz = np.meshgrid(r, z)
            rho = model.equilibrium.rho(rr, zz)
            inside = np.isfinite(rho)
            shell = np.minimum(np.searchsorted(edges, rho[inside], side="right") - 1, len(edges) - 2)
            cell_volume = 2 * np.pi * rr[inside] * dr * dz
            volume = np.bincount(shell, weights=cell_volume, minlength=len(edges) - 1)
            if np.all(volume > 0):
                break
        else:
            raise ValueError("Midpoint projection could not populate every equilibrium shell")
        weight = cell_volume / volume[shell]
        averages = np.asarray([np.bincount(shell, weights=weight * field, minlength=len(volume))
                               for field in self.sample(rr[inside], zz[inside])])
        axis = self.sample(*([float(x)] for x in model.equilibrium.axis))[:, 0]
        if np.any(axis <= 0) or np.any(averages <= 0):
            raise ValueError("Projected density and temperatures must be positive in the plasma")
        volume_edges = model.volume_radius(edges)
        centres = 0.5 * (volume_edges[1:] + volume_edges[:-1])
        radial = np.r_[0.0, centres, 1.0]
        profiles = (radial, *(np.r_[origin, mean, mean[-1]] for origin, mean in zip(axis, averages)))
        return profiles, {
            "r_m": r, "z_m": z, "axis_order": ["Z", "R"], "sample_location": "cell_midpoint",
            "active_flat_indices": np.flatnonzero(inside), "shell_index": shell,
            "shell_mean_weight": weight, "raw_shell_quadrature_volume_m3": volume,
            "shell_ne_m3": averages[0], "shell_te_keV": averages[1], "shell_ti_keV": averages[2],
            "rho_volume": radial, "ne_m3": profiles[1], "te_keV": profiles[2], "ti_keV": profiles[3],
            "provenance": "reconstructed",
        }
