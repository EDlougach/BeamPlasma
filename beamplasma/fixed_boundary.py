"""Fixed-LCFS field solves with explicit toroidal-current and force-balance inputs."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator, RectBivariateSpline
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

from .calculated import _operator
from .equilibrium import MU0
from .grid import GridData, GridEquilibrium


def _axis(values, name, minimum=2):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or not minimum <= values.size <= 4096
            or not np.isfinite(values).all() or not np.all(np.diff(values) > 0)):
        raise ValueError(f"{name} must be a finite, strictly increasing axis")
    return values


def _samples(values, shape, name):
    values = np.asarray(values, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return values


def _contour_distance(r, z, boundary):
    """Distance to the piecewise-linear LCFS for spline continuation."""
    points = np.column_stack((r, z))
    contour = np.asarray(boundary.contour(801)).T
    start, delta = contour[:-1], np.diff(contour, axis=0)
    length2 = np.sum(delta**2, axis=1)
    result = np.empty(len(points))
    for k in range(0, len(points), 512):
        offset = points[k:k + 512, None, :] - start
        t = np.clip(np.sum(offset * delta, axis=2) / length2, 0.0, 1.0)
        result[k:k + 512] = np.sqrt(np.min(np.sum((offset - t[..., None] * delta)**2, axis=2), axis=1))
    return result


class _FixedGrid:
    def __init__(self, boundary, size):
        if type(size) is not int or not 33 <= size <= 257:
            raise ValueError("grid_size must be an integer from 33 to 257")
        self.boundary = boundary
        r0, r1, z0, z1 = boundary.bounds
        pad_r = min(0.08 * (r1 - r0), 0.5 * r0)
        pad_z = 0.08 * (z1 - z0)
        self.r = np.linspace(r0 - pad_r, r1 + pad_r, size)
        self.z = np.linspace(z0 - pad_z, z1 + pad_z, size)
        rr, zz = np.meshgrid(self.r, self.z)
        dr, dz = self.r[1] - self.r[0], self.z[1] - self.z[0]
        self.cell = dr * dz
        distance = _contour_distance(rr.ravel(), zz.ravel(), boundary).reshape(rr.shape)
        # Exclude nodes on the LCFS before constructing the cut-cell operator.
        self.mask = boundary.contains(rr, zz) & (distance > 1e-7 * min(dr, dz))
        self.lu, self.j, self.i = _operator(self.r, self.z, self.mask, boundary)
        self.radius = self.r[self.i]
        self.height = self.z[self.j]
        outside = ~self.mask
        near_j, near_i = distance_transform_edt(
            outside, sampling=(dz, dr), return_distances=False, return_indices=True)[:, outside]
        self.near = near_j, near_i
        self.extrapolation = distance[outside] / np.maximum(distance[self.near], 1e-4 * min(dr, dz))

    def solve(self, current):
        return self.lu.solve(-MU0 * self.radius * current)

    def equilibrium(self, flux, sign, f, current, diagnostics):
        signed_total = float(np.sum(current) * self.cell)
        if not np.isfinite(flux).all() or sign * signed_total <= 0 or np.any(sign * flux <= 0):
            raise ValueError("Flux must retain the sign of the integrated toroidal current inside the LCFS")
        psi = np.zeros(self.mask.shape)
        psi[self.j, self.i] = flux
        psi[~self.mask] = -psi[self.near] * self.extrapolation
        spline = RectBivariateSpline(self.z, self.r, psi)
        best = np.argmax(sign * flux)
        j, i = self.j[best], self.i[best]
        seed = (self.r[i], self.z[j])
        fit = minimize(lambda x: -sign * spline.ev(x[1], x[0]), seed, method="L-BFGS-B",
                       bounds=((self.r[i - 1], self.r[i + 1]), (self.z[j - 1], self.z[j + 1])))
        axis = tuple(fit.x) if fit.success and self.boundary.contains(*fit.x) else seed
        equilibrium = GridEquilibrium(self.boundary, GridData(
            self.r, self.z, psi, axis, float(spline.ev(axis[1], axis[0])), 0.0, f))
        if equilibrium.edge_max_residual > 0.15:
            raise ValueError("LCFS interpolated flux residual exceeds 0.15 of the axis-to-edge flux")
        equilibrium.plasma_current_A = signed_total
        equilibrium.diagnostics = {
            **diagnostics, "grid_size": self.r.size, "signed_current_A": equilibrium.plasma_current_A,
            "axis_flux_Wb_per_rad": equilibrium.psi_axis, "edge_flux_Wb_per_rad": equilibrium.psi_edge,
            "lcfs_max_relative_flux_residual": equilibrium.edge_max_residual,
            "lcfs_rms_relative_flux_residual": equilibrium.edge_rms_residual,
            "current_quadrature": "interior R-Z nodes times dR*dZ",
        }
        for label in (0.25, 0.5, 0.75, 0.95):
            equilibrium.enclosed_volume(label)
        return equilibrium


@dataclass(frozen=True)
class PrescribedPressureMap:
    """Optional pressure samples carried with the equilibrium as input metadata."""

    r_m: np.ndarray
    z_m: np.ndarray
    pressure_Pa: np.ndarray
    provenance: str = "prescribed"


def prescribed_current_equilibrium(boundary, r_m, z_m, j_phi_A_m2, *, f_T_m,
                                   normalization="preserve", target_current_A=None, grid_size=129,
                                   pressure_Pa=None):
    """Solve Ampère's equation for a sampled J_phi(Z,R) and constant signed F."""
    r, z = _axis(r_m, "R"), _axis(z_m, "Z")
    values = _samples(j_phi_A_m2, (z.size, r.size), "J_phi")
    pressure_map = None
    if pressure_Pa is not None:
        pressure = _samples(pressure_Pa, values.shape, "pressure map")
        if np.any(pressure < 0):
            raise ValueError("Pressure map must be nonnegative")
        pressure_map = PrescribedPressureMap(r.copy(), z.copy(), pressure.copy())
    r0, r1, z0, z1 = boundary.bounds
    if r[0] <= 0 or r[0] > r0 or r[-1] < r1 or z[0] > z0 or z[-1] < z1:
        raise ValueError("The R-Z map must cover the entire LCFS bounding box")
    if not np.isfinite(f_T_m) or f_T_m == 0:
        raise ValueError("F must be finite and nonzero")
    if normalization == "match_total":
        if target_current_A is None or not np.isfinite(target_current_A) or target_current_A == 0:
            raise ValueError("match_total requires a finite nonzero signed target current")
    elif normalization != "preserve" or target_current_A is not None:
        raise ValueError("Use preserve without a target, or match_total with a signed target")
    grid = _FixedGrid(boundary, grid_size)
    j_phi = RegularGridInterpolator((z, r), values)(np.column_stack((grid.height, grid.radius)))
    raw = float(np.sum(j_phi) * grid.cell)
    if abs(raw) <= 1e-12 * np.sum(np.abs(j_phi)) * grid.cell:
        raise ValueError("J_phi has zero or nearly cancelling total current")
    scale = 1.0 if normalization == "preserve" else target_current_A / raw
    if scale <= 0:
        raise ValueError("Target current sign differs from the signed map integral")
    j_phi *= scale
    equilibrium = grid.equilibrium(grid.solve(j_phi), np.sign(raw), np.full(2, f_T_m), j_phi, {
        "source": "prescribed_j_phi_RZ", "normalization": normalization,
        "unscaled_current_A": raw, "current_scale": scale, "target_current_A": target_current_A,
        "force_balance_enforced": False,
    })
    equilibrium.pressure_map = pressure_map
    if pressure_map is not None:
        equilibrium.diagnostics["pressure_map"] = {
            "provenance": pressure_map.provenance, "role": "carried_through",
            "enters_magnetic_solve": False, "enters_thermal_solve": False,
        }
    return equilibrium


def _force_balance(grid, source, seed_current_A, max_iterations, tolerance, *, audit=None):
    if (not np.isfinite(seed_current_A) or seed_current_A == 0 or type(max_iterations) is not int
            or not 2 <= max_iterations <= 2000 or not 0 < tolerance < 1):
        raise ValueError("Invalid signed current seed or force-balance iteration controls")
    sign = np.sign(seed_current_A)
    flux = grid.solve(np.full(grid.radius.shape, seed_current_A / (grid.cell * grid.radius.size)))
    for iteration in range(1, max_iterations + 1):
        span = float(flux[np.argmax(sign * flux)])
        if not np.isfinite(span) or sign * span <= 0:
            raise ValueError("Force-balance iteration lost its signed flux span")
        normalized = np.clip(1.0 - flux / span, 0.0, 1.0)
        current, field = source(normalized, span)
        update = grid.solve(current)
        residual = float(np.max(np.abs(update - flux)) / abs(span))
        if residual <= tolerance:
            f_profile, diagnostics = field()
            if audit is not None:
                final_span = update[np.argmax(sign * update)]
                diagnostics.update(audit(np.clip(1.0 - update / final_span, 0.0, 1.0), current))
            return grid.equilibrium(update, sign, f_profile, current, {
                **diagnostics, "seed_current_A": seed_current_A,
                "force_balance_enforced": True, "iterations": iteration,
                "relative_flux_fixed_point_residual": residual,
            })
        flux += 0.5 * (update - flux)
    raise ValueError(f"Force-balance iteration did not converge (relative flux residual {residual:.3g})")


def force_balance_equilibrium(boundary, psi_n, pressure_Pa, f_T_m, *, seed_current_A,
                              grid_size=129, max_iterations=150, tolerance=1e-7):
    """Solve Δ*ψ = -μ0 R² p'(ψ) - F(ψ) F'(ψ) for specified p and signed F."""
    nodes, pressure = _pressure(psi_n, pressure_Pa)
    f = _samples(f_T_m, nodes.shape, "F")
    if np.any(f == 0) or not np.all(np.sign(f) == np.sign(f[0])):
        raise ValueError("The F profile must be nonzero and of one sign")
    dp = PchipInterpolator(nodes, pressure).derivative()
    f2 = PchipInterpolator(nodes, f**2)
    df2 = f2.derivative()
    grid = _FixedGrid(boundary, grid_size)
    f_out = np.sign(f[0]) * np.sqrt(f2(np.linspace(0.0, 1.0, 513)))

    def source(u, span):
        radius = grid.radius
        current = -(radius * dp(u) + 0.5 * df2(u) / (MU0 * radius)) / span
        return current, lambda: (f_out, {"source": "specified_p_and_F"})

    return _force_balance(grid, source, seed_current_A, max_iterations, tolerance)


def _pressure(psi_n, pressure_Pa):
    nodes = _axis(psi_n, "psi_n")
    pressure = _samples(pressure_Pa, nodes.shape, "pressure")
    if nodes[0] != 0 or nodes[-1] != 1 or np.any(pressure < 0):
        raise ValueError("Pressure must be nonnegative and psi_n must span 0 to 1")
    return nodes, pressure


def current_fit_equilibrium(boundary, psi_n, pressure_Pa, shell_edges, target_j_phi_A_m2, *,
                            edge_f_T_m, seed_current_A, grid_size=129, max_iterations=200, tolerance=1e-6):
    """Fit F dF/dψ to poloidal-area-averaged J_phi targets in normalized-flux shells."""
    nodes, pressure = _pressure(psi_n, pressure_Pa)
    dp = PchipInterpolator(nodes, pressure).derivative()
    edges = _axis(shell_edges, "shell_edges")
    target = _samples(target_j_phi_A_m2, (edges.size - 1,), "target shell J_phi")
    if edges[0] != 0 or edges[-1] != 1 or not np.isfinite(edge_f_T_m) or edge_f_T_m == 0:
        raise ValueError("Shell edges must span 0 to 1 and edge F must be finite and nonzero")
    grid = _FixedGrid(boundary, grid_size)
    radius = grid.radius
    reciprocal_r = 1.0 / radius

    def source(u, span):
        shell = np.searchsorted(edges[1:-1], u, side="right")
        count = np.bincount(shell, minlength=target.size)
        if np.any(count == 0):
            raise ValueError("Current-fit shell has no grid samples; use wider shells or refine the grid")
        pressure_current = -radius * dp(u) / span
        pressure_sum = np.bincount(shell, weights=pressure_current, minlength=target.size)
        inverse_sum = np.bincount(shell, weights=reciprocal_r, minlength=target.size)
        coefficient = (target * count - pressure_sum) / inverse_sum
        current = pressure_current + coefficient[shell] * reciprocal_r
        return current, lambda: fitted_field(coefficient, span)

    def fitted_field(coefficient, span):
        # Only the current enters the flux iteration. Check signed F when
        # reconstructing the field from the converged current fit.
        increments = -2.0 * span * MU0 * coefficient * np.diff(edges)
        loss = np.r_[np.cumsum(increments[::-1])[::-1], 0.0]
        f2 = edge_f_T_m**2 - loss
        if not np.isfinite(f2).all():
            raise ValueError("The converged fit gives nonfinite F². Check the pressure and current inputs.")
        minimum = int(np.argmin(f2))
        if f2[minimum] <= 0:
            limit = np.sqrt(loss[minimum])
            raise ValueError(
                f"The converged fit gives F² = {f2[minimum]:.3g} (T m)² at ψₙ = {edges[minimum]:.3g}. "
                f"For these pressure and current targets, edge |F| must exceed {limit:.4g} T m "
                f"(set to {abs(edge_f_T_m):.4g} T m)."
            )
        f = np.sign(edge_f_T_m) * np.sqrt(np.interp(np.linspace(0.0, 1.0, 513), edges, f2))
        return f, {
            "source": "fit_shell_mean_j_phi", "current_fit_coordinate": "psi_n",
            "shell_edges": edges.tolist(), "target_shell_j_phi_A_m2": target.tolist(),
            "f_at_shell_edges_T_m": (np.sign(edge_f_T_m) * np.sqrt(f2)).tolist(),
        }

    def audit(u, current):
        shell = np.searchsorted(edges[1:-1], u, side="right")
        count = np.bincount(shell, minlength=target.size)
        if np.any(count == 0):
            raise ValueError("Converged current-fit grid has an empty shell")
        achieved = np.bincount(shell, weights=current, minlength=target.size) / count
        return {"shell_sample_counts": count.tolist(), "fit_shell_j_phi_A_m2": achieved.tolist(),
                "fit_residual_A_m2": (achieved - target).tolist()}

    return _force_balance(grid, source, seed_current_A, max_iterations, tolerance, audit=audit)
