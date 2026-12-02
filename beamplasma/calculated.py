"""Reduced fixed-boundary equilibrium with a prescribed toroidal current profile."""

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .equilibrium import MU0
from .grid import GridData, GridEquilibrium
from .miller import MillerEquilibrium


def _edge_distances(boundary, r, z, dr, dz, interior_neighbor):
    """Distance from an interior node to its neighbor or the LCFS."""
    lower = np.zeros_like(r)
    upper = np.ones_like(r)
    edge = ~interior_neighbor
    for _ in range(32):
        mid = (lower + upper) * 0.5
        inside = boundary.contains(r[edge] + dr * mid[edge], z[edge] + dz * mid[edge])
        lower[edge] = np.where(inside, mid[edge], lower[edge])
        upper[edge] = np.where(inside, upper[edge], mid[edge])
    return np.hypot(dr, dz) * np.where(edge, 0.5 * (lower + upper), 1.0)


def _operator(r, z, mask, boundary):
    j, i = np.nonzero(mask)
    row = np.arange(len(i))
    index = np.full(mask.shape, -1)
    index[j, i] = row
    if not len(row):
        raise ValueError("Calculated equilibrium grid contains no interior nodes")
    radius, height = r[i], z[j]
    h_r, h_z = r[1] - r[0], z[1] - z[0]
    neighbors = [index[j, i - 1], index[j, i + 1], index[j - 1, i], index[j + 1, i]]
    west, east, down, up = [
        _edge_distances(boundary, radius, height, dr, dz, n >= 0)
        for (dr, dz), n in zip(((-h_r, 0.0), (h_r, 0.0), (0.0, -h_z), (0.0, h_z)), neighbors)
    ]
    # Unequal spacings give the Dirichlet condition at the true LCFS crossings.
    coefficients = [
        (2.0 + east / radius) / (west * (west + east)),
        (2.0 - west / radius) / (east * (west + east)),
        2.0 / (down * (down + up)),
        2.0 / (up * (down + up)),
    ]
    rows, columns, values = [row], [row], [-sum(coefficients)]
    for neighbor, coefficient in zip(neighbors, coefficients):
        interior = neighbor >= 0
        rows.append(row[interior])
        columns.append(neighbor[interior])
        values.append(coefficient[interior])
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))))
    return splu(matrix.tocsc()), j, i


class CalculatedEquilibrium(GridEquilibrium):
    """Fixed-boundary Grad–Shafranov approximation with constant R B_phi."""

    @classmethod
    def from_boundary(cls, boundary, plasma_current_A, toroidal_field_T, *,
                      grid_size=129, max_iterations=60, tolerance=1e-7):
        """Solve Delta* psi = -mu0 R J_phi with J_phi proportional to 1 - psi_N."""
        if not 33 <= grid_size <= 257 or max_iterations < 2 or not 0 < tolerance < 1:
            raise ValueError("Invalid calculated equilibrium resolution or convergence controls")
        if (not np.isfinite(plasma_current_A) or plasma_current_A == 0.0
                or not np.isfinite(toroidal_field_T)):
            raise ValueError("Calculated equilibrium requires nonzero finite current and finite toroidal field")

        r0, r1, z0, z1 = boundary.bounds
        padding = min(0.08 * (r1 - r0), 0.5 * r0)
        r = np.linspace(r0 - padding, r1 + padding, grid_size)
        z_pad = 0.08 * (z1 - z0)
        z = np.linspace(z0 - z_pad, z1 + z_pad, grid_size)
        rr, zz = np.meshgrid(r, z)
        geometry = MillerEquilibrium(boundary)
        label = geometry.rho(rr, zz)
        mask = label < 1.0 - 1e-8
        lu, j, i = _operator(r, z, mask, boundary)
        cell = (r[1] - r[0]) * (z[1] - z[0])
        shape = np.ones(len(i))
        previous = np.zeros(len(i))
        sign = np.sign(plasma_current_A)
        for iterations in range(1, max_iterations + 1):
            current = shape * (plasma_current_A / (shape.sum() * cell))
            flux = lu.solve(-MU0 * r[i] * current)
            peak = np.max(sign * flux)
            if np.max(np.abs(flux - previous)) <= tolerance * peak:
                break
            previous = flux
            shape = np.clip(sign * flux / peak, 0.0, 1.0)
        else:
            raise ValueError("Calculated equilibrium did not converge")

        psi = np.zeros(rr.shape)
        psi[j, i] = flux
        # Continue flux linearly just outside the cut cells for the edge interpolation.
        # Its sign remains exterior, so non-edge contours stay inside the plasma.
        near = distance_transform_edt(~mask, sampling=(z[1] - z[0], r[1] - r[0]),
                                      return_distances=False, return_indices=True)
        exterior = ~mask
        near_j, near_i = near[:, exterior]
        boundary_clearance = np.maximum(1.0 - label[near_j, near_i], 1e-8)
        # Reconstruct the similar-surface radial label for exterior grid nodes
        # by scaling a point on the same ray from the geometric centre.
        scale = np.maximum(np.maximum(abs((rr - geometry.axis[0]) / boundary.minor_radius),
                                      abs((zz - geometry.axis[1]) /
                                          (boundary.elongation * boundary.minor_radius))) * 2.0, 2.0)
        scaled_r = geometry.axis[0] + (rr[exterior] - geometry.axis[0]) / scale[exterior]
        scaled_z = geometry.axis[1] + (zz[exterior] - geometry.axis[1]) / scale[exterior]
        clearance = np.maximum(geometry.rho(scaled_r, scaled_z) * scale[exterior] - 1.0, 0.0)
        psi[exterior] = -psi[near_j, near_i] * clearance / boundary_clearance

        spline = RectBivariateSpline(z, r, psi)
        best = int(np.argmax(sign * flux))
        # The grid extremum seeds a local, bounded sub-grid refinement.
        fit = minimize(lambda point: -sign * spline.ev(point[1], point[0]),
                       (r[i[best]], z[j[best]]), method="L-BFGS-B",
                       bounds=((r[i[best] - 1], r[i[best] + 1]), (z[j[best] - 1], z[j[best] + 1])))
        axis = tuple(fit.x) if fit.success else (r[i[best]], z[j[best]])
        axis_flux = float(spline.ev(axis[1], axis[0]))
        f = np.full(grid_size, geometry.axis[0] * toroidal_field_T)
        result = cls(boundary, GridData(r, z, psi, axis, axis_flux, 0.0, f))
        result._edge_volume = float(geometry.enclosed_volume(1.0))
        result.plasma_current_A = float(current.sum() * cell)
        result.iterations = iterations
        if result.edge_max_residual > 0.15:
            raise ValueError("Calculated equilibrium boundary flux residual is too large")
        return result
