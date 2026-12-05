"""An analytical family of nested, geometrically similar Miller surfaces."""

from dataclasses import dataclass, field
import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .equilibrium import MU0


# Quadrature over the right half of the unit circle before shaping.
_nodes, _weights = np.polynomial.legendre.leggauss(32)
_half_theta = (np.pi / 2.0) * _nodes
_slice_y = np.sin(_half_theta)
_slice_weights = (np.pi / 2.0) * _weights * np.cos(_half_theta) ** 2
_EDGE_TOLERANCE = 32 * np.finfo(float).eps


@dataclass(frozen=True)
class MillerBoundary:
    """Miller LCFS with geometric triangularity and lengths in metres."""

    major_radius: float
    minor_radius: float
    elongation: float
    triangularity: float
    z0: float = 0.0

    def __post_init__(self):
        if not np.all(np.isfinite((self.major_radius, self.minor_radius, self.elongation,
                                  self.triangularity, self.z0))):
            raise ValueError("Miller geometry parameters must be finite")
        if not 0.0 < self.minor_radius < self.major_radius:
            raise ValueError("Miller geometry requires major_radius > minor_radius > 0")
        if self.elongation <= 0.0:
            raise ValueError("Elongation must be positive")
        if abs(self.triangularity) >= 1.0:
            raise ValueError("Geometric triangularity must satisfy |delta| < 1")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        height = self.elongation * self.minor_radius
        return (self.major_radius - self.minor_radius, self.major_radius + self.minor_radius,
                self.z0 - height, self.z0 + height)

    @property
    def _alpha(self) -> float:
        return float(np.arcsin(self.triangularity))

    def _surface(self, rho: float, n_points: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        count = operator.index(n_points)
        if count < 4:
            raise ValueError("A closed contour requires at least four points")
        theta = np.linspace(0.0, 2.0 * np.pi, count)
        a = rho * self.minor_radius
        r = self.major_radius + a * np.cos(theta + self._alpha * np.sin(theta))
        z = self.z0 + self.elongation * a * np.sin(theta)
        r[-1], z[-1] = r[0], z[0]
        return r, z

    def contour(self, n_points: int = 400) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._surface(1.0, n_points)

    def _normalized_coordinates(self, r: ArrayLike, z: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        r, z = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(z, dtype=float))
        return ((r - self.major_radius) / self.minor_radius,
                (z - self.z0) / (self.elongation * self.minor_radius))

    def contains(self, r: ArrayLike, z: ArrayLike) -> NDArray[np.bool_]:
        x, y = self._normalized_coordinates(r, z)
        return np.asarray(_inside_slice(x, y, 1.0, self._alpha, _EDGE_TOLERANCE))


def _inside_slice(x, y, rho, alpha: float, tolerance: float = 0.0):
    # At height y, the two sides are obtained with opposite signs of cos(theta).
    # Squaring avoids a square root and retains precision near the apexes.
    with np.errstate(over="ignore", invalid="ignore"):
        angle = alpha * np.clip(y / rho, -1.0, 1.0)
        cos_angle = np.cos(angle)
        centered_x = x + y * np.sin(angle)
        left = centered_x ** 2 + (y * cos_angle) ** 2
        right = (rho ** 2 + tolerance) * cos_angle ** 2
    return left <= right


def _validate_rho(rho: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(rho, dtype=float)
    if np.any(~np.isfinite(values) | (values < 0.0) | (values > 1.0)):
        raise ValueError("Radial labels must be finite and in [0, 1]")
    return values


@dataclass(frozen=True)
class MillerEquilibrium:
    """Similar surfaces with quadratic flux and constant R B_phi."""

    boundary: MillerBoundary
    plasma_current_A: float = 0.0
    toroidal_field_T: float = 0.0
    _flux_scale: float = field(init=False, repr=False)

    def __post_init__(self):
        if not np.all(np.isfinite((self.plasma_current_A, self.toroidal_field_T))):
            raise ValueError("Current and toroidal field must be finite")
        # Normalize the quadratic flux by Ampère's law on the LCFS.
        theta = np.linspace(0.0, 2.0 * np.pi, 721)[:-1]
        c, s = np.cos(theta), np.sin(theta)
        r = self.boundary.major_radius + self.boundary.minor_radius * np.cos(
            theta + self.boundary._alpha * s)
        r_theta, z_theta, det = self._surface_derivatives(c, s)
        integral = 2.0 * np.pi * np.mean((r_theta**2 + z_theta**2) / (det * r))
        object.__setattr__(self, "_flux_scale", MU0 * self.plasma_current_A / (2.0 * integral))

    @property
    def axis(self) -> tuple[float, float]:
        return self.boundary.major_radius, self.boundary.z0

    @property
    def radial_coordinate(self) -> str:
        return "minor_radius_ratio"

    def rho(self, r: ArrayLike, z: ArrayLike) -> NDArray[np.float64]:
        x, y = self.boundary._normalized_coordinates(r, z)
        alpha = self.boundary._alpha
        inside = _inside_slice(x, y, 1.0, alpha, _EDGE_TOLERANCE)
        labels = np.full(x.shape, np.nan, dtype=float)
        if not np.any(inside):
            return labels

        x, y = x[inside], y[inside]
        if alpha == 0.0:
            labels[inside] = np.minimum(np.hypot(x, y), 1.0)
            return labels

        # The similar surfaces are nested, so their horizontal slices can
        # be inverted independently at all points using a bracketed search.
        lower = np.abs(y).clip(max=1.0)
        upper = np.ones_like(x)
        for _ in range(53):
            mid = (lower + upper) * 0.5
            contained = _inside_slice(x, y, mid, alpha)
            lower = np.where(contained, lower, mid)
            upper = np.where(contained, mid, upper)
        radial = (lower + upper) * 0.5
        labels[inside] = np.where((x == 0.0) & (y == 0.0), 0.0, radial)
        return labels

    def surface(
        self, rho: float, n_points: int = 400
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        label = _validate_rho(rho)
        if label.ndim != 0:
            raise ValueError("Contour sampling requires one radial label")
        if label == 1.0:
            return self.boundary.contour(n_points)
        return self.boundary._surface(float(label), n_points)

    def enclosed_volume(self, rho: ArrayLike) -> NDArray[np.float64]:
        rho = _validate_rho(rho)
        boundary = self.boundary
        a = boundary.minor_radius * rho
        angle = boundary._alpha * _slice_y
        weighted_cos = _slice_weights * np.cos(angle)
        area_term = weighted_cos.sum()
        shift_term = np.dot(weighted_cos, _slice_y * np.sin(angle))
        # Integrate pi * (R_right**2 - R_left**2) over Z.
        volume = (4.0 * np.pi * boundary.elongation * a ** 2
                  * (boundary.major_radius * area_term - a * shift_term))
        return np.asarray(volume)

    def _surface_derivatives(self, c, s):
        boundary = self.boundary
        alpha = boundary._alpha
        shift = alpha * s
        cos_phi = c * np.cos(shift) - s * np.sin(shift)
        sin_phi = s * np.cos(shift) + c * np.sin(shift)
        r_rho = boundary.minor_radius * cos_phi
        z_rho = boundary.elongation * boundary.minor_radius * s
        # These are derivatives with respect to theta divided by rho.
        r_theta = -boundary.minor_radius * sin_phi * (1.0 + alpha * c)
        z_theta = boundary.elongation * boundary.minor_radius * c
        return r_theta, z_theta, r_rho * z_theta - z_rho * r_theta

    def psi(self, r: ArrayLike, z: ArrayLike) -> NDArray[np.float64]:
        return self._flux_scale * (1.0 - self.rho(r, z)**2)

    def field(self, r: ArrayLike, z: ArrayLike) -> tuple[NDArray[np.float64], ...]:
        rho = self.rho(r, z)
        return self.field_at_rho(r, z, rho)

    def field_at_rho(self, r: ArrayLike, z: ArrayLike, rho: ArrayLike):
        """Evaluate the field when the analytical radial label is already known."""
        x, y = self.boundary._normalized_coordinates(r, z)
        safe_rho = np.where(rho == 0.0, 1.0, rho)
        s = np.clip(y / safe_rho, -1.0, 1.0)
        shift = self.boundary._alpha * s
        c = np.clip((x / safe_rho + s * np.sin(shift)) / np.cos(shift), -1.0, 1.0)
        c = np.where(rho == 0.0, 1.0, c)  # Pick a regular poloidal angle at the degenerate axis.
        r_theta, z_theta, det = self._surface_derivatives(c, s)
        radius = np.where(np.isfinite(rho), r, np.nan)
        grad_scale = -2.0 * self._flux_scale * rho / (det * radius)
        return (grad_scale * r_theta, self.toroidal_field_T * self.axis[0] / radius,
                grad_scale * z_theta)
