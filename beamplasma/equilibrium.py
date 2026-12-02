"""Geometry interface shared by axisymmetric equilibrium providers."""

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

MU0 = 4.0e-7 * np.pi


def field_line_safety_factor(r, z, field, current):
    """Estimate q with the sign of B_phi relative to the toroidal current."""
    br, bt, bz = field
    bp = np.hypot(br, bz)
    if current == 0.0 or not np.all(np.isfinite(bp) & (bp > 0.0)):
        return np.nan
    integrand = bt / (r * bp)
    length = np.hypot(np.diff(r), np.diff(z))
    return float(np.sign(current) * np.dot(0.5 * (integrand[1:] + integrand[:-1]), length)
                 / (2.0 * np.pi))


class Boundary(Protocol):
    """Last closed flux surface in cylindrical R–Z coordinates in metres."""

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (R_min, R_max, Z_min, Z_max)."""
        ...

    def contour(self, n_points: int = 400) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Sample ordered R and Z arrays with the closing point included."""
        ...

    def contains(self, r: ArrayLike, z: ArrayLike) -> NDArray[np.bool_]:
        """Test broadcast R and Z arrays, including the edge."""
        ...


class Equilibrium(Protocol):
    """Axis, boundary and geometric radial coordinate for flux surfaces."""

    @property
    def boundary(self) -> Boundary:
        """Return the authoritative last closed flux surface."""
        ...

    @property
    def axis(self) -> tuple[float, float]:
        """Return the magnetic axis coordinates (R, Z) in metres."""
        ...

    @property
    def radial_coordinate(self) -> str:
        """Identify the definition of the provider's radial label."""
        ...

    def rho(self, r: ArrayLike, z: ArrayLike) -> NDArray[np.float64]:
        """Return the provider's radial label, with NaN outside its boundary."""
        ...

    def surface(
        self, rho: float, n_points: int = 400
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Sample a closed contour at a label in [0, 1]."""
        ...

    def enclosed_volume(self, rho: ArrayLike) -> NDArray[np.float64]:
        """Return the enclosed toroidal volume in cubic metres for labels in [0, 1]."""
        ...

    def psi(self, r: ArrayLike, z: ArrayLike) -> NDArray[np.float64]:
        """Return signed poloidal flux in Wb/rad. Outside the LCFS return NaN."""
        ...

    def field(self, r: ArrayLike, z: ArrayLike) -> tuple[NDArray[np.float64], ...]:
        """Return signed (B_R, B_phi, B_Z) in tesla. Outside the LCFS return NaN."""
        ...
