"""Read the G-EQDSK records needed by the imported equilibrium provider."""

import math
from pathlib import Path

import numpy as np

from .grid import GridData, GridEquilibrium, PolygonBoundary


_FLUX_SCALES = (1.0, -1.0, 1.0 / (2.0 * math.pi), -1.0 / (2.0 * math.pi))


def _dimensions(header):
    tail = header[48:].rstrip()
    candidates = []
    if len(tail) in (8, 12):
        candidates.append([tail[i:i + 4] for i in range(len(tail) - 8, len(tail), 4)])
    candidates.append(tail.split()[-2:])
    for pair in candidates:
        try:
            nr, nz = map(int, pair)
        except ValueError:
            continue
        if 4 <= nr <= 2048 and 4 <= nz <= 2048:
            return nr, nz
    raise ValueError("Invalid G-EQDSK grid dimensions (expected 4–2048 per axis)")


def _records(stream, count):
    values = np.empty(count)
    offset = 0
    while offset < count:
        line = stream.readline(4096)
        if not line:
            raise ValueError("Truncated G-EQDSK numeric records")
        line = line.rstrip("\r\n").replace("D", "E").replace("d", "e")
        if not line.strip():
            continue
        try:
            numbers = [float(line[i:i + 16]) for i in range(0, len(line), 16)]
        except ValueError:
            try:
                numbers = [float(item) for item in line.split()]
            except ValueError as exc:
                raise ValueError("Invalid G-EQDSK numeric record") from exc
        end = offset + len(numbers)
        if end > count:
            raise ValueError("Unexpected extra fields in G-EQDSK numeric record")
        values[offset:end] = numbers
        offset = end
    if not np.isfinite(values).all():
        raise ValueError("G-EQDSK numeric records must be finite")
    return values


def _boundary_counts(line):
    try:
        if len(line.rstrip()) <= 10:
            sizes = int(line[:5]), int(line[5:10])
        else:
            sizes = tuple(map(int, line.split()))
        boundary_count, limiter_count = sizes
    except ValueError:
        try:
            boundary_count, limiter_count = map(int, line.split())
        except ValueError as exc:
            raise ValueError("Invalid or missing G-EQDSK boundary and limiter counts") from exc
    if not (3 <= boundary_count <= 4096 and 0 <= limiter_count <= 8192):
        raise ValueError("G-EQDSK requires an explicit LCFS with 3–4096 points")
    return boundary_count, limiter_count


class GEQDSKEquilibrium(GridEquilibrium):
    """Imported LCFS, flux grid and signed F profile from a G-EQDSK file."""

    @classmethod
    def from_file(cls, path, *, flux_scale=1.0):
        """Convert source R–Z flux to signed Wb/rad with B_Z = psi_R / R."""
        if flux_scale not in _FLUX_SCALES:
            raise ValueError("Flux scale must be ±1 (Wb/rad) or ±1/(2π) (Wb)")
        path = Path(path)
        if path.stat().st_size > 96 * 1024**2:
            raise ValueError("G-EQDSK file exceeds 96 MiB")
        with path.open(encoding="ascii") as stream:
            nr, nz = _dimensions(stream.readline(4096))
            values = _records(stream, 20 + nr * (5 + nz))
            n_edge, n_limiter = _boundary_counts(stream.readline(4096))
            geometry = _records(stream, 2 * (n_edge + n_limiter)).reshape(-1, 2)

        width, height, _, r_left, z_mid = values[:5]
        r_axis, z_axis, psi_axis, psi_edge, _ = values[5:10]
        if min(width, height, r_left) <= 0.0:
            raise ValueError("G-EQDSK grid dimensions and inner radius must be positive")
        r = np.linspace(r_left, r_left + width, nr)
        z = np.linspace(z_mid - height / 2.0, z_mid + height / 2.0, nz)
        flux = values[20 + 4 * nr:20 + nr * (4 + nz)].reshape(nz, nr)
        data = GridData(r, z, flux * flux_scale, (r_axis, z_axis),
                        psi_axis * flux_scale, psi_edge * flux_scale, values[20:20 + nr])
        result = cls(PolygonBoundary(*geometry[:n_edge].T), data)
        result.plasma_current_A = float(values[10])
        result.limiter = geometry[n_edge:]
        result.q_profile = values[20 + nr * (4 + nz):].copy()
        if result.axis_flux_residual > 0.05 or result.edge_max_residual > 0.15:
            raise ValueError("G-EQDSK axis or LCFS flux is inconsistent with its flux grid")
        return result
