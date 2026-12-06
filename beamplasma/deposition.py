"""Weighted neutral attenuation and conservative births in equilibrium shells."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ray:
    tangent_r: float
    tangent_z: float
    tilt_deg: float
    toroidal_direction: int

    def position(self, distance):
        angle = np.deg2rad(self.tilt_deg)
        horizontal = distance * np.cos(angle)
        return np.hypot(self.tangent_r, horizontal), self.tangent_z + distance * np.sin(angle)

    def direction(self, distance, radius):
        angle = np.deg2rad(self.tilt_deg)
        cos = np.cos(angle)
        return (distance * cos**2 / radius, self.toroidal_direction * self.tangent_r * cos / radius,
                np.full_like(radius, np.sin(angle)))


def _quadratic_roots(a, b, c):
    scale = np.maximum(1.0, np.maximum(abs(a), abs(b)))
    linear = abs(a) <= 16 * np.finfo(float).eps * scale
    discriminant = b**2 - 4.0 * a * c
    q = -0.5 * (b + np.copysign(np.sqrt(np.maximum(discriminant, 0.0)), b))
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(linear, -c / b, q / a)
        second = np.where(linear | (q == 0.0), np.nan, c / q)
    return np.where(linear | (discriminant >= 0.0), first, np.nan), np.where(discriminant >= 0.0, second, np.nan)


class FluxTrace:
    """Trace straight 3D rays through an axisymmetric sampled boundary."""

    def __init__(self, equilibrium, edges, *, contour_points=1201, samples_per_minor_radius=64):
        edges = np.array(edges, dtype=float, copy=True)
        if (edges.ndim != 1 or len(edges) < 2 or edges[0] != 0.0 or edges[-1] != 1.0
                or not np.all(np.diff(edges) > 0) or samples_per_minor_radius < 1):
            raise ValueError("Tracing requires increasing shell edges from 0 to 1 and positive resolution")
        r, z = equilibrium.boundary.contour(contour_points)
        self._r0, self._r1 = r[:-1], r[1:]
        self._z0, self._z1 = z[:-1], z[1:]
        self._equilibrium = equilibrium
        self.edges = edges
        self.edges.setflags(write=False)
        r_min, r_max, _, _ = equilibrium.boundary.bounds
        self._radial_scale = (r_max - r_min) / 2.0
        self._step = self._radial_scale / samples_per_minor_radius
        self.shell_volume_m3 = np.diff(equilibrium.enclosed_volume(edges))
        if not np.all(np.isfinite(self.shell_volume_m3) & (self.shell_volume_m3 > 0)):
            raise ValueError("Equilibrium must have positive volumes for all traced shells")

    def intervals(self, ray, centrepost_radius=0.0):
        """Return ordered plasma intervals along the ray and its post intercept distance."""
        if (not np.all(np.isfinite((ray.tangent_r, ray.tangent_z, ray.tilt_deg, centrepost_radius)))
                or abs(ray.tilt_deg) >= 90.0
                or abs(ray.toroidal_direction) != 1 or centrepost_radius < 0.0):
            raise ValueError("Invalid ray or centre-post geometry")
        boundary = self._equilibrium.boundary
        _, r_max, z_min, z_max = boundary.bounds
        cos = np.cos(np.deg2rad(ray.tilt_deg))
        sin = np.sin(np.deg2rad(ray.tilt_deg))
        post = None
        if abs(ray.tangent_r) < centrepost_radius:
            post = -np.sqrt(centrepost_radius**2 - ray.tangent_r**2) / cos
        if abs(ray.tangent_r) >= r_max:
            return [], post
        outer = np.sqrt(r_max**2 - ray.tangent_r**2) / cos
        dz = self._z1 - self._z0
        if abs(sin) < 1e-12:
            if not z_min < ray.tangent_z < z_max:
                return [], post
            crosses = (self._z0 > ray.tangent_z) != (self._z1 > ray.tangent_z)
            radii = (self._r0[crosses] + (self._r1[crosses] - self._r0[crosses])
                     * (ray.tangent_z - self._z0[crosses]) / dz[crosses])
            root = np.sqrt(np.maximum(radii**2 - ray.tangent_r**2, 0.0)) / cos
            roots = np.r_[-root, root]
        else:
            regular = abs(dz) > 16.0 * np.finfo(float).eps * self._radial_scale
            slope = (self._r1[regular] - self._r0[regular]) / dz[regular]
            intercept = self._r0[regular] + slope * (ray.tangent_z - self._z0[regular])
            rate = slope * sin
            roots = np.array(_quadratic_roots(cos**2 - rate**2, -2.0 * intercept * rate,
                                              ray.tangent_r**2 - intercept**2))
            zz = ray.tangent_z + sin * roots
            lo = np.minimum(self._z0[regular], self._z1[regular])
            hi = np.maximum(self._z0[regular], self._z1[regular])
            atol = 2e-12 * self._radial_scale
            valid = (lo - atol <= zz) & (zz <= hi + atol) & (intercept + rate * roots >= 0.0)
            flat_distances = (self._z0[~regular] - ray.tangent_z) / sin
            flat_r, _ = ray.position(flat_distances)
            flat_valid = ((flat_r >= np.minimum(self._r0[~regular], self._r1[~regular]) - atol)
                          & (flat_r <= np.maximum(self._r0[~regular], self._r1[~regular]) + atol))
            roots = np.r_[roots[valid], flat_distances[flat_valid]]
        limit = min(outer, post) if post is not None else outer
        if limit <= -outer:
            return [], post
        cuts = np.sort(np.r_[-outer, roots[(roots > -outer) & (roots < limit)], limit])
        # Drop duplicate roots at shared polygon corners.
        cuts = cuts[np.r_[True, np.diff(cuts) > 1e-11 * self._radial_scale]]
        plasma = boundary.contains(*ray.position((cuts[1:] + cuts[:-1]) * 0.5))
        return list(zip(cuts[:-1][plasma], cuts[1:][plasma])), post

    def sample(self, rays, centrepost_radius=0.0, *, current_relative_sign=1, fixed_step=False, step_m=None):
        """Trace weighted rays once for reuse across energy components."""
        step = self._step if step_m is None else step_m
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Birth step must be positive and finite")
        tracks = []
        weight_sum = 0.0
        for ray, weight in rays:
            if not np.isfinite(weight) or weight < 0.0:
                raise ValueError("Ray weights must be finite and nonnegative")
            weight_sum += weight
            if weight == 0.0:
                continue
            intervals, post = self.intervals(ray, centrepost_radius)
            if fixed_step:
                grids = [np.r_[np.arange(start, end, step), end] for start, end in intervals]
            else:
                grids = [np.linspace(start, end, max(1, int(np.ceil((end - start) / step))) + 1)
                         for start, end in intervals]
            ds = np.concatenate([np.diff(grid) for grid in grids]) if grids else np.empty(0)
            distance = (np.concatenate([(grid[1:] + grid[:-1]) * 0.5 for grid in grids])
                        if grids else np.empty(0))
            tracks.append((ray, float(weight), tuple(intervals), post, ds, distance))
        if not np.isclose(weight_sum, 1.0, atol=1e-12, rtol=0.0):
            raise ValueError("Ray weights must sum to one")

        # Evaluate labels and pitch in one vectorized pass for the entire beamline.
        positions = [ray.position(s) for ray, _, _, _, _, s in tracks]
        radius, height = (np.concatenate(coordinates) for coordinates in zip(*positions))
        rho = self._equilibrium.rho(radius, height)
        field = getattr(self._equilibrium, "field_at_rho", None)
        magnetic = (field(radius, height, rho) if field else self._equilibrium.field(radius, height))
        velocity = np.concatenate([
            np.asarray(ray.direction(distance, pos[0]))
            for (ray, _, _, _, _, distance), pos in zip(tracks, positions)
        ], axis=1)
        magnitude = np.linalg.norm(magnetic, axis=0)
        xi = np.divide(current_relative_sign * np.sum(velocity * magnetic, axis=0), magnitude,
                       out=np.full(rho.shape, np.nan), where=magnitude > 0.0)
        xi = np.clip(xi, -1.0, 1.0)
        result = []
        offset = 0
        for ray, weight, intervals, post, ds, distance in tracks:
            index = slice(offset, offset + len(ds))
            result.append(RaySamples(ray, weight, intervals, post, ds, rho[index], xi[index], distance))
            offset = index.stop
        return result

    def deposit(self, tracks, power_w, energy_j, attenuation, *, prompt_loss=None, attenuation_rz=None, retain_births=False):
        """Apply local attenuation [1/m] and optional per-birth prompt loss."""
        if not np.isfinite(power_w) or power_w < 0.0 or not np.isfinite(energy_j) or energy_j <= 0.0:
            raise ValueError("Neutral beam requires nonnegative power and positive energy")
        bins = len(self.edges) - 1
        absorbed = np.zeros(bins)
        raw = np.zeros(bins)
        markers = []
        retained = []
        pitch_weight = np.zeros(bins)
        pitch_power = np.zeros(bins)
        transmitted = intercepted = lost_power = 0.0
        for track in tracks:
            launched = power_w * track.weight
            plasma = np.isfinite(track.rho)
            rho = track.rho[plasma]
            if attenuation_rz is None:
                rate = attenuation(rho)
            else:
                rate = attenuation_rz(*track.ray.position(track.distance[plasma]))
            coefficient = np.broadcast_to(np.asarray(rate, dtype=float), rho.shape)
            dtau = coefficient * track.ds[plasma]
            if not np.all(np.isfinite(dtau) & (dtau >= 0.0)):
                raise ValueError("Neutral attenuation must be finite and nonnegative")
            tau = np.r_[0.0, np.cumsum(dtau)]
            births = launched * np.exp(-tau[:-1]) * -np.expm1(-dtau)
            shell = np.minimum(np.searchsorted(self.edges, rho, side="right") - 1, bins - 1)
            raw += np.bincount(shell, weights=births, minlength=bins)
            xi = track.pitch[plasma]
            active = births > 0 if retain_births else None
            if retain_births and np.any(active):
                distance = track.distance[plasma][active]
                r, z = track.ray.position(distance)
                direction = np.asarray(track.ray.direction(distance, r)).T
                # Choose a common toroidal origin by axisymmetry and keep the
                # actual cylindrical beam direction, including vertical tilt.
                markers.append(np.column_stack((r, z, direction, births[active] / energy_j)))
            if prompt_loss is not None and births.size:
                r, z = track.ray.position(track.distance[plasma])
                probability = np.clip(prompt_loss(rho, r, z, xi), 0.0, 1.0)
                lost_power += float(np.dot(births, probability))
                births = births * (1.0 - probability)
            if retain_births and np.any(active):
                retained.append(births[active] / energy_j)
            absorbed += np.bincount(shell, weights=births, minlength=bins)
            known = np.isfinite(xi)
            pitch_weight += np.bincount(shell[known], weights=births[known], minlength=bins)
            pitch_power += np.bincount(shell[known], weights=births[known] * xi[known], minlength=bins)
            remaining = launched * np.exp(-tau[-1])
            if track.post is None:
                transmitted += remaining
            else:
                intercepted += remaining
        averaged_pitch = np.divide(pitch_power, pitch_weight, out=np.full(bins, np.nan),
                                   where=pitch_weight > 0.0)
        return ComponentDeposition(power_w, float(transmitted), float(intercepted), absorbed,
                                   absorbed / energy_j / self.shell_volume_m3, averaged_pitch, lost_power, raw,
                                   np.concatenate(markers) if markers else None,
                                   np.concatenate(retained) if retained else None)


@dataclass(frozen=True)
class RaySamples:
    ray: Ray
    weight: float
    intervals: tuple
    post: float | None
    ds: np.ndarray
    rho: np.ndarray
    pitch: np.ndarray
    distance: np.ndarray


@dataclass(frozen=True)
class ComponentDeposition:
    injected_w: float
    transmitted_w: float
    intercepted_w: float
    absorbed_w: np.ndarray
    birth_rate_m3_s: np.ndarray
    pitch: np.ndarray
    prompt_lost_w: float = 0.0
    raw_absorbed_w: np.ndarray | None = None
    birth_markers: np.ndarray | None = None
    retained_birth_rates: np.ndarray | None = None

    @property
    def captured_w(self):
        return float(self.absorbed_w.sum()) + self.prompt_lost_w
