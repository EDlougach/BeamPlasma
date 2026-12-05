"""Reference collisionless orbit adapter for the version 1 kinetic handoff."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from .kinetic import COLUMNS, WEIGHT_BASIS


def _basis(x):
    r = np.hypot(*x[:2])
    if r <= 0:
        raise ValueError("Orbit reached R=0, outside the cylindrical field domain")
    c, s = x[:2] / r
    return r, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class OrbitField:
    """Bilinear axisymmetric field with nearest valid nodes in the LCFS halo."""

    def __init__(self, field):
        self.r, self.z = (np.asarray(field[key], dtype=float) for key in ("r_m", "z_m"))
        if any(axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
               or np.any(np.diff(axis) <= 0) for axis in (self.r, self.z)) or self.r[0] <= 0:
            raise ValueError("Orbit field requires increasing finite R and Z nodes with R > 0")
        if field["axis_order"] != ["Z", "R"] or field["sample_location"] != "nodes":
            raise ValueError("Orbit field requires nodal [Z,R] arrays")
        mask = np.asarray(field["field_valid"], dtype=bool)
        values = np.stack([np.asarray(field[key], dtype=float)
                           for key in ("B_R_T", "B_phi_T", "B_Z_T")], axis=-1)
        if (values.shape != (len(self.z), len(self.r), 3) or mask.shape != values.shape[:2]
                or not mask.any() or not np.isfinite(values[mask]).all()):
            raise ValueError("Invalid magnetic field grid or mask")
        rr, zz = np.meshgrid(self.r, self.z)
        nodes = np.stack((zz, rr), axis=-1)
        nearest = cKDTree(nodes[mask]).query(nodes[~mask])[1]
        values[~mask] = values[mask][nearest]
        self.interpolate = RegularGridInterpolator((self.z, self.r), values, bounds_error=False, fill_value=None)
        self.max_b = np.max(np.linalg.norm(values, axis=-1))
        if self.max_b <= 0:
            raise ValueError("Orbit adapter requires a nonzero magnetic field")
        self.dr, self.dz = (np.min(np.diff(axis)) * 0.1 for axis in (self.r, self.z))
        edge = np.column_stack((field["lcfs"]["r_m"], field["lcfs"]["z_m"]))
        if len(edge) < 3 or not np.isfinite(edge).all() or np.any(edge[:, 0] <= 0):
            raise ValueError("Orbit field requires a finite LCFS polygon at R > 0")
        if np.array_equal(edge[0], edge[-1]):
            edge = edge[:-1]
        self.edge = edge
        self.segment = np.roll(edge, -1, axis=0) - edge
        self.segment2 = np.sum(self.segment**2, axis=1)
        if np.any(self.segment2 == 0):
            raise ValueError("LCFS contains consecutive duplicate nodes")
        self.bounds = (edge.min(axis=0), edge.max(axis=0))

    def signed_distance(self, x):
        r, z = np.hypot(*x[:2]), x[2]
        offset = np.array([r, z]) - self.edge
        fraction = np.clip(np.sum(offset * self.segment, axis=1) / self.segment2, 0, 1)
        distance = np.min(np.linalg.norm(offset - fraction[:, None] * self.segment, axis=1))
        dz = self.segment[:, 1]
        crossing = (offset[:, 1] >= 0) != (offset[:, 1] >= dz)
        cross = offset[:, 0] * dz - offset[:, 1] * self.segment[:, 0]
        inside = np.count_nonzero(crossing & ((cross < 0) == (dz > 0))) % 2
        return float(distance if inside else -distance)

    def magnetic(self, x):
        r, basis = _basis(x)
        return basis @ self.interpolate([[x[2], r]])[0]

    def guiding_field(self, x):
        r, basis = _basis(x)
        z = x[2]
        b = self.interpolate([[z, r], [z, r + self.dr], [z, r - self.dr],
                              [z + self.dz, r], [z - self.dz, r]])
        magnitude = np.linalg.norm(b, axis=1)
        if np.any(magnitude <= 0):
            raise ValueError("Guiding centre encountered a magnetic null")
        unit = b / magnitude[:, None]
        d_r = (unit[1] - unit[2]) / (2 * self.dr)
        d_z = (unit[3] - unit[4]) / (2 * self.dz)
        grad_b = [(magnitude[1] - magnitude[2]) / (2 * self.dr), 0,
                  (magnitude[3] - magnitude[4]) / (2 * self.dz)]
        curl_unit = [-d_z[1], d_z[0] - d_r[2], d_r[1] + unit[0, 1] / r]
        return magnitude[0], basis @ unit[0], basis @ grad_b, basis @ curl_unit


def integrate_orbit(field, position, velocity, mass, charge, duration, model):
    """Integrate one marker until the observation horizon or first outward LCFS crossing."""
    if model not in ("gc", "fo"):
        raise ValueError("Expected orbit model gc or fo")
    position, velocity = np.asarray(position, dtype=float), np.asarray(velocity, dtype=float)
    speed = np.linalg.norm(velocity)
    magnetic = field.magnetic(position)
    strength = np.linalg.norm(magnetic)
    if (mass <= 0 or charge == 0 or duration <= 0 or speed <= 0 or strength <= 0
            or not np.isfinite([mass, charge, duration, speed, strength]).all()):
        raise ValueError("Invalid orbit duration, particle or magnetic launch state")
    unit = magnetic / strength
    parallel = np.dot(velocity, unit)
    mu = 0.5 * mass * np.dot(velocity - parallel * unit, velocity - parallel * unit) / strength
    if model == "fo":
        initial = np.r_[position, velocity]

        def rhs(_, state):
            return np.r_[state[3:], charge / mass * np.cross(state[3:], field.magnetic(state[:3]))]

        def moments(state):
            b = field.magnetic(state[:3])
            v = state[3:]
            vp = np.dot(v, b) / np.linalg.norm(b)
            return v, mass * vp**2, max(0.0, mass * np.dot(v, v) / 2 - mass * vp**2 / 2)

    else:
        centre = position + mass / (charge * strength) * np.cross(velocity, unit)
        # Match launch energy at the displaced centre to first order while
        # retaining the magnitude of the original parallel pitch there.
        centre_b = np.linalg.norm(field.magnetic(centre))
        if not np.isfinite(centre_b) or centre_b <= 0:
            raise ValueError("Guiding-centre launch has no finite nonzero magnetic field")
        mu *= strength / centre_b
        initial = np.r_[centre, parallel]

        def rhs(_, state):
            b, direction, gradient, curl = field.guiding_field(state[:3])
            star = b * direction + mass * state[3] / charge * curl
            denominator = np.dot(star, direction)
            if abs(denominator) < 1e-6 * b:
                raise ValueError("Guiding-centre B-star denominator is singular")
            drift = (state[3] * star + mu / charge * np.cross(direction, gradient)) / denominator
            return np.r_[drift, -mu / mass * np.dot(star, gradient) / denominator]

        def moments(state):
            return rhs(0, state)[:3], mass * state[3]**2, mu * np.linalg.norm(field.magnetic(state[:3]))

    def energy(state):
        _, p_parallel, p_perpendicular = moments(state)
        return 0.5 * p_parallel + p_perpendicular

    if field.signed_distance(initial[:3]) <= 0:
        return np.array([0.0]), initial[:, None], [], "outside_at_launch", 0.0

    def exit_lcfs(_, state):
        return field.signed_distance(state[:3])

    exit_lcfs.direction = -1
    exit_lcfs.terminal = True
    # Limit travel across the interpolated field and resolve gyrophase for FO.
    grid_step = min(field.dr, field.dz) * 5 / speed
    gyro_step = 0.25 * mass / (abs(charge) * field.max_b) if model == "fo" else np.inf
    sol = solve_ivp(rhs, (0, duration), initial, events=exit_lcfs, rtol=2e-7, atol=1e-9,
                    max_step=min(grid_step, gyro_step), dense_output=True)
    if not sol.success:
        raise ValueError(sol.message)
    mid = sol.sol((sol.t[:-1] + sol.t[1:]) / 2).T
    samples = [(state[:3], *moments(state)) for state in mid]
    initial_energy = energy(initial)
    # FO energy does not require the magnetic interpolation for its invariant.
    energies = ([0.5 * mass * np.dot(v, v) for v in sol.y[3:].T] if model == "fo"
                else [0.5 * mass * state[3]**2 + mu * np.linalg.norm(field.magnetic(state[:3]))
                      for state in sol.y.T])
    error = float(np.max(np.abs(np.asarray(energies) / initial_energy - 1)))
    return sol.t, sol.y, samples, "lcfs_crossing" if sol.status == 1 else "survived_horizon", error


def evaluate_handoff(feedback, *, model, duration_s, bins=32):
    """Return weighted losses and volume-averaged LCFS orbit residence moments."""
    if (model not in ("gc", "fo") or not np.isfinite(duration_s) or duration_s <= 0
            or type(bins) is not int or not 2 <= bins <= 256):
        raise ValueError("Require gc or fo, positive finite duration, and 2–256 bins")
    births = feedback["kinetic_handoff"]
    if (births.get("format") != "beamplasma-kinetic-births" or births.get("schema_version") != 1
            or births.get("columns") != list(COLUMNS) or births.get("weight_basis") != WEIGHT_BASIS):
        raise ValueError("Unsupported kinetic birth format")
    field = OrbitField(feedback["field"])
    lower, upper = field.bounds
    r, z = (np.linspace(lo, hi, bins + 1) for lo, hi in zip(lower, upper))
    volume = np.pi * np.outer(np.diff(z), np.diff(r**2))
    names = ("density_m3", "pressure_parallel_Pa", "pressure_perpendicular_Pa", "j_phi_A_m2")
    maps = np.zeros((len(names), bins, bins))
    components = []
    for component in births["components"]:
        mass, charge = component["mass_kg"], component["charge_C"]
        losses = dict.fromkeys(("outside_at_launch", "lcfs_crossing", "survived_horizon"), 0.0)
        residence = max_error = 0.0
        outcomes = []
        for radius, phi, height, vr, vt, vz, _, weight in component["markers"]:
            c, s = np.cos(phi), np.sin(phi)
            position = [radius * c, radius * s, height]
            velocity = [vr * c - vt * s, vr * s + vt * c, vz]
            if not np.isfinite([*position, *velocity, weight]).all() or weight <= 0:
                raise ValueError("Marker phase space and positive birth rate must be finite")
            if not np.isclose(0.5 * mass * np.dot(velocity, velocity), component["energy_J"],
                              rtol=1e-8, atol=0):
                raise ValueError("Marker velocity is inconsistent with its component energy")
            time, states, samples, event, error = integrate_orbit(
                field, position, velocity, mass, charge, duration_s, model)
            losses[event] += weight
            residence += weight * time[-1]
            max_error = max(max_error, error)
            end_x, end_y, end_z = states[:3, -1]
            outcomes.append([event, float(time[-1]), float(np.hypot(end_x, end_y)),
                             float(np.arctan2(end_y, end_x)), float(end_z)])
            for dt, (x, v, p_parallel, p_perpendicular) in zip(np.diff(time), samples):
                radius, basis = _basis(x)
                i = np.clip(np.searchsorted(r, radius, side="right") - 1, 0, bins - 1)
                j = np.clip(np.searchsorted(z, x[2], side="right") - 1, 0, bins - 1)
                maps[:, j, i] += weight * dt * np.array(
                    [1, p_parallel, p_perpendicular, charge * np.dot(v, basis[:, 1])])
        expected = component["raw_birth_rate_s"]
        if not np.isclose(sum(losses.values()), expected, rtol=1e-10, atol=1e-12):
            raise ValueError("Component marker rates do not close against the raw birth ledger")
        components.append({"component_id": component["component_id"], "species": component["species"],
                           "marker_count": len(component["markers"]), "raw_birth_rate_s": expected,
                           "event_rate_s": losses, "lost_power_W": component["energy_J"] * (
                               losses["outside_at_launch"] + losses["lcfs_crossing"]),
                           "residence_particles": float(residence), "max_relative_energy_error": max_error,
                           "marker_outcomes": outcomes})
    return {"format": "beamplasma-orbit-result", "schema_version": 1, "model": model,
            "duration_s": duration_s, "components": components,
            "outcome_columns": ["event", "elapsed_s", "R_m", "phi_rad", "Z_m"],
            "field_interpolation": "bilinear B with nearest valid nodes for the LCFS halo",
            "boundary": "first outward LCFS crossing of the particle (fo) or guiding centre (gc)",
            "current": "signed toroidal fast-ion current; GC excludes magnetization",
            "moment_grid": {"axis_order": ["Z", "R"], "sample_location": "cell_average",
                            "r_edges_m": r.tolist(), "z_edges_m": z.tolist(), "volume_m3": volume.tolist(),
                            **{name: (values / volume).tolist() for name, values in zip(names, maps)}}}
