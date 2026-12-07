"""Deterministic fixed-surface beam-ion transport on a solved equilibrium."""

from collections import Counter
from importlib.metadata import version
from time import monotonic

import numpy as np
from hotjass import physics
from hotjass.core import HotJassModel

from .miller import MillerEquilibrium
from .operating_point import EquilibriumModel, _BeamSource

KEV_J = 1000 * physics.E_CHARGE


def _index(edges, values):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def _path(equilibrium, r_birth, z_birth, direction, nodes=256):
    """Return one closed transit or bounce in poloidal projection."""
    field0 = np.asarray(equilibrium.field(r_birth, z_birth))
    b0 = np.linalg.norm(field0)
    pitch0 = np.clip(direction @ field0 / b0, -1, 1)
    sense = 1 if pitch0 >= 0 else -1
    rho = float(equilibrium.rho(r_birth, z_birth))
    if rho <= 1e-8:
        return np.array([[r_birth, z_birth, pitch0, field0[1] / b0, 1.0]]), "axis"
    r, z = equilibrium.surface(rho, nodes + 1)
    contour = np.unique(np.column_stack((r[:-1], z[:-1])), axis=0, return_index=True)[1]
    points = np.column_stack((r[:-1], z[:-1]))[np.sort(contour)]
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack((points, points[0])), axis=0), axis=1))]
    closed = np.vstack((points, points[0]))
    arc = np.linspace(0, lengths[-1], nodes, endpoint=False)
    points = np.column_stack([np.interp(arc, lengths, axis) for axis in closed.T])
    start = np.argmin(np.sum((points - [r_birth, z_birth]) ** 2, axis=1))
    points = np.roll(points, -start, axis=0)
    points[0] = r_birth, z_birth
    fields = np.asarray(equilibrium.field_at_rho(*points.T, np.full(nodes, rho))).T
    fields[0] = field0
    b = np.linalg.norm(fields, axis=1)
    bp = np.linalg.norm(fields[:, [0, 2]], axis=1)
    if np.any(~np.isfinite(b) | (bp <= 0)):
        raise ValueError("Field-line tracking requires finite B and nonzero poloidal field")
    along = np.dot(points[1] - points[-1], field0[[0, 2]])
    handedness = sense if along >= 0 else -sense
    g = 1 - (1 - pitch0**2) * b / b0
    g[0] = pitch0**2

    def arm(step, sign):
        rows = []
        for n in range(nodes):
            i, j = (n * step) % nodes, ((n + 1) * step) % nodes
            end = 1.0 if g[j] >= 0 else g[i] / (g[i] - g[j])
            if end > 0:
                midpoint = end / 2
                position = points[i] + midpoint * (points[j] - points[i])
                b_mid = b[i] + midpoint * (b[j] - b[i])
                bp_mid = bp[i] + midpoint * (bp[j] - bp[i])
                fraction = max(g[i] + midpoint * (g[j] - g[i]), 0)
                denominator = np.sqrt(max(g[i], 0)) + np.sqrt(max(g[j], 0))
                distance = np.linalg.norm(points[j] - points[i]) * end
                # Integrate 1/sqrt(g) on the linearly interpolated segment.
                if denominator > 0 and distance > 0:
                    metric = 2 * distance * b_mid / (bp_mid * denominator)
                    bphi = fields[i, 1] + midpoint * (fields[j, 1] - fields[i, 1])
                    rows.append([*position, sign * np.sqrt(fraction), bphi / b_mid, metric])
            if g[j] < 0:
                return np.asarray(rows).reshape(-1, 5), False
        return np.asarray(rows).reshape(-1, 5), True

    forward, passing = arm(handedness, sense)
    if passing and len(forward):
        return forward, "passing"
    backward, _ = arm(-handedness, -sense)

    def reflected(path):
        result = path[::-1].copy()
        result[:, 2] *= -1
        return result

    path = np.concatenate((forward, reflected(forward), backward, reflected(backward)))
    if not len(path):
        raise ValueError("Mirror interval is unresolved on the field-line grid")
    return path, "trapped"



_ORBITS_PER_CLASS = 4
_ORBIT_POINTS = 512


def _gc_projection(samples, birth, axis):
    """Classify an observed poloidal transit or mirror bounce within the GC horizon."""
    positions = np.asarray([sample[:2] for sample in samples]).reshape(-1, 2)
    if len(positions) < 2:
        return None, positions
    pitch = np.asarray([sample[4] for sample in samples])
    # Ignore near-zero pitch when detecting a reversal at a mirror point.
    resolved = np.flatnonzero(abs(pitch) >= .01)
    reversals = resolved[1:][np.diff(np.signbit(pitch[resolved]))]
    if reversals.size:
        end = reversals[1] + 1 if reversals.size > 1 else len(positions)
        return "trapped", np.vstack((birth, positions[:end]))
    points = np.vstack((birth, positions))
    r, z = (points - axis).T
    angle = np.unwrap(np.arctan2(z, r))
    transit = np.flatnonzero(abs(angle - angle[0]) >= 2 * np.pi)
    if transit.size:
        return "passing", points[:transit[0] + 1]
    return None, points

def phase_measure(edges, phase, distance):
    """Allocate poloidal transit distance to cells, skipping complete cycles."""
    length = edges[-1]
    cycles, tail = divmod(distance, length)
    result = cycles * np.diff(edges)
    end = phase + tail
    for low, high in ((phase, min(end, length)), (0, max(0, end - length))):
        result += np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))
    return result, end % length


def drag_bins(energy, cutoff, ne, te, species, bins=48):
    """Integrate the reduced Coulomb law exactly in E**(3/2) for each bin."""
    if energy <= cutoff:
        return np.empty((0, 4))
    ec = max(physics.critical_energy_keV(te, species), 1e-6)
    tau = physics.slowing_down_time(ne, te, species)
    edges = np.geomspace(energy, max(cutoff, 1e-6), bins + 1)
    top, bottom = edges[:-1], edges[1:]
    mid = (top + bottom) / 2
    dt = tau / 3 * np.log1p(((top / ec)**1.5 - (bottom / ec)**1.5) / (1 + (bottom / ec)**1.5))
    ion = 1 / (1 + (mid / ec)**1.5)
    return np.column_stack((mid, dt, (top - bottom) * (1 - ion), (top - bottom) * ion))


def _reaction_rates(plasma, spec, energy, fuel, speed):
    target = fuel * (plasma.tritium_fraction if spec.species == "D" else plasma.deuterium_fraction)
    dt_rate = dd_rate = 0.0
    if spec.species in ("D", "T") and target > 0:
        dt_rate = target * physics.bosch_hale_dt_cross_section(
            energy, cm_energy=plasma.cm_energy_correction) * speed
    if spec.species == "D":
        dd_rate = fuel * plasma.deuterium_fraction * physics.bosch_hale_dd_cross_section(
            energy, cm_energy=plasma.cm_energy_correction) * speed
    return dt_rate, dd_rate


GC_TRACKING_METHODS = ("direct_gc", "hybrid_gc")


def track_beam(plasma, beam, provider, background, capture_fractions=None, *, checkpoint, publish,
               ray_count=None, step_m=None, drift_horizon_s=None, drift_horizon_fraction=None, equilibrium=None,
               hybrid_gc=False):
    """Track a beamline. A fractional GC horizon scales the birth-local time to Ti."""
    if hybrid_gc and drift_horizon_fraction is None and drift_horizon_s is None:
        raise ValueError("Hybrid GC requires a drift horizon")
    if ray_count is not None and (type(ray_count) is not int or not 1 <= ray_count <= 1000):
        raise ValueError("Ray count must be an integer from 1 to 1000")
    if drift_horizon_s is not None and (not np.isfinite(drift_horizon_s) or drift_horizon_s <= 0):
        raise ValueError("GC horizon must be positive and finite")
    if drift_horizon_fraction is not None:
        if not np.isfinite(drift_horizon_fraction) or not 0 <= drift_horizon_fraction <= 1:
            raise ValueError("GC horizon fraction must be between 0 and 1")
        if drift_horizon_s is not None:
            raise ValueError("Specify only one GC horizon")
    model = EquilibriumModel(HotJassModel(plasma, [beam]), provider, equilibrium=equilibrium)
    op_rho, ne, te, ti, fuel = (np.asarray(x) for x in background)
    density = float(ne[0])
    config = model._tokamak_config()
    source = _BeamSource(model, config, model._beam_specs(), density,
                         lambda r: np.interp(r, op_rho, ne), retain_births=True, fixed_step=True,
                         ray_count=ray_count, step_m=step_m)
    orbit_field = radial_lookup = None
    gc_tracking = None
    averaged_markers = averaged_cycles = 0
    fallback_reasons = Counter()
    radial_edges = np.linspace(0, 1, 41)
    if drift_horizon_fraction is not None or drift_horizon_s is not None:
        from .feedback import _field_grid
        from .orbits import OrbitField
        from .track_averaging import OrbitAverager
        from .track_drifts import DEFAULT_ATOL, DEFAULT_MAX_STEP_SCALE, DEFAULT_RTOL, VolumeRadiusLookup

        field_grid = _field_grid(model)
        orbit_field = OrbitField(field_grid)
        if drift_horizon_fraction != 0 and isinstance(model.equilibrium, MillerEquilibrium):
            radial_lookup = VolumeRadiusLookup(field_grid, model, radial_edges)
        settings = dict(beamplasma_version=version("beamplasma"), rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL,
                        max_step_scale=DEFAULT_MAX_STEP_SCALE, ray_count=ray_count,
                        birth_step_m=None if step_m is None else float(step_m),
                        radial_lookup="screened_miller" if radial_lookup is not None else "exact")
        if hybrid_gc:
            settings.update(max_cycles_per_block=OrbitAverager.MAX_CYCLES_PER_BLOCK,
                            max_energy_change_fraction=OrbitAverager.MAX_ENERGY_CHANGE_FRACTION)
        gc_tracking = dict(method="hybrid_gc" if hybrid_gc else "direct_gc", settings=settings)
    boundary = model.equilibrium.boundary
    r0, r1, z0, z1 = boundary.bounds
    r_edges, z_edges = np.linspace(r0, r1, 49), np.linspace(z0, z1, 49)
    volume = np.pi * np.outer(np.diff(z_edges), np.diff(r_edges**2))
    shell_volume = model.plasma_volume() * np.diff(radial_edges**2)
    energy_edges = np.linspace(0, beam.beam_energy_keV, 57)
    pitch_edges = np.linspace(-1, 1, 49)
    edge_r, edge_z = boundary.contour()
    grid = dict(r_edges=r_edges, z_edges=z_edges, volume=volume, radial_edges=radial_edges,
                shell_volume=shell_volume, energy_edges=energy_edges, pitch_edges=pitch_edges,
                lcfs=(edge_r, edge_z), axis=model.equilibrium.axis)
    fields = {key: np.zeros_like(volume) for key in
              ("raw_birth", "retained_birth", "density", "p_parallel", "p_perp", "electron_heat",
               "ion_heat", "thermalization", "j_phi", "fusion", "torque")}
    radial = np.zeros((2, len(shell_volume)))
    radial_heat = np.zeros_like(radial)
    moments = np.zeros((3, len(shell_volume)))
    streaming = np.zeros((2, len(shell_volume)))
    orbits = {"passing": [], "trapped": []}

    def store_orbit(kind, points, index, spec):
        if kind not in orbits or len(orbits[kind]) >= _ORBITS_PER_CLASS:
            return
        if len(points) > _ORBIT_POINTS:
            points = points[np.linspace(0, len(points) - 1, _ORBIT_POINTS, dtype=int)]
        orbits[kind].append(dict(rz_m=points, marker=index + 1, energy_keV=spec.Eb_keV))

    phase_space = np.zeros((len(energy_edges) - 1, len(pitch_edges) - 1))
    markers, component, rates = [], [], []
    for index, (spec, trace) in enumerate(source.components):
        fraction = source.fractions(index)[0] if capture_fractions is None else capture_fractions[index]
        if trace.birth_markers is None:
            if spec.P_NB_W * fraction > 0:
                raise ValueError(f"Energy component {index + 1} has solved capture but no fixed-step births")
            continue
        scale = spec.P_NB_W * fraction / trace.captured_w
        markers.extend(trace.birth_markers[:, :5])
        component.extend([index] * len(trace.birth_markers))
        rates.extend(zip(trace.birth_markers[:, -1] * scale, trace.retained_birth_rates * scale))
    markers = np.asarray(markers).reshape(-1, 5)
    rates = np.asarray(rates).reshape(-1, 2)
    outcomes = np.full(len(markers), "pending", dtype="U9")
    excursions = np.zeros(len(markers))
    specs = model._beam_specs()
    ledger = dict(retained_W=0.0, electron_W=0.0, ion_W=0.0, thermalization_W=0.0,
                  unresolved_W=0.0, lcfs_W=0.0, horizon_W=0.0, dt_reactions_s=0.0, dd_reactions_s=0.0)
    for n, (marker, weights) in enumerate(zip(markers, rates)):
        r, z = marker[:2]
        rho = float(model.volume_radius(model.equilibrium.rho(r, z)))
        row, col = _index(z_edges, z), _index(r_edges, r)
        for channel, weight in zip(("raw_birth", "retained_birth"), weights):
            fields[channel][row, col] += weight
        radial[:, _index(radial_edges, rho)] += weights

    def snapshot(active_orbit=None):
        tracking = gc_tracking
        if hybrid_gc:
            tracking = dict(gc_tracking, averaged_markers=averaged_markers, averaged_cycles=averaged_cycles,
                            fallback_reasons=dict(fallback_reasons))
        return dict(**grid, markers=markers[:, :2], component=np.asarray(component, dtype=int),
                    component_energy_keV=[spec.Eb_keV for spec in specs], outcomes=outcomes.copy(),
                    raw_rate_s=rates[:, 0],
                    retained_rate_s=rates[:, 1], ray_count=source.ray_counts.get(0, 0),
                    radial_moments=moments / shell_volume,
                    radial_parallel_flux=streaming[0] / shell_volume,
                    radial_j_phi=streaming[1] / shell_volume,
                    orbits={kind: tuple(paths) for kind, paths in orbits.items()},
                    drift_horizon_s=drift_horizon_s, drift_horizon_fraction=drift_horizon_fraction,
                    active_orbit=active_orbit, gc_tracking=tracking,
                    peak_excursion=float(excursions.max(initial=0)),
                    fields={key: value / volume for key, value in fields.items()},
                    radial=radial / shell_volume, radial_heat=radial_heat / shell_volume,
                    phase_space=phase_space.copy(), ledger=dict(ledger))

    ledger["retained_W"] = float(sum(weight * specs[i].Eb_keV * KEV_J
                                     for i, weight in zip(component, rates[:, 1])))
    publish(snapshot())
    last_publish = monotonic()
    for n, (marker, index, weights) in enumerate(zip(markers, component, rates)):
        if not checkpoint():
            break
        r, z, *direction = marker
        weight = weights[1]
        spec = specs[index]
        if weight <= 0:
            outcomes[n] = "rejected"
            continue
        outcomes[n] = "tracking"
        if n % 8 == 0 or (orbit_field is not None and (n == 1 or monotonic() - last_publish >= .4)):
            publish(snapshot())
            last_publish = monotonic()
        if orbit_field is not None:
            from .track_drifts import DriftStopped, drift_track

            last_stage = None

            def report_orbit(stage, elapsed, horizon):
                nonlocal last_publish, last_stage
                now = monotonic()
                if stage != last_stage or now - last_publish >= .75:
                    publish(snapshot(dict(marker=n + 1, energy_keV=spec.Eb_keV, stage=stage,
                                          elapsed_s=elapsed, horizon_s=horizon)))
                    last_publish = now
                    last_stage = stage

            diagnostics = {} if hybrid_gc else None
            try:
                samples, outcome, remaining, terminal = drift_track(
                    orbit_field, model, marker, spec, (op_rho, ne, te, ti, fuel), drift_horizon_s,
                    horizon_fraction=drift_horizon_fraction, checkpoint=checkpoint, progress=report_orbit,
                    radial_lookup=radial_lookup, hybrid=hybrid_gc, diagnostics=diagnostics)
            except DriftStopped:
                outcomes[n] = "pending"
                break
            except ValueError:
                outcomes[n] = "unresolved"
                ledger["unresolved_W"] += weight * spec.Eb_keV * KEV_J
                continue
            if diagnostics is not None:
                cycles = diagnostics["averaged_cycles"]
                reason = diagnostics["direct_reason"]
                averaged_markers += cycles > 0
                averaged_cycles += cycles
                if not cycles or reason != "partial-cycle":
                    fallback_reasons[reason] += 1
            if any(len(paths) < _ORBITS_PER_CLASS for paths in orbits.values()):
                kind, projection = _gc_projection(samples, marker[:2], grid["axis"])
                store_orbit(kind, projection, n, spec)
            for rr, zz, rho, energy, pitch, bphi, local_fuel, dt, de, di in samples:
                cell = (_index(z_edges, zz), _index(r_edges, rr))
                shell = _index(radial_edges, rho)
                residence = weight * dt
                velocity = physics.beam_velocity(energy, spec.species)
                parallel = 2 * residence * energy * KEV_J * pitch**2
                perpendicular = residence * energy * KEV_J * (1 - pitch**2)
                electron, ion = weight * KEV_J * np.array([de, di])
                moments[:, shell] += (residence, parallel, perpendicular)
                radial_heat[:, shell] += (electron, ion)
                parallel_flux = residence * velocity * pitch
                j_phi = physics.E_CHARGE * parallel_flux * bphi
                streaming[:, shell] += (parallel_flux, j_phi)
                dt_rate, dd_rate = _reaction_rates(plasma, spec, energy, local_fuel, velocity)
                for key, amount in (
                    ("density", residence), ("p_parallel", parallel), ("p_perp", perpendicular),
                    ("electron_heat", electron), ("ion_heat", ion),
                    ("j_phi", j_phi),
                    ("fusion", residence * (dt_rate + dd_rate)),
                    ("torque", (electron + ion) / velocity * rr * pitch * bphi),
                ):
                    fields[key][cell] += amount
                ledger["electron_W"] += electron
                ledger["ion_W"] += ion
                ledger["dt_reactions_s"] += dt_rate * residence
                ledger["dd_reactions_s"] += dd_rate * residence
                phase_space[_index(energy_edges, energy), _index(pitch_edges, pitch)] += residence
            remainder_W = weight * remaining * KEV_J
            birth_rho = float(model.volume_radius(model.equilibrium.rho(r, z)))
            excursions[n] = max((abs(sample[2] - birth_rho) for sample in samples), default=0.)
            if outcome == "lcfs":
                excursions[n] = max(excursions[n], 1 - birth_rho)
            if outcome == "thermal":
                rr, zz = terminal
                fields["thermalization"][_index(z_edges, zz), _index(r_edges, rr)] += remainder_W
                ledger["thermalization_W"] += remainder_W
            else:
                ledger[f"{outcome}_W"] += remainder_W
            outcomes[n] = outcome
            continue
        try:
            path, kind = _path(model.equilibrium, r, z, np.asarray(direction))
        except ValueError:
            outcomes[n] = "unresolved"
            ledger["unresolved_W"] += weight * spec.Eb_keV * KEV_J
            continue
        if kind in orbits and len(orbits[kind]) < _ORBITS_PER_CLASS:
            store_orbit(kind, np.vstack((marker[:2], path[:, :2], marker[:2])), n, spec)
        radius = float(model.volume_radius(model.equilibrium.rho(r, z)))
        local_ne, local_te, local_ti, local_fuel = (np.interp(radius, op_rho, x) for x in (ne, te, ti, fuel))
        cutoff = min(spec.Eb_keV, max(float(local_ti), 1e-6))
        radial_bin = _index(radial_edges, radius)
        rows, cols = _index(z_edges, path[:, 1]), _index(r_edges, path[:, 0])
        cells = rows * volume.shape[1] + cols
        pitch, bphi, metric = path[:, 2:].T
        edges = np.r_[0.0, np.cumsum(metric)]
        phase = 0.0
        for energy, dt, de, di in drag_bins(spec.Eb_keV, cutoff, local_ne, local_te, spec.species):
            speed = physics.beam_velocity(energy, spec.species)
            distance, phase = phase_measure(edges, phase, speed * dt)
            share = distance / (speed * dt)
            residence = weight * dt * share
            dt_rate, dd_rate = _reaction_rates(plasma, spec, energy, local_fuel, speed)
            parallel = residence * 2 * energy * KEV_J * pitch**2
            perpendicular = residence * energy * KEV_J * (1 - pitch**2)
            moments[:, radial_bin] += (residence.sum(), parallel.sum(), perpendicular.sum())
            parallel_flux = residence * speed * pitch
            j_phi = physics.E_CHARGE * parallel_flux * bphi
            streaming[:, radial_bin] += (parallel_flux.sum(), j_phi.sum())
            for key, values in (
                ("density", residence), ("p_parallel", parallel), ("p_perp", perpendicular),
                ("electron_heat", weight * de * KEV_J * share), ("ion_heat", weight * di * KEV_J * share),
                ("j_phi", j_phi),
                ("fusion", residence * (dt_rate + dd_rate)),
                ("torque", weight * (de + di) * KEV_J / speed * share * path[:, 0] * pitch * bphi),
            ):
                fields[key] += np.bincount(cells, weights=values, minlength=volume.size).reshape(volume.shape)
            radial_heat[:, radial_bin] += weight * KEV_J * np.array([de, di])
            ledger["electron_W"] += weight * de * KEV_J
            ledger["ion_W"] += weight * di * KEV_J
            ledger["dt_reactions_s"] += float(dt_rate * residence.sum())
            ledger["dd_reactions_s"] += float(dd_rate * residence.sum())
            np.add.at(phase_space, (_index(energy_edges, energy), _index(pitch_edges, pitch)), residence)
        terminal = _index(edges, phase)
        thermal = weight * cutoff * KEV_J
        fields["thermalization"][rows[terminal], cols[terminal]] += thermal
        ledger["thermalization_W"] += thermal
        outcomes[n] = kind
    return snapshot()
