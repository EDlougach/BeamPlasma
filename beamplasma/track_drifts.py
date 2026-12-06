"""Finite-horizon guiding-centre tracking with local classical drag."""

import numpy as np
from scipy.integrate import solve_ivp
from hotjass import physics

from .orbits import _basis

KEV_J = 1000 * physics.E_CHARGE


class DriftStopped(Exception):
    """The worker stopped while integrating a marker."""


class VolumeRadiusLookup:
    """A screened interior volume-radius table for one equilibrium."""

    _RHO_TOLERANCE = 1e-4

    def __init__(self, field_grid, model, radial_edges):
        self.r = field_grid["r_m"]
        self.z = field_grid["z_m"]
        self.values = np.asarray(field_grid["rho_volume"], dtype=float)
        self.radial_edges = np.asarray(radial_edges)
        self.inv_dr = 1 / np.diff(self.r)
        self.inv_dz = 1 / np.diff(self.z)
        lower_left = self.values[:-1, :-1]
        lower_right = self.values[:-1, 1:]
        upper_left = self.values[1:, :-1]
        upper_right = self.values[1:, 1:]
        corners = np.stack((lower_left, lower_right, upper_left, upper_right))
        # Keep the less smooth axis region and the LCFS halo on exact lookup.
        eligible = (corners.min(axis=0) >= .08) & (corners.max(axis=0) <= .95)
        j, i = np.nonzero(eligible)
        # Screen interior and edge-midpoint samples using half the shell
        # guard distance. Unverified cells keep the exact evaluator.
        sample_r, sample_z = np.array([
            (.25, .25), (.50, .25), (.75, .25),
            (.25, .50), (.50, .50), (.75, .50),
            (.25, .75), (.50, .75), (.75, .75),
            (.50, 0), (.50, 1), (0, .50), (1, .50),
        ]).T
        r = self.r[i, None] + sample_r / self.inv_dr[i, None]
        z = self.z[j, None] + sample_z / self.inv_dz[j, None]
        exact = model.volume_radius(model.equilibrium.rho(r, z))
        estimate = self._bilinear(j[:, None], i[:, None], sample_r, sample_z)
        eligible[j, i] = np.all(abs(exact - estimate) <= .5 * self._RHO_TOLERANCE, axis=1)
        self.eligible = eligible

    def _bilinear(self, j, i, fraction_r, fraction_z):
        low = self.values[j, i] * (1 - fraction_r) + self.values[j, i + 1] * fraction_r
        high = self.values[j + 1, i] * (1 - fraction_r) + self.values[j + 1, i + 1] * fraction_r
        return low * (1 - fraction_z) + high * fraction_z

    def __call__(self, r, z, *, preserve_shell=False):
        i = self.r.searchsorted(r, side="right") - 1
        j = self.z.searchsorted(z, side="right") - 1
        if not (0 <= i < len(self.inv_dr) and 0 <= j < len(self.inv_dz) and self.eligible[j, i]):
            return None
        radius = self._bilinear(j, i, (r - self.r[i]) * self.inv_dr[i], (z - self.z[j]) * self.inv_dz[j])
        if preserve_shell:
            edge = self.radial_edges.searchsorted(radius)
            if min(radius - self.radial_edges[edge - 1],
                   self.radial_edges[edge] - radius) <= self._RHO_TOLERANCE:
                return None
        return float(radius)


def drift_track(field, model, marker, spec, background, horizon, *, horizon_fraction=None, checkpoint=None,
                progress=None, rtol=2e-6, atol=1e-8, max_step_scale=1., diagnostics=None, radial_lookup=None):
    """Return local residence samples and the energy remaining at termination.

    The defaults are used by Track. Smaller solver tolerances and step
    scales support direct-reference convergence studies. A screened radial
    lookup can supply interior profile coordinates when available.
    """
    if not (np.isfinite(rtol) and rtol > 0 and np.isfinite(atol) and atol > 0
            and 0 < max_step_scale <= 1):
        raise ValueError("Direct GC requires positive tolerances and a max-step scale in (0, 1].")
    r, z, *direction = marker
    mass = physics.beam_mass_kg(spec.species)
    charge = physics.E_CHARGE
    x = np.array([r, 0., z])
    magnetic = field.magnetic(x)
    strength = np.linalg.norm(magnetic)
    if strength <= 0 or not np.isfinite(strength):
        raise ValueError("Invalid launch field")
    direction = np.asarray(direction)
    speed = physics.beam_velocity(spec.Eb_keV, spec.species)
    parallel = speed * np.dot(direction, magnetic) / strength
    # Carry mu/m to avoid an absolute ODE tolerance in microscopic SI units.
    mu = max(0., speed**2 - parallel**2) / (2 * strength)
    initial = np.r_[x, parallel, mu, 0., 0.]
    rho_grid, ne, te, ti, fuel = background
    upper_cutoff = max(float(np.max(ti)), 1e-6) if radial_lookup is not None else np.inf

    lookup_attempts = lookup_hits = 0

    def exact_volume_radius(radius, height):
        label = model.equilibrium.rho(radius, height)
        return float(model.volume_radius(label)) if np.isfinite(label) else 1.

    def volume_radius(state, *, preserve_shell=False):
        nonlocal lookup_attempts, lookup_hits
        radius, height = np.hypot(*state[:2]), state[2]
        if radial_lookup is not None:
            cached = radial_lookup(radius, height, preserve_shell=preserve_shell)
            if diagnostics is not None:
                lookup_attempts += 1
                lookup_hits += cached is not None
            if cached is not None:
                return cached
        return exact_volume_radius(radius, height)

    def energy_at(state, b):
        return mass / KEV_J * (.5 * state[3]**2 + max(0., state[4]) * b)

    def rates(state, b):
        rho = volume_radius(state)
        density, temperature = np.interp(rho, rho_grid, ne), np.interp(rho, rho_grid, te)
        energy = energy_at(state, b)
        ec = physics.critical_energy_keV(max(temperature, .001), spec.species)
        electron = 2 * energy / physics.slowing_down_time(density, temperature, spec.species)
        ion = electron * (ec / max(energy, 1e-8))**1.5
        return electron, ion, energy

    calls = 0

    def rhs(_, state):
        nonlocal calls
        calls += 1
        if checkpoint is not None and calls % 128 == 0 and not checkpoint():
            raise DriftStopped
        b, unit, gradient, curl = field.guiding_field(state[:3])
        vpar, magnetic_moment = state[3:5]
        star = b * unit + mass * vpar / charge * curl
        denominator = unit @ star
        if abs(denominator) < 1e-6 * b:
            raise ValueError("Unresolved guiding-centre B-star field")
        electron, ion, energy = rates(state, b)
        drag = (electron + ion) / (2 * max(energy, 1e-8))
        velocity = (vpar * star + mass * magnetic_moment / charge * np.cross(unit, gradient)) / denominator
        return np.r_[velocity, -magnetic_moment * (star @ gradient) / denominator - drag * vpar,
                     -2 * drag * magnetic_moment, electron, ion]

    def edge(_, state):
        return field.signed_distance(state[:3])

    def thermal(_, state):
        b = np.linalg.norm(field.magnetic(state[:3]))
        energy = energy_at(state, b)
        # Above every possible cutoff only the positive event sign matters.
        # Evaluate the exact radius whenever a thermal root is possible.
        if energy > upper_cutoff:
            return energy - upper_cutoff
        cutoff = np.interp(exact_volume_radius(np.hypot(*state[:2]), state[2]), rho_grid, ti)
        return energy - max(cutoff, 1e-6)

    for event in (edge, thermal):
        event.terminal, event.direction = True, -1

    def finish_at_birth(outcome):
        if diagnostics is not None:
            diagnostics.update(elapsed_s=0., accepted_steps=0, rhs_calls=0,
                               terminal_kinetic_keV=energy_at(initial, strength),
                               radial_lookup_attempts=0, radial_lookup_hits=0)
        return [], outcome, spec.Eb_keV, (r, z)

    if edge(0, initial) <= 0:
        return finish_at_birth("lcfs")
    if thermal(0, initial) <= 0:
        return finish_at_birth("thermal")
    if horizon_fraction is not None:
        rho = exact_volume_radius(r, z)
        density = np.interp(rho, rho_grid, ne)
        temperature = max(np.interp(rho, rho_grid, te), .001)
        cutoff = max(np.interp(rho, rho_grid, ti), 1e-6)
        # Freeze the drag coefficients at birth only for estimating the time limit.
        horizon = horizon_fraction * max(0., (
            physics.thermalization_time(density, temperature, spec.Eb_keV, spec.species)
            - physics.thermalization_time(density, temperature, cutoff, spec.species)
        ))
    if horizon == 0:
        return finish_at_birth("horizon")

    def report_progress(t, _):
        # solve_ivp evaluates events at accepted steps, independently of rejected RHS trials.
        progress("integrating", t, horizon)
        return 1.

    events = (edge, thermal) if progress is None else (edge, thermal, report_progress)
    sol = solve_ivp(rhs, (0, horizon), initial, events=events, dense_output=True,
                    max_step=0.5 * min(field.dr, field.dz) / speed * 10 * max_step_scale,
                    rtol=rtol, atol=atol)
    if not sol.success:
        raise ValueError(sol.message)
    if progress is not None:
        progress("sampling", sol.t[-1], horizon)
    if checkpoint is not None and not checkpoint():
        raise DriftStopped
    mid = sol.sol((sol.t[:-1] + sol.t[1:]) / 2).T
    samples = []
    for i, (state, dt, (de, di)) in enumerate(zip(mid, np.diff(sol.t), np.diff(sol.y[5:], axis=1).T)):
        if checkpoint is not None and i % 128 == 0 and not checkpoint():
            raise DriftStopped
        radius, basis = _basis(state[:3])
        b = field.magnetic(state[:3])
        strength = np.linalg.norm(b)
        energy = energy_at(state, strength)
        pitch = np.clip(state[3] / physics.beam_velocity(energy, spec.species), -1, 1)
        rho = volume_radius(state, preserve_shell=True)
        local_fuel = np.interp(rho, rho_grid, fuel)
        samples.append((radius, state[2], rho, energy, pitch, b @ basis[:, 1] / strength,
                        local_fuel, dt, de, di))
    # Close the energy ledger against the integrated Coulomb transfers.
    remaining = max(0., spec.Eb_keV - np.sum(sol.y[5:, -1]))
    outcome = "lcfs" if sol.t_events[0].size else "thermal" if sol.t_events[1].size else "horizon"
    terminal = sol.y[:, -1]
    if diagnostics is not None:
        terminal_field = np.linalg.norm(field.magnetic(terminal[:3]))
        diagnostics.update(elapsed_s=float(sol.t[-1]), accepted_steps=len(samples), rhs_calls=sol.nfev,
                           terminal_kinetic_keV=energy_at(terminal, terminal_field),
                           radial_lookup_attempts=lookup_attempts, radial_lookup_hits=lookup_hits)
    return samples, outcome, remaining, (np.hypot(*terminal[:2]), terminal[2])
