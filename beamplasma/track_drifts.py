"""Finite-horizon guiding-centre tracking with local classical drag."""

import numpy as np
from scipy.integrate import solve_ivp
from hotjass import physics

from .orbits import _basis

KEV_J = 1000 * physics.E_CHARGE


class DriftStopped(Exception):
    """The worker stopped while integrating a marker."""


def drift_track(field, model, marker, spec, background, horizon, *, horizon_fraction=None, checkpoint=None,
                progress=None, rtol=2e-6, atol=1e-8, max_step_scale=1., diagnostics=None):
    """Return local residence samples and the energy remaining at termination.

    The defaults are used by Track. Smaller solver tolerances and step
    scales support direct-reference convergence studies.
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

    def volume_radius(state):
        radius = np.hypot(*state[:2])
        label = model.equilibrium.rho(radius, state[2])
        return float(model.volume_radius(label)) if np.isfinite(label) else 1.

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
        cutoff = np.interp(volume_radius(state), rho_grid, ti)
        return energy_at(state, b) - max(cutoff, 1e-6)

    for event in (edge, thermal):
        event.terminal, event.direction = True, -1
    def finish_at_birth(outcome):
        if diagnostics is not None:
            diagnostics.update(elapsed_s=0., accepted_steps=0, rhs_calls=0,
                               terminal_kinetic_keV=energy_at(initial, strength))
        return [], outcome, spec.Eb_keV, (r, z)

    if edge(0, initial) <= 0:
        return finish_at_birth("lcfs")
    if thermal(0, initial) <= 0:
        return finish_at_birth("thermal")
    if horizon_fraction is not None:
        rho = volume_radius(initial)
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
        rho = volume_radius(state)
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
                           terminal_kinetic_keV=energy_at(terminal, terminal_field))
    return samples, outcome, remaining, (np.hypot(*terminal[:2]), terminal[2])
