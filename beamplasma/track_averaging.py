"""Experimental full-cycle reuse for axisymmetric guiding-centre tracking."""

import numpy as np
from scipy.optimize import brentq


class OrbitAverager:
    """Trace phase returns and advance slow drag variables in bounded blocks."""

    MAX_CYCLES_PER_BLOCK = 32
    MAX_ENERGY_CHANGE_FRACTION = .015

    def __init__(self, field, equilibrium, initial, velocity, charge_over_mass, max_step):
        self.field = field
        self.equilibrium = equilibrium
        self.axis = np.asarray(equilibrium.axis)
        self.origin = initial[[0, 2]]
        self.normal = velocity[[0, 2]] / max(np.linalg.norm(velocity[[0, 2]]), 1e-30)
        self.tangent = np.array([self.normal[1], -self.normal[0]])
        self.charge_over_mass = charge_over_mass
        self.max_step = max_step
        self.period = None
        self.pitch_class = None
        self.shell_weights = None

    def phase_return(self, start):
        def section(time, state):
            if time == start:
                # The launch is on the section. Count the next forward crossing.
                return 1e-14
            poloidal = np.array([np.hypot(*state[:2]), state[2]])
            return (poloidal - self.origin) @ self.normal

        section.terminal, section.direction = True, 1
        return section

    def observe(self, start, end, samples, period):
        samples = np.asarray(samples)
        if len(samples) < 16 or period < 16 * self.max_step:
            return "incomplete-cycle"
        if np.max(samples[:, 2]) >= .90:
            return "near-lcfs"
        position = np.array([np.hypot(*end[:2]), end[2]])
        start_position = np.array([np.hypot(*start[:2]), start[2]])
        if np.linalg.norm(position - start_position) > .003:
            return "phase-closure"
        angle = np.unwrap(np.arctan2(samples[:, 1] - self.axis[1], samples[:, 0] - self.axis[0]))
        winding = abs(angle[-1] - angle[0])
        pitch = samples[:, 4]
        signs = np.sign(pitch[abs(pitch) > .03])
        reversals = np.count_nonzero(np.diff(signs))
        if winding > 1.8 * np.pi and np.min(abs(pitch)) > .20 and reversals == 0:
            kind = "passing"
        elif winding < np.pi and reversals == 2 and np.max(abs(pitch)) < .40:
            kind = "trapped"
        else:
            return "trapped-passing-guard"
        if self.pitch_class and kind != self.pitch_class:
            return "orbit-class-change"
        if self.period and abs(period / self.period - 1) > .02:
            return "period-change"
        shell = np.floor(40 * samples[:, 2]).astype(int)
        weights = np.bincount(shell, weights=samples[:, 7], minlength=40) / period
        if self.shell_weights is not None and np.abs(weights - self.shell_weights).sum() > .02:
            return "shell-residence-change"
        self.pitch_class, self.period, self.shell_weights = kind, period, weights
        return None

    def _project(self, end, speed2, mu, speed2_at_end, momentum_change):
        phase = np.array([np.hypot(*end[:2]), end[2]])
        phi = np.arctan2(end[1], end[0])

        def phase_state(offset, target_speed2, target_mu):
            r, z = phase + offset * self.tangent
            x = np.array([r, 0., z])
            if r <= 0 or self.field.signed_distance(x) <= 0:
                return None
            b = self.field.magnetic(x)
            strength = np.linalg.norm(b)
            vpar2 = target_speed2 - 2 * target_mu * strength
            if vpar2 <= .01 * target_speed2:
                return None
            vpar = np.copysign(np.sqrt(vpar2), end[3])
            flux = self.equilibrium.psi(r, z)
            pphi = float(self.charge_over_mass * flux + r * vpar * b[1] / strength)
            return pphi, r, z, vpar

        old = phase_state(0., speed2_at_end, end[4])
        if old is None:
            return None
        target = old[0] + momentum_change

        def residual(offset):
            candidate = phase_state(offset, speed2, mu)
            return np.nan if candidate is None else candidate[0] - target

        try:
            # Stay on the local, connected orbit branch.
            offset = brentq(residual, -.004, .004, xtol=1e-10)
        except ValueError:
            return None
        _, r, z, vpar = phase_state(offset, speed2, mu)
        return np.array([r * np.cos(phi), r * np.sin(phi), z, vpar, mu])

    def skip(self, end, samples, energy, remaining_time, cutoff, energy_per_speed2):
        """Return the next phase state and weighted residence of skipped cycles."""
        samples = np.asarray(samples)
        electron, ion = samples[:, 8:10].sum(axis=0)
        loss = electron + ion
        # Cap a block at 1.5% kinetic energy change. Keep one direct
        # period in reserve and stay well above every thermal cutoff.
        if not (energy > 2 * cutoff and 0 <= loss < self.MAX_ENERGY_CHANGE_FRACTION * energy):
            return None
        max_cycles = min(self.MAX_CYCLES_PER_BLOCK, int(remaining_time / (1.01 * self.period)) - 1)
        if loss:
            max_cycles = min(max_cycles, int(self.MAX_ENERGY_CHANGE_FRACTION * energy / loss))
        if max_cycles < 2:
            return None

        cycle_energy = np.average(samples[:, 3], weights=samples[:, 7])
        for cycles in range(max_cycles, 1, -1):
            mean_energy_ratio = (energy - .5 * loss * cycles) / cycle_energy
            time_scale = cycles / np.sqrt(mean_energy_ratio)
            if (time_scale + 1) * self.period > remaining_time:
                continue
            delta_e = time_scale * mean_energy_ratio * samples[:, 8]
            delta_i = time_scale / np.sqrt(mean_energy_ratio) * samples[:, 9]
            next_energy = energy - np.sum(delta_e + delta_i)
            if next_energy <= 2 * cutoff:
                continue
            # Drag gives d ln(mu)/dt = -P/E and dP_phi/dt = R b_phi m dv_parallel/dt
            # at fixed position. Use time-weighted drag along the traced cycle.
            sample_energy = samples[:, 3] * mean_energy_ratio
            fractional_loss = (delta_e + delta_i) / sample_energy
            mu = end[4] * np.exp(-fractional_loss.sum())
            vpar = samples[:, 4] * np.sqrt(sample_energy / energy_per_speed2)
            momentum_change = -.5 * np.sum(samples[:, 0] * samples[:, 5] * vpar * fractional_loss)
            phase = self._project(end, next_energy / energy_per_speed2, mu,
                                  energy / energy_per_speed2, momentum_change)
            if phase is None:
                continue
            weighted = samples.copy()
            weighted[:, 3] = sample_energy
            weighted[:, 7] *= time_scale
            weighted[:, 8] = delta_e
            weighted[:, 9] = delta_i
            return cycles, time_scale * self.period, phase, weighted
        return None
