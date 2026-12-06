"""Prescribed-equilibrium stationary operating points for hotjass 0.9.0 inputs."""

from dataclasses import dataclass, replace
from importlib.metadata import version

import numpy as np
from hotjass import BeamSpec, TokamakGeometry, physics
from hotjass.core import HotJassModel
from scipy.interpolate import PchipInterpolator

from . import CalculatedEquilibrium, MillerBoundary, MillerEquilibrium
from ._current import current_drive
from ._stationary import solve_operating_point
from .deposition import FluxTrace, Ray
from .equilibrium import MU0, field_line_safety_factor


@dataclass
class _Geometry(TokamakGeometry):
    equilibrium_volume_m3: float = 0.0

    def volume(self):
        return self.equilibrium_volume_m3


class _CurrentSurfaces:
    def __init__(self, model):
        labels = model.trace.edges[1:]
        equilibrium = model.equilibrium
        current = model.plasma.ip_sign * model.plasma.plasma_current
        area, width, bp, q, enclosed_current = [], [], [], [], []
        for label in labels:
            r, z = equilibrium.surface(label)
            field = equilibrium.field_at_rho(r, z, np.full_like(r, label))
            br, _, bz = field
            dr, dz = np.diff(r), np.diff(z)
            length = np.hypot(dr, dz)
            strength = np.hypot(br, bz)
            area.append(0.5 * abs(np.dot(r[:-1], z[1:]) - np.dot(r[1:], z[:-1])))
            width.append(0.5 * np.ptp(r))
            bp.append(np.dot(0.5 * (strength[1:] + strength[:-1]), length) / length.sum())
            q.append(abs(field_line_safety_factor(r, z, field, current)))
            circulation = np.dot(0.5 * (br[1:] + br[:-1]), dr) + np.dot(0.5 * (bz[1:] + bz[:-1]), dz)
            enclosed_current.append(abs(circulation) / MU0)

        rho = model._volume_radius
        self.enclosed_poloidal_area = PchipInterpolator(rho, np.r_[0.0, area])
        self.half_width = PchipInterpolator(rho, np.r_[0.0, width])
        self.half_width_gradient = self.half_width.derivative()
        self.poloidal_field = PchipInterpolator(rho, np.r_[0.0, bp])
        self.q = PchipInterpolator(rho, np.r_[q[0], q])
        self.q95 = float(self.q(model.volume_radius(np.sqrt(0.95))))
        absolute_current = abs(current) * np.asarray(enclosed_current) / enclosed_current[-1]
        self._current_density = PchipInterpolator(np.r_[0.0, area], np.r_[0.0, absolute_current]).derivative()

    def current_density(self, rho):
        return self._current_density(self.enclosed_poloidal_area(rho))


class _BeamSource:
    def __init__(self, model, config, beams, density, density_profile=None, background=None, retain_births=False, fixed_step=False,
                 ray_count=None, step_m=None):
        self.edges = model.trace.edges
        self.centres = (model.volume_radius(self.edges[:-1]) + model.volume_radius(self.edges[1:])) * 0.5
        self.shell_volume = model.trace.shell_volume_m3
        self.components = []
        self.cutoffs = []
        self.widths = []
        tracks = {}
        self.ray_counts = {}
        for beam in beams:
            if beam.P_NB_W > 0.0 and beam.group not in tracks:
                _, weights, rays = model.rays(beam, ray_count=ray_count) if ray_count is not None else model.rays(beam)
                self.ray_counts[beam.group] = len(rays)
                tracks[beam.group] = model.trace.sample(
                    zip(rays, weights), model.post_radius,
                    current_relative_sign=config.ip_sign * config.bt_sign, fixed_step=fixed_step, step_m=step_m,
                )
            attenuation = (model.attenuation(beam, density) if density_profile is None else
                           model.attenuation(beam, density, density_profile))
            local = None if background is None else self._local_attenuation(model, beam, background)
            loss = self._prompt_loss(model, config, beam)
            deposited = model.trace.deposit(
                tracks.get(beam.group, ()) if beam.P_NB_W > 0.0 else (),
                beam.P_NB_W, beam.Eb_keV * 1e3 * physics.E_CHARGE, attenuation,
                prompt_loss=loss, attenuation_rz=local, retain_births=retain_births,
            )
            self.components.append((beam, deposited))
            cutoff = 1.0
            if (config.enable_orbit_loss and config.orbit_model != "st_pphi"
                    and config.orbit_loss_deposition != "consistent"):
                geo = config.geometry
                cutoff = physics.orbit_cutoff_rho(
                    beam.Eb_keV, beam.species, config.Bt0, config.Ip_MA, geo.major_radius,
                    geo.minor_radius, geo.elongation, geo.triangularity, config.orbit_model,
                    beam.co_current,
                )
            self.cutoffs.append(cutoff)
            geo = config.geometry
            e, b, ip, r0, a, k = (beam.Eb_keV, config.Bt0, config.Ip_MA, geo.major_radius,
                                  geo.minor_radius, geo.elongation)
            if config.orbit_model in ("st_meanshift", "st_pitch", "st_pphi"):
                width = physics.st_orbit_widths(e, b, ip, r0, a, k, geo.triangularity, beam.species)["w_pass"]
            else:
                width = physics.passing_orbit_width(e, b, ip, r0, a, k, beam.species)
            self.widths.append(max(0.5 * width / a, 0.03))

    @staticmethod
    def _local_attenuation(model, beam, background):
        stopping = "riviere" if beam.shine_through_model == "manual" else beam.shine_through_model
        energy = beam.Eb_keV / physics.beam_mass_number(beam.species)
        zeff = model.plasma.effective_charge

        def evaluate(r, z):
            ne, te, _ = background.sample(r, z)
            if stopping == "riviere":
                return ne * physics.stopping_cross_section_m2(energy, stopping)
            sigma = np.fromiter((physics.stopping_cross_section_m2(
                energy, stopping, density * 1e-6, temp, zeff, species=beam.species)
                for density, temp in zip(ne, te)), dtype=float, count=len(ne))
            return ne * sigma

        return evaluate

    @staticmethod
    def _prompt_loss(model, config, beam):
        if not config.enable_orbit_loss or beam.P_NB_W == 0.0:
            return None
        e, s, bt, ip = beam.Eb_keV, beam.species, config.Bt0, config.Ip_MA
        geo = config.geometry
        r0, a, k, delta = geo.major_radius, geo.minor_radius, geo.elongation, geo.triangularity
        larmor = physics.larmor_radius_m(e, bt, s)
        if config.orbit_model == "st_pphi":
            return lambda rho, r, z, xi: physics.pphi_orbit_loss_probability(
                r, z, xi, e, s, r0, a, k, bt, ip, config.q0, larmor)
        if config.orbit_model in ("st_meanshift", "st_pitch"):
            widths = physics.st_orbit_widths(e, bt, ip, r0, a, k, delta, s)
            variant = "pitch" if config.orbit_model == "st_pitch" else "meanshift"
            return lambda rho, r, z, xi: physics._signed_pitch_loss(
                model.volume_radius(rho), xi, a, r0, widths, variant)

        shift = physics.passing_orbit_width(e, bt, ip, r0, a, k, s) / a
        if beam.co_current:
            shift = -shift
        edge = 1.0 - 2.0 * larmor / a if config.include_larmor_loss else 1.0
        return lambda rho, r, z, xi: ((model.volume_radius(rho) + shift > 1.0)
                                     | (model.volume_radius(rho) > edge))

    def fractions(self, index):
        beam, deposited = self.components[index]
        captured = deposited.captured_w
        if not captured or beam.P_NB_W <= 0.0:
            return 0.0, 0.0
        f_capture = captured / beam.P_NB_W
        if beam.shine_through_model == "manual":
            f_capture = 1.0 - beam.manual_shine_through_fraction
        return float(np.clip(f_capture, 0.0, 1.0)), deposited.prompt_lost_w / captured

    def profile(self, index, rho, volume):
        _, deposited = self.components[index]
        power = deposited.absorbed_w
        inside = (self.edges[1:] + self.edges[:-1]) * 0.5 <= self.cutoffs[index]
        if np.any(power[inside] > 0.0):
            power = np.where(inside, power, 0.0)
        if not np.any(power > 0.0):
            return np.zeros_like(rho), np.zeros_like(rho)
        # Keep the deposited shell totals when interpolating to the solver grid.
        centres = self.centres
        sigma = self.widths[index]
        kernel = np.exp(-0.5 * ((centres[:, None] - centres) / sigma) ** 2)
        kernel += np.exp(-0.5 * ((centres[:, None] + centres) / sigma) ** 2)
        smoothed_power = kernel @ power
        density = smoothed_power / (kernel @ self.shell_volume)
        shape = np.interp(rho, centres, density, left=density[0], right=0.0)
        pitch = (kernel @ (power * np.nan_to_num(deposited.pitch))) / np.maximum(smoothed_power, 1e-300)
        return (shape / (volume * physics.profile_volume_average(shape, rho)),
                np.interp(rho, centres, pitch))


class EquilibriumModel(HotJassModel):
    """Run a stationary point with a built-in or externally resolved equilibrium.

    Input parameters and reduced loss models use the hotjass 0.9.0 contract.
    Radial outputs use the square root of the enclosed volume fraction.
    """

    def __init__(self, model, provider, *, equilibrium=None):
        plasma = model.plasma
        if equilibrium is not None:
            current = equilibrium.plasma_current_A
            field = float(equilibrium.f_at_normalized_flux(0.0)) / plasma.major_radius
            if not np.isfinite([current, field]).all() or current == 0 or field == 0:
                raise ValueError("Resolved equilibrium must report nonzero finite current and reference field")
            plasma = replace(plasma, plasma_current=abs(current), ip_sign=float(np.sign(current)),
                             toroidal_field=abs(field), bt_sign=float(np.sign(field)))
        super().__init__(plasma, model.beams)
        p = self.plasma
        boundary = (equilibrium.boundary if equilibrium is not None else
                    MillerBoundary(p.major_radius, p.minor_radius, p.elongation, p.triangularity))
        current, field = p.plasma_current * p.ip_sign, p.toroidal_field * p.bt_sign
        if equilibrium is not None:
            self.equilibrium = equilibrium
        elif provider == "analytical_miller":
            self.equilibrium = MillerEquilibrium(boundary, current, field)
        elif provider == "calculated_2d":
            self.equilibrium = CalculatedEquilibrium.from_boundary(boundary, current, field)
        else:
            raise ValueError(f"Unknown equilibrium provider {provider!r}")
        self.provider = provider
        self.backend_version = version("beamplasma")
        self.trace = FluxTrace(self.equilibrium, np.linspace(0.0, 1.0, 41))
        self._volume_edges = np.r_[0.0, np.cumsum(self.trace.shell_volume_m3)]
        self._volume_radius = np.sqrt(self._volume_edges / self._volume_edges[-1])
        self.post_radius = p.centrepost_radius if p.centrepost_radius > 0 else boundary.bounds[0]
        self.current_surfaces = _CurrentSurfaces(self)

    def volume_radius(self, rho):
        return np.interp(rho, self.trace.edges, self._volume_radius)

    def plasma_volume(self):
        return float(self._volume_edges[-1])

    def current_drive(self, op=None):
        op = self.operating_point() if op is None else op
        return current_drive(self._tokamak_config(), self._beam_specs(), op, self.current_surfaces)

    def _tokamak_config(self):
        config = super()._tokamak_config()
        geo = config.geometry
        return replace(config, geometry=_Geometry(geo.major_radius, geo.minor_radius,
                                                  geo.elongation, geo.triangularity,
                                                  self.plasma_volume()))

    def rays(self, beam, *, ray_count=None):
        p = self.plasma
        du, dv, weights = physics.beam_ray_bundle(beam.width_m, beam.height_m, p.minor_radius)
        if ray_count is not None and len(weights) > 1:
            from scipy.special import ndtr, ndtri

            q = (np.arange(ray_count) + .5) / ray_count
            if ray_count == 1:
                du = dv = np.zeros(1)
            elif beam.width_m > 0 and beam.height_m > 0:
                # Equal-mass radial quantiles of a truncated Gaussian in
                # normalized aperture coordinates, with deterministic azimuth.
                sigma_limit = physics.BEAM_EDGE_SIGMA
                radius = np.sqrt(-2 * np.log1p(q * np.expm1(-.5 * sigma_limit**2))) / sigma_limit
                angle = np.arange(ray_count) * np.pi * (3 - np.sqrt(5))
                du = beam.width_m / 2 * radius * np.cos(angle)
                dv = beam.height_m / 2 * radius * np.sin(angle)
            else:
                limit = physics.BEAM_EDGE_SIGMA
                offset = ndtri(ndtr(-limit) + q * (ndtr(limit) - ndtr(-limit))) / (2 * limit)
                du, dv = beam.width_m * offset, beam.height_m * offset
            weights = np.full(ray_count, 1 / ray_count)
        tangent = p.major_radius if beam.tangent_R_m is None else beam.tangent_R_m
        tilt = beam.vertical_angle_deg
        direction = p.ip_sign if beam.co_current else -p.ip_sign
        central = Ray(max(tangent, .001), beam.tangent_Z_m, tilt, direction)
        rays = [Ray(max(tangent + u, .001), beam.tangent_Z_m + v / np.cos(np.radians(tilt)), tilt, direction)
                for u, v in zip(du, dv)]
        return central, weights, rays

    def attenuation(self, beam, density, density_profile=None):
        p = self.plasma
        stopping = "riviere" if beam.shine_through_model == "manual" else beam.shine_through_model
        sigma = physics.stopping_cross_section_m2(
            beam.Eb_keV / physics.beam_mass_number(beam.species), stopping, density * 1e-6,
            10.0, p.effective_charge, species=beam.species,
        )
        if density_profile is not None:
            return lambda rho: density_profile(self.volume_radius(rho)) * sigma
        exponent = 2.0 * p.density_peaking if p.profile_averaging else 0.0
        return lambda rho: density * (1.0 - self.volume_radius(rho) ** 2) ** exponent * sigma

    def beam_axis(self, line):
        # The preview follows the full-energy central ray, including gaps.
        beam = self.beams[line]
        spec = BeamSpec(beam.beam_energy_keV, beam.power_MW * 1e6, beam.species,
                        beam.tangent_R_m, beam.tangent_Z_m, beam.shine_through_model,
                        co_current=beam.co_current, vertical_angle_deg=beam.vertical_angle_deg)
        ray, _, _ = self.rays(spec)
        track, = self.trace.sample([(ray, 1.0)], self.post_radius)
        if not track.intervals:
            return None
        rate = np.where(np.isfinite(track.rho),
                        self.attenuation(spec, self.plasma.central_density)(track.rho), 0.0)
        optical_depth = np.cumsum(rate * track.ds) - 0.5 * rate * track.ds
        survival = np.exp(-optical_depth)
        start = track.intervals[0][0]
        end = track.post if track.post is not None else track.intervals[-1][1]
        radius, height = ray.position(track.distance)
        # Break the poloidal trace at vacuum gaps.
        breaks = np.flatnonzero(np.diff(track.distance) > (track.ds[:-1] + track.ds[1:]) / 2 + 1e-8) + 1
        radius = np.insert(radius, breaks, np.nan)
        height = np.insert(height, breaks, np.nan)
        return dict(s=track.distance - start, survival=survival, birth=rate * survival,
                    R=radius, Z=height, Rt=ray.tangent_r, entry=start * np.cos(np.radians(ray.tilt_deg)),
                    end=end * np.cos(np.radians(ray.tilt_deg)), blocked=track.post is not None)

    def beam_aperture_hits(self, line):
        beam = self.beams[line]
        spec = BeamSpec(beam.beam_energy_keV, beam.power_MW * 1e6, beam.species,
                        beam.tangent_R_m, beam.tangent_Z_m, beam.shine_through_model,
                        co_current=beam.co_current, width_m=beam.beam_width_m, height_m=beam.beam_height_m,
                        vertical_angle_deg=beam.vertical_angle_deg)
        _, _, rays = self.rays(spec)
        return np.asarray([bool(self.trace.intervals(ray, self.post_radius)[0]) for ray in rays])

    def prescribed_profile_point(self, rho, ne_m3, te_keV, ti_keV, *, background=None, capture=None, retain_births=False):
        """Evaluate a fixed thermal background on the normalized volume radius."""
        profiles = tuple(np.asarray(values, dtype=float) for values in (rho, ne_m3, te_keV, ti_keV))
        rho, ne, te, ti = profiles
        if (rho.ndim != 1 or rho.size < 2 or rho[0] != 0.0 or rho[-1] != 1.0
                or not np.all(np.diff(rho) > 1e-10) or not np.isfinite(rho).all()
                or any(values.shape != rho.shape or not np.isfinite(values).all()
                       or values[0] <= 0 or np.any(values[:-1] <= 0) or values[-1] < 0
                       for values in (ne, te, ti))):
            raise ValueError("Invalid prescribed thermal profiles")
        config = replace(self._tokamak_config(), profile_averaging=True,
                         density_peaking=0.0, temperature_peaking=0.0, temperature_peaking_i=0.0,
                         enable_alpha_heating=False)
        beams = self._beam_specs()
        source = _BeamSource(self, config, beams, ne[0], lambda r: np.interp(r, rho, ne), background, retain_births)
        if capture is not None:
            capture["source"] = source
        cx = None
        if config.cx_model != "manual_fraction":
            if config.cx_model == "penetration":
                ne_edge = np.interp(0.95, rho, ne)
                n0_profile = physics.neutral_penetration_profile(
                    rho, ne, physics.profile_volume_average(te, rho),
                    physics.profile_volume_average(ti, rho), config.geometry.minor_radius,
                    config.cx_n0_lcfs_over_ne * ne_edge,
                )
                n0 = physics.profile_volume_average(n0_profile, rho)
            else:
                n0 = config.cx_n0_over_ne * ne[0]
            te_mean = physics.profile_volume_average(te, rho)
            cx = []
            for beam in beams:
                loss = physics.cx_loss_fractions(n0, ne[0], te_mean, beam.Eb_keV, beam.species)
                loss.update(n0_m3=n0, escape_probability=physics.cx_escape_probability(
                    beam.Eb_keV, beam.species, ne[0], config.geometry.minor_radius,
                    stopping_model="riviere", Te_keV=te_mean, Zeff=config.Zeff))
                cx.append(loss)
        aux_e, aux_i = self._aux_powers_w()
        return solve_operating_point(
            ne[0], beams, self.plasma.tauE_e, config, self.plasma.tauE_i,
            beam_source=source, aux_e_source_w=aux_e, aux_i_source_w=aux_i,
            cx_loss_fraction_override=cx, prescribed_profiles=profiles,
        )

    def profile_step(self, *, profiles=None, background=None, orbit_markers=None):
        """Run one operating point and retain its native feedback data."""
        from .feedback import profile_feedback

        capture = {}
        projection = None
        if background is not None:
            if profiles is not None:
                raise ValueError("Use either radial profiles or an R-Z thermal background")
            profiles, projection = background.project(self)
        if profiles is None:
            p = self.plasma
            op = self._solve_point(p.central_density, self._beam_specs(), max(p.tauE_e, 1e-6),
                                   max(p.tauE_i, 1e-6), self._tokamak_config(), capture=capture,
                                   retain_births=orbit_markers is not None)
        else:
            op = self.prescribed_profile_point(*profiles, background=background, capture=capture,
                                               retain_births=orbit_markers is not None)
        current_data = {}
        current = current_drive(self._tokamak_config(), self._beam_specs(), op, self.current_surfaces,
                                capture=current_data, tabulated=background is not None)
        feedback = profile_feedback(self, op, current, capture["source"], current_data, projection)
        if orbit_markers is not None:
            from .kinetic import birth_handoff

            feedback["kinetic_handoff"] = birth_handoff(self, op, capture["source"], orbit_markers)
        return op, current, feedback

    def _solve_point(self, ne_m3, beams, tau_e, tau_i, config, *, capture=None, retain_births=False):
        source = _BeamSource(self, config, beams, ne_m3, retain_births=retain_births)
        if capture is not None:
            capture["source"] = source
        aux_e, aux_i = self._aux_powers_w()

        def run(cx):
            def balance(alpha_e=0.0, alpha_i=0.0):
                return solve_operating_point(
                    ne_m3, beams, tau_e, config, tau_i, beam_source=source,
                    extra_e_source_w=alpha_e, extra_i_source_w=alpha_i,
                    aux_e_source_w=aux_e, aux_i_source_w=aux_i, cx_loss_fraction_override=cx,
                )

            op = balance()
            if config.enable_alpha_heating and op.feasible:
                alpha = 0.0
                ratio = config.f_alpha * physics.E_ALPHA_MEV / physics.E_FUSION_MEV
                for _ in range(30):
                    target = ratio * op.pf_dt_w
                    step = 0.5 * (target - alpha)
                    if abs(step) <= 1e-3 * max(target, 1e-9):
                        break
                    alpha += step
                    fraction = physics.alpha_electron_heating_fraction(max(op.Te_keV, 1e-3))
                    op = balance(fraction * alpha, (1.0 - fraction) * alpha)
                    if not op.feasible:
                        break
            return op

        op = run(None)
        if config.cx_model != "manual_fraction" and any(b.P_NB_W > 0.0 for b in beams):
            for _ in range(8):
                if not op.feasible:
                    break
                trial = run(self._cx_fraction_dicts(ne_m3, op.Te_keV, op.Ti_keV, config, beams))
                if not trial.feasible:
                    return trial
                converged = abs(trial.Te_keV - op.Te_keV) <= 1e-4 * max(abs(op.Te_keV), 1e-9)
                op = trial
                if converged:
                    break
        return op

    def point_summary(self, op):
        """Summarize the supplied point without triggering another solve."""
        p = self.plasma
        e_power = op.P_e_w / 1e6 if op.feasible else None
        i_power = op.P_i_w / 1e6 if op.feasible else None
        return {
            "central_temperature_e_keV": op.Te0_keV,
            "central_temperature_i_keV": op.Ti0_keV,
            "density_peaking": p.density_peaking,
            "temperature_peaking": p.temp_peaking,
            "deuterium_fraction": p.deuterium_fraction,
            "tritium_fraction": p.tritium_fraction,
            "hydrogen_fraction": p.hydrogen_fraction,
            "elongation": p.elongation,
            "triangularity": p.triangularity,
            "tauE_e": op.tau_E_s,
            "tauE_i": op.tau_Ei_s,
            "beam_power_to_plasma": e_power + i_power if op.feasible else None,
            "fusion_power_MW": op.pf_total_w / 1e6 if op.feasible else None,
            "electron_power_loss_MW": e_power,
            "ion_power_loss_MW": i_power,
            "toroidal_field_T": p.toroidal_field,
            "plasma_current_MA": p.plasma_current / 1e6,
            "plasma_volume_m3": self.plasma_volume(),
        }
