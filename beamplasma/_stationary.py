"""Stationary balance adapted from hotjass v0.9.0 (Apache-2.0).

The source handoff consumes equilibrium capture, prompt loss and normalized
birth profiles. The radial grid uses sqrt(enclosed volume / total volume).
See HOTJASS-LICENSE for the upstream license.
"""

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np
from hotjass import BeamSpec, OperatingPoint, TokamakConfig, physics
from hotjass.solve import (
    _n_sum_for_ne,
    _solve_te_keV,
    _solve_te_ti_coupled_keV,
    _solve_ti_neoclassical_keV,
)


def solve_operating_point(
    ne0_m3: float,
    beams: list[BeamSpec],
    tau_E_s: float,
    config: TokamakConfig,
    tau_Ei_s: float | None = None,
    *,
    beam_source,
    extra_e_source_w: float = 0.0,
    extra_i_source_w: float = 0.0,
    aux_e_source_w: float = 0.0,
    aux_i_source_w: float = 0.0,
    cx_loss_fraction_override: list[dict] | None = None,
    prescribed_profiles=None,
) -> OperatingPoint:
    """Solve the stationary balance with a prepared equilibrium beam source."""
    tau_Ei_s = tau_E_s if tau_Ei_s is None else tau_Ei_s
    if config.tau_Ee_mode not in ("fixed", "kaye_nstx_lmode", "kaye_nstx_hmode", "iter98y2"):
        raise ValueError(f"Unknown tau_Ee_mode {config.tau_Ee_mode!r}")
    if config.tau_Ei_mode not in (
        "fixed", "neoclassical", "neoclassical_arbA", "kaye_nstx_lmode", "kaye_nstx_hmode", "iter98y2",
    ):
        raise ValueError(f"Unknown tau_Ei_mode {config.tau_Ei_mode!r}")
    if config.tau_Ei_mode in ("neoclassical", "neoclassical_arbA") and config.enable_equipartition:
        raise ValueError(
            "tau_Ei_mode='neoclassical' combined with enable_equipartition=True is not yet "
            "implemented (would need neoclassical Ti nested inside the coupled Te/Ti bisection's "
            "inner solve) -- see TokamakConfig docstring."
        )
    V = config.geometry.volume()

    # Profile averaging (config.profile_averaging). pk_n / pk_te / pk_ti convert
    # between the on-axis and the volume-averaged value of a (1-rho^2)^(2p)
    # profile: <X>/X0 = 1/(1 + 2p). The electron and ion temperature profiles
    # can have different peaking (temperature_peaking vs temperature_peaking_i)
    # -- important in a hot-ion regime where T_i is far more peaked than T_e.
    # All three are 1.0 (a no-op) when profile_averaging is off.
    #
    # sh_n / sh_te / sh_ti are the profile-SHAPE exponents passed to every
    # radial integral below (shine-through column density, thermal and
    # beam-target fusion, pressure, thermal energy density). They equal the
    # peaking parameters only when profile_averaging is on. With it off the
    # balance treats n, Te, Ti as flat, so the integrals must be flat too:
    # previously they still applied the (1-rho^2)^(2p) shapes and read the
    # flat balance values as ON-AXIS peaks, so e.g. temperature_peaking = 1
    # cut the profile-average T to a third and DANTE's DT fusion power to
    # ~1/3 (fixed 2026-10-05).
    p_te = max(config.temperature_peaking, 0.0)
    p_ti = p_te if config.temperature_peaking_i < 0.0 else max(config.temperature_peaking_i, 0.0)
    if config.profile_averaging:
        pk_n = 1.0 + 2.0 * max(config.density_peaking, 0.0)
        pk_te = 1.0 + 2.0 * p_te
        pk_ti = 1.0 + 2.0 * p_ti
        sh_n, sh_te, sh_ti = config.density_peaking, p_te, p_ti
    else:
        pk_n = pk_te = pk_ti = 1.0
        sh_n = sh_te = sh_ti = 0.0
    ne_bal = ne0_m3 / pk_n          # density seen by the energy balance & tau_E scalings
    ne_axis = ne0_m3               # on-axis density (== ne0_m3; the input, in profile mode)
    if prescribed_profiles is not None:
        rho_input, ne_input, te_input, ti_input = prescribed_profiles
        base_grid = np.linspace(0.0, 1.0, 121)
        at_input_node = np.isclose(base_grid[:, None], rho_input, atol=1e-10, rtol=0).any(axis=1)
        rho_fixed = np.sort(np.r_[rho_input, base_grid[~at_input_node]])
        ne_r, te_fixed, ti_fixed = (np.interp(rho_fixed, rho_input, x)
                                    for x in (ne_input, te_input, ti_input))
        ne_bal, te_fixed_mean, ti_fixed_mean = (physics.profile_volume_average(x, rho_fixed)
                                               for x in (ne_r, te_fixed, ti_fixed))


    # Apply capture, prompt orbit loss and CX in that order.
    f_capture_list: list[float] = []
    f_orbit_loss_list: list[float] = []
    f_cx_loss_list: list[float] = []
    cx_f_particle_list: list[float] = []
    cx_gamma_list: list[float] = []
    cx_escape_list: list[float] = []
    cx_n0_list: list[float] = []
    useful_beams: list[BeamSpec] = []
    P_NB_total_w = 0.0
    P_capt_w = 0.0
    P_orbit_loss_w = 0.0
    P_useful_w = 0.0
    for beam_index, beam in enumerate(beams):
        f_capt, f_orbit = beam_source.fractions(beam_index)
        f_capture_list.append(f_capt)
        P_NB_total_w += beam.P_NB_W
        P_capt_i = f_capt * beam.P_NB_W
        P_capt_w += P_capt_i
        f_orbit_loss_list.append(f_orbit)
        P_after_orbit_i = P_capt_i * (1.0 - f_orbit)
        P_orbit_loss_w += P_capt_i - P_after_orbit_i

        if cx_loss_fraction_override is not None:
            cx_d = cx_loss_fraction_override[beam_index]
            f_cx = cx_d["f_cx_P"]
            cx_f_particle_list.append(cx_d.get("f_cx_N", 0.0))
            cx_gamma_list.append(cx_d.get("gamma_cx", 0.0))
            cx_escape_list.append(cx_d.get("escape_probability", 1.0))
            cx_n0_list.append(cx_d.get("n0_m3", 0.0))
        else:
            f_cx = config.cx_loss_fraction
            cx_f_particle_list.append(f_cx)
            cx_gamma_list.append(0.0)
            cx_escape_list.append(1.0)
            cx_n0_list.append(0.0)
        f_cx_loss_list.append(f_cx)
        P_useful_i = P_after_orbit_i * (1.0 - f_cx)
        P_useful_w += P_useful_i
        useful_beams.append(
            BeamSpec(
                Eb_keV=beam.Eb_keV, P_NB_W=P_useful_i, species=beam.species,
                tangent_R_m=beam.tangent_R_m, tangent_Z_m=beam.tangent_Z_m,
                shine_through_model=beam.shine_through_model,
                manual_shine_through_fraction=beam.manual_shine_through_fraction,
                co_current=beam.co_current, group=beam.group, width_m=beam.width_m, height_m=beam.height_m,
                vertical_angle_deg=beam.vertical_angle_deg,
            )
        )
    P_shine_w = P_NB_total_w - P_capt_w
    P_cx_loss_w = P_capt_w - P_orbit_loss_w - P_useful_w

    # Physics-based tau_E scalings (Kaye NSTX L-mode, IPB98(y,2)): both depend
    # only on Ip/Bt/ne0/geometry and the loss power P_loss (known after Step 0),
    # never on Te or Ti, so each is computed once, up front, and reused for
    # whichever channel(s) request it -- no fixed-point issue on either side
    # (unlike neoclassical tau_Ei). P_loss here is the captured, post-orbit,
    # post-CX beam power plus prescribed auxiliary heating (ECRH/ICRH); fusion
    # alpha heating is not included (it is closed by an outer fixed-point and is
    # not yet known at this point).
    p_loss_scaling_w = P_useful_w + aux_e_source_w + aux_i_source_w
    # Confinement enhancement over the chosen scaling (config.tauE_enhancement
    # = H - 1, default 0): tau_E = (1 + h) tau_scaling. Fixed tau_E and the
    # neoclassical ion channel are not affected.
    h_fac = 1.0 + max(float(config.tauE_enhancement), -0.99)
    if config.tau_Ee_mode == "kaye_nstx_lmode" or config.tau_Ei_mode == "kaye_nstx_lmode":
        kaye_lmode_tau_s = physics.kaye_nstx_lmode_confinement_time(
            Ip_A=config.Ip_MA * 1e6, Bt_T=config.Bt0, ne0_m3=ne_bal, P_loss_W=p_loss_scaling_w,
        ) * h_fac
        if config.tau_Ee_mode == "kaye_nstx_lmode":
            tau_E_s = kaye_lmode_tau_s
        if config.tau_Ei_mode == "kaye_nstx_lmode":
            tau_Ei_s = kaye_lmode_tau_s
    if config.tau_Ee_mode == "kaye_nstx_hmode" or config.tau_Ei_mode == "kaye_nstx_hmode":
        kaye_hmode_tau_s = physics.kaye_nstx_confinement_time(
            Ip_A=config.Ip_MA * 1e6, Bt_T=config.Bt0, ne0_m3=ne_bal, P_heat_W=p_loss_scaling_w,
        ) * h_fac
        if config.tau_Ee_mode == "kaye_nstx_hmode":
            tau_E_s = kaye_hmode_tau_s
        if config.tau_Ei_mode == "kaye_nstx_hmode":
            tau_Ei_s = kaye_hmode_tau_s
    if config.tau_Ee_mode == "iter98y2" or config.tau_Ei_mode == "iter98y2":
        iter98y2_tau_s = physics.iter98y2_confinement_time(
            Ip_MA=config.Ip_MA, Bt_T=config.Bt0, ne0_m3=ne_bal, P_heat_W=p_loss_scaling_w,
            R0_m=config.geometry.major_radius, minor_radius_m=config.geometry.minor_radius,
            elongation=config.geometry.elongation,
            M_eff_amu=config.mix_D * 2.0 + config.mix_T * 3.0 + config.mix_H * 1.0,
        ) * h_fac
        if config.tau_Ee_mode == "iter98y2":
            tau_E_s = iter98y2_tau_s
        if config.tau_Ei_mode == "iter98y2":
            tau_Ei_s = iter98y2_tau_s

    # Te-independent additive sources folded into the electron/ion balances:
    # extra_*_source_w is the fusion alpha term (closed by the caller's
    # fixed-point), aux_*_source_w is prescribed auxiliary heating (ECRH/ICRH).
    # The solvers only see the sum; the OperatingPoint reports them separately.
    ee_source_w = extra_e_source_w + aux_e_source_w
    ei_source_w = extra_i_source_w + aux_i_source_w

    # Deposition-weighted fast-ion model (profile_averaging only, 2026-10-05):
    # n_b(rho) = sum_j S_j h_j(rho) tau_s,j(n_e(rho), T_e(rho)), with S_j =
    # P_useful,j/(E_b e), h_j the confined birth rate per unit volume
    # The source supplies h_j with integral one on the equilibrium volume grid.
    nb_model = None
    heat_loss_model = None
    dl_of_te = None
    births_avg = None
    rho_g = None
    if useful_beams:
        rho_g = np.linspace(0.0, 1.0, 121)
        base = np.maximum(1.0 - rho_g ** 2, 0.0)
        n_shape, te_shape, ti_shape = base ** (2.0 * sh_n), base ** (2.0 * sh_te), base ** (2.0 * sh_ti)
        if prescribed_profiles is None:
            ne_r = ne_axis * n_shape
        else:
            rho_g = rho_fixed
        dep = [beam_source.profile(index, rho_g, V) for index in range(len(useful_beams))]
        births = [d[0] for d in dep]
        pitches = [d[1] for d in dep]
        rates = [b.P_NB_W / (b.Eb_keV * 1e3 * physics.E_CHARGE) for b in useful_beams]

        # Delayed orbit loss (config.delayed_loss_factor > 0): pitch-averaged
        # orbit-loss tables L(rho, E) per beam (T_e-independent, built once),
        # and the survival at each trial T_e (cached for the last T_e: the
        # n_b and heating evaluations of one solver step share it).
        dl_tables = None
        if config.delayed_loss_factor > 0.0 and config.enable_orbit_loss:
            dl_beta = [physics.pitch_scattering_beta(config.Zeff, config.mix_H, config.mix_D, config.mix_T,
                                                     b.species) for b in useful_beams]
            dl_tables = [np.stack([physics.isotropic_orbit_loss_probability(
                rho_g, b.Eb_keV * u * u, b.species, config.geometry, config.Bt0, config.Ip_MA,
                config.orbit_model, config.q0) for u in physics.DELAYED_LOSS_U], axis=1)
                for b in useful_beams]
        dl_cache: dict = {}

        def dl_of_te(Te_bal_keV: float):
            if dl_tables is None:
                return None
            key = float(Te_bal_keV)
            if key not in dl_cache:
                dl_cache.clear()
                te_r = Te_bal_keV * pk_te * te_shape if prescribed_profiles is None else te_fixed
                dl_cache[key] = [physics.delayed_loss_survival(t, b.Eb_keV, te_r, b.species, bt,
                                                               config.delayed_loss_factor)
                                 for t, b, bt in zip(dl_tables, useful_beams, dl_beta)]
            return dl_cache[key]

        def nb_profiles(Te_bal_keV: float) -> list:
            te_r = Te_bal_keV * pk_te * te_shape if prescribed_profiles is None else te_fixed
            dl = dl_of_te(Te_bal_keV)
            out = []
            for j, (b, h, S) in enumerate(zip(useful_beams, births, rates)):
                tau = np.array([physics.thermalization_time(float(n), float(t), b.Eb_keV, b.species)
                                if (n > 0.0 and t > 1.0e-4) else 0.0 for n, t in zip(ne_r, te_r)])
                if dl is not None:
                    tau = tau * dl[j]["tau_ratio"]
                out.append(S * h * tau)
            return out

        def births_avg(h, x) -> float:
            """Birth-weighted average of x(rho) for the deposition h(rho)."""
            w = physics.profile_volume_average(h, rho_g)
            return physics.profile_volume_average(h * x, rho_g) / w if w > 0.0 else 0.0

        def heat_loss_of_te(Te_bal_keV: float):
            dl = dl_of_te(Te_bal_keV)
            if dl is None:
                return None
            return [(births_avg(h, d["eps_e"]), births_avg(h, d["eps_i"])) for h, d in zip(births, dl)]

        if dl_tables is not None:
            heat_loss_model = heat_loss_of_te

        def nb_of_te(Te_bal_keV: float) -> float:
            return float(sum(physics.profile_volume_average(p, rho_g) for p in nb_profiles(Te_bal_keV)))

        def nb_of_te_flat(Te_bal_keV: float) -> float:
            """Flat 0-D n_b with the delayed orbit loss: the flat formula
            sum P tau_s(<n_e>, <T_e>)/(E e V) x the birth-averaged tau_eff/tau_S."""
            dl = dl_of_te(Te_bal_keV)
            return float(sum(
                b.P_NB_W * physics.thermalization_time(ne_bal, Te_bal_keV, b.Eb_keV, b.species)
                / (b.Eb_keV * 1e3 * physics.E_CHARGE * V) * births_avg(h, d["tau_ratio"])
                for b, h, d in zip(useful_beams, births, dl)))

        if config.profile_averaging:
            nb_model = nb_of_te
        elif dl_tables is not None:
            nb_model = nb_of_te_flat

    P_ei_w = 0.0
    if config.enable_equipartition and prescribed_profiles is None:
        # Coupled solve: Te and Ti (and hence P_e_w/P_i_w, which stay the
        # pure BEAM heating split -- P_ei_w is the separate equipartition
        # exchange) all come out of one nested-bisection call.
        Te_keV, Ti_keV, n_thermal, nb0_total, Le_list, Li_list, P_e_w, P_i_w, P_ei_w = \
            _solve_te_ti_coupled_keV(ne_bal, useful_beams, tau_E_s, tau_Ei_s, V, config,
                                     ee_source_w, ei_source_w, nb_of_te=nb_model,
                                     heat_loss_of_te=heat_loss_model)
    else:
        if prescribed_profiles is None:
            Te_keV = _solve_te_keV(ne_bal, useful_beams, tau_E_s, V, ee_source_w, heat_loss_model)
        else:
            Te_keV, Ti_keV = te_fixed_mean, ti_fixed_mean

        Le_list = []
        Li_list = []
        P_e_w = 0.0
        P_i_w = 0.0
        nb0_total = 0.0
        losses = heat_loss_model(Te_keV) if heat_loss_model is not None else None
        for j, beam in enumerate(useful_beams):
            Ec = physics.critical_energy_keV(Te_keV, beam.species)
            x = beam.Eb_keV / max(Ec, 1e-12)
            li = physics.ion_heating_fraction(x)
            le = 1.0 - li
            Li_list.append(li)
            Le_list.append(le)
            if losses is not None:
                P_e_w += (le - min(losses[j][0], le)) * beam.P_NB_W
                P_i_w += (li - min(losses[j][1], li)) * beam.P_NB_W
            else:
                P_e_w += le * beam.P_NB_W
                P_i_w += li * beam.P_NB_W
            tau_s = physics.thermalization_time(ne_bal, Te_keV, beam.Eb_keV, beam.species)
            nb0_total += beam.P_NB_W * tau_s / (beam.Eb_keV * 1e3 * physics.E_CHARGE * V)
        if nb_model is not None:
            nb0_total = nb_model(Te_keV)

        n_thermal = _n_sum_for_ne(ne_bal, config.Zeff) - nb0_total
        if prescribed_profiles is not None and config.enable_equipartition:
            P_ei_w = sum(physics.equipartition_power_w(
                fraction * max(n_thermal, 0.0), Te_keV, Ti_keV, ne_bal, species, V)
                for species, fraction in (("H", config.mix_H), ("D", config.mix_D), ("T", config.mix_T)))

    P_delayed_loss_w = 0.0
    f_dl_list: list[float] = []
    f_dl_N_list: list[float] = []
    dl_final = dl_of_te(Te_keV) if dl_of_te is not None else None
    if dl_final is not None:
        for j, (beam, (de, di)) in enumerate(zip(useful_beams, heat_loss_model(Te_keV))):
            Le_j, Li_j = Le_list[j], Li_list[j]
            f_j = min(de, Le_j) + min(di, Li_j)
            f_dl_list.append(f_j)
            f_dl_N_list.append(births_avg(births[j], dl_final[j]["f_lost_N"]))
            P_delayed_loss_w += f_j * beam.P_NB_W

    n_sum = _n_sum_for_ne(ne_bal, config.Zeff)
    if n_thermal <= 0.0:
        return OperatingPoint(
            ne0_m3=ne0_m3, feasible=False, Te_keV=Te_keV, nb0_m3=nb0_total,
            P_e_w=P_e_w, P_i_w=P_i_w, P_ei_w=P_ei_w, P_alpha_w=extra_e_source_w + extra_i_source_w,
            P_aux_e_w=aux_e_source_w, P_aux_i_w=aux_i_source_w,
            Le=Le_list, Li=Li_list,
            tau_E_s=tau_E_s, tau_Ei_s=tau_Ei_s,
            P_NB_total_w=P_NB_total_w, P_shine_w=P_shine_w, P_capt_w=P_capt_w, f_capture=f_capture_list,
            P_orbit_loss_w=P_orbit_loss_w, f_orbit_loss=f_orbit_loss_list,
            P_cx_loss_w=P_cx_loss_w, f_cx_loss=f_cx_loss_list, cx_f_particle=cx_f_particle_list,
            cx_gamma=cx_gamma_list, cx_escape_probability=cx_escape_list, cx_n0_m3=cx_n0_list,
            P_useful_w=P_useful_w,
            infeasible_reason=(
                f"n_thermal={n_thermal:.3e} <= 0: fast-ion density {nb0_total:.3e} m^-3 required to "
                f"sustain P_useful={P_useful_w/1e6:.3f} MW (of P_NB={P_NB_total_w/1e6:.3f} MW injected) "
                f"exceeds what charge neutrality allows at this n_e (n_sum={n_sum:.3e})"
            ),
        )

    if prescribed_profiles is None and not config.enable_equipartition:
        P_i_total_w = P_i_w + ei_source_w
        if config.tau_Ei_mode in ("neoclassical", "neoclassical_arbA"):
            Ti_keV, tau_Ei_s = _solve_ti_neoclassical_keV(P_i_total_w, n_thermal, V, config)
        else:
            Ti_keV = P_i_total_w * tau_Ei_s / (1.5 * n_thermal * 1e3 * physics.E_CHARGE * V)

    nD0 = config.mix_D * n_thermal
    nT0 = config.mix_T * n_thermal
    nH0 = config.mix_H * n_thermal

    # On-axis values for the fusion / pressure integrals. With profile_averaging
    # off, pk_n == pk_te == pk_ti == 1 so these equal the balance quantities
    # exactly and every result below is byte-identical to before.
    Te0_keV = Te_keV * pk_te
    Ti0_keV = Ti_keV * pk_ti
    if prescribed_profiles is not None:
        Te0_keV, Ti0_keV = te_input[0], ti_input[0]
    nD0_axis = nD0 * pk_n
    nT0_axis = nT0 * pk_n

    pf_thermal = physics.thermal_fusion_power(
        nD0_axis, nT0_axis, Ti0_keV, V, sh_n, sh_ti
    )

    # Bulk toroidal rotation (config.rotation_model): computed here, after
    # Te/Ti/n_thermal are known, since neither mode feeds back into the
    # energy balance -- only the beam-target reactivity below (via each
    # beam's own co/counter direction) sees v_phi, so no fixed-point/Picard
    # loop is needed (unlike the CX-loss physics modes, whose n0 depends on
    # Te *before* Te is solved).
    torque_total_Nm = 0.0
    if config.rotation_model == "manual":
        v_phi_m_s = config.manual_v_phi_m_s
    elif config.rotation_model == "momentum_balance":
        R0 = config.geometry.major_radius
        for beam in useful_beams:
            tR = beam.tangent_R_m if beam.tangent_R_m is not None else R0
            # inclined beam: only the horizontal velocity cos(alpha) v carries L_phi
            torque_total_Nm += physics.nbi_torque_Nm(
                beam.P_NB_W, beam.Eb_keV, beam.species, tR, beam.co_current) * math.cos(
                    math.radians(beam.vertical_angle_deg))
        rho_i_kg_m3 = (nD0_axis * physics.M_D + nT0_axis * physics.M_T
                       + nH0 * pk_n * physics.M_H)
        tau_phi_s = tau_Ei_s * config.tau_phi_over_tauEi
        v_phi_m_s = physics.toroidal_rotation_velocity_ms(
            torque_total_Nm, rho_i_kg_m3, R0, V, tau_phi_s)
    else:
        v_phi_m_s = 0.0

    pf_beam = 0.0
    pf_dd_beam = 0.0
    dd_beam_neutrons = 0.0
    nb0_per_beam: list[float] = []
    for beam in useful_beams:
        # Per-beam fast-ion density, recomputed (cheap) rather than stored,
        # to keep beam_target_fusion_power's existing per-beam signature.
        # beam.P_NB_W here is already the USEFUL power (Step 0: captured,
        # minus CX loss) -- only particles that survive both shine-through
        # and charge-exchange become fast ions.
        tau_s = physics.thermalization_time(ne_axis, Te0_keV, beam.Eb_keV, beam.species)
        nb0_i = beam.P_NB_W * tau_s / (beam.Eb_keV * 1e3 * physics.E_CHARGE * V)
        surv_0d = None
        if dl_final is not None:      # delayed orbit loss, birth-averaged (flat 0-D)
            jb = len(nb0_per_beam)
            nb0_i *= births_avg(births[jb], dl_final[jb]["tau_ratio"])
            surv_0d = physics.births_mean_survival(rho_g, births[jb], dl_final[jb])
        nb0_per_beam.append(nb0_i)
        # A non-D/T beam (e.g. hydrogen, added as a valid NBI species per an
        # explicit request) doesn't undergo D-T/D-D fusion at all -- skip
        # its beam-target contribution entirely rather than falling into
        # the "else" branch below, which would otherwise treat it as if it
        # were a tritium beam reacting with the deuterium target.
        # beam_target_fusion_power() itself has no species guard (it just
        # threads `species` through to a velocity/cross-section calculation
        # that happily returns a nonzero number for ANY species), so this
        # guard has to live here, at the one place that knows which species
        # are actually fusion fuel.
        if beam.species not in ("D", "T"):
            continue
        target_n = nT0_axis if beam.species == "D" else nD0_axis
        pf_beam += physics.beam_target_fusion_power(
            nb0_i, target_n, Te0_keV, beam.Eb_keV, V, beam.species,
            ne_axis, sh_n, sh_te,
            v_phi_m_s, beam.co_current, config.cm_energy_correction, survival=surv_0d,
        )
        # D-D beam-target: a fast D ion on the thermal-D population.
        if beam.species == "D" and nD0_axis > 0.0:
            p_dd, r_dd = physics.beam_target_dd_fusion_power(
                nb0_i, nD0_axis, Te0_keV, beam.Eb_keV, V,
                ne_axis, sh_n, sh_te,
                v_phi_m_s, beam.co_current, config.cm_energy_correction, survival=surv_0d,
            )
            pf_dd_beam += p_dd
            dd_beam_neutrons += r_dd
    pf_dd_thermal, dd_thermal_neutrons = physics.thermal_dd_fusion_power(
        nD0_axis, Ti0_keV, V, sh_n, sh_ti
    )

    # Deposition-weighted model: replace the shape-based integrals above with
    # local ones built from the actual profiles -- per-beam n_b(rho), thermal
    # fuel n_th(rho) = n_sum(rho) - n_b(rho) (locally depleted where the fast
    # ions sit), T_e(rho), T_i(rho).
    rho_out: list = []
    nb_out: list = []
    nfuel_out: list = []
    pth_out: list = []
    pbt_out: list = []
    ne_out: list = []
    te_out: list = []
    ti_out: list = []
    dep_rho_out: list = []
    birth_out: list = []
    pitch_out: list = []
    tau_ratio_out: list = []
    surv_u_out: list = []
    surv_p_out: list = []
    eps_e_out: list = []
    eps_i_out: list = []
    lost_n_out: list = []
    e_ratio_beam = [1.0] * len(useful_beams)
    if config.profile_averaging and nb_model is not None:
        nbp = nb_profiles(Te_keV)
        nb_tot = np.sum(nbp, axis=0)
        n_sum_r = _n_sum_for_ne(1.0, config.Zeff) * ne_r
        n_th_r = np.maximum(n_sum_r - nb_tot, 0.0)
        nD_r, nT_r = config.mix_D * n_th_r, config.mix_T * n_th_r
        te_r = Te_keV * pk_te * te_shape
        ti_r = Ti_keV * pk_ti * ti_shape
        if prescribed_profiles is not None:
            te_r, ti_r = te_fixed, ti_fixed
        pf_thermal, dens_th = physics.thermal_fusion_power_from_profiles(rho_g, nD_r, nT_r, ti_r, V)
        pf_dd_thermal, dd_thermal_neutrons, dens_ddth = physics.thermal_dd_fusion_power_from_profiles(
            rho_g, nD_r, ti_r, V)
        pf_beam = 0.0
        pf_dd_beam = 0.0
        dd_beam_neutrons = 0.0
        dens_bt = np.zeros_like(rho_g)
        nb0_per_beam = []
        for j, (b, nb_j) in enumerate(zip(useful_beams, nbp)):
            nb0_per_beam.append(physics.profile_volume_average(nb_j, rho_g))
            if b.species not in ("D", "T"):
                continue
            target = nT_r if b.species == "D" else nD_r
            surv = (None if dl_final is None else
                    [(uu, pp) for uu, pp in zip(dl_final[j]["u"], dl_final[j]["P"])])
            p, d = physics.beam_target_fusion_power_from_profiles(
                rho_g, nb_j, target, te_r, b.Eb_keV, b.species, V, v_phi_m_s, b.co_current,
                config.cm_energy_correction, surv)
            pf_beam += p
            dens_bt += d
            if b.species == "D":
                p_dd, r_dd, d_dd = physics.beam_target_dd_fusion_power_from_profiles(
                    rho_g, nb_j, nD_r, te_r, b.Eb_keV, V, v_phi_m_s, b.co_current,
                    config.cm_energy_correction, surv)
                pf_dd_beam += p_dd
                dd_beam_neutrons += r_dd
                dens_bt += d_dd
        rho_out, nb_out, nfuel_out = rho_g.tolist(), nb_tot.tolist(), n_th_r.tolist()
        pth_out, pbt_out = (dens_th + dens_ddth).tolist(), dens_bt.tolist()
        ne_out, te_out, ti_out = ne_r.tolist(), te_r.tolist(), ti_r.tolist()
    if rho_g is not None:
        dep_rho_out = rho_g.tolist()
        birth_out = [(S * h).tolist() for h, S in zip(births, rates)]
        pitch_out = [x.tolist() for x in pitches]
        if dl_final is not None:
            tau_ratio_out = [d["tau_ratio"].tolist() for d in dl_final]
            surv_u_out = [d["u"].tolist() for d in dl_final]
            surv_p_out = [d["P"].tolist() for d in dl_final]
            eps_e_out = [d["eps_e"].tolist() for d in dl_final]
            eps_i_out = [d["eps_i"].tolist() for d in dl_final]
            lost_n_out = [d["f_lost_N"].tolist() for d in dl_final]
            # survivors' mean energy relative to the no-loss slowing-down spectrum, n_b-weighted
            # (flat 0-D: weighted by h tau_eff, the shape of n_b at flat n_e, T_e)
            nb_w = nbp if config.profile_averaging else [h * d["tau_ratio"] for h, d in zip(births, dl_final)]
            e_ratio_beam = [physics.profile_volume_average(nb_j * d["e_ratio"], rho_g)
                            / max(physics.profile_volume_average(nb_j, rho_g), 1e-30)
                            for nb_j, d in zip(nb_w, dl_final)]

    # Beam-beam fusion (config.enable_beam_beam): the ONE pairwise reaction
    # between the first two beamlines (this project's tested scope) -- summed
    # over every pair of their energy components (BeamSpec.group), each pair
    # at its own energies. Off by default -- pf_bb_dt/pf_bb_dd/neutron_rate_bb
    # all stay 0.0.
    pf_bb_dt = 0.0
    pf_bb_dd = 0.0
    neutron_rate_bb = 0.0
    if config.enable_beam_beam and len(useful_beams) >= 2:
        groups = [j if b.group is None else b.group for j, b in enumerate(useful_beams)]
        lines = list(dict.fromkeys(groups))[:2]
        pairs = [(j, k) for j, gj in enumerate(groups) if gj == lines[0]
                 for k, gk in enumerate(groups) if len(lines) > 1 and gk == lines[1]]
        for j, k in pairs:
            b1, b2 = useful_beams[j], useful_beams[k]
            e1 = physics.average_fast_energy_keV(Te0_keV, b1.Eb_keV, b1.species) * e_ratio_beam[j]
            e2 = physics.average_fast_energy_keV(Te0_keV, b2.Eb_keV, b2.species) * e_ratio_beam[k]
            bb = physics.beam_beam_fusion_power(
                nb0_per_beam[j], e1, b1.species, b1.co_current,
                nb0_per_beam[k], e2, b2.species, b2.co_current,
                V, config.cm_energy_correction,
            )
            pf_bb_dt += bb["pf_dt_w"]
            pf_bb_dd += bb["pf_dd_w"]
            neutron_rate_bb += bb["neutron_rate_s"]

    pf_dt = pf_thermal + pf_beam + pf_bb_dt
    pf_dd = pf_dd_thermal + pf_dd_beam + pf_bb_dd
    pf_total = pf_dt + pf_dd
    # One 14 MeV neutron per D-T reaction, plus the D-D n-branch's 2.45 MeV
    # neutron -- split by thermal-thermal / beam-target / beam-beam so the
    # three can be reported (and plotted) separately; their sum is
    # neutron_rate exactly.
    neutron_rate_thermal = pf_thermal / physics.E_FUSION_J + dd_thermal_neutrons
    neutron_rate_beam = pf_beam / physics.E_FUSION_J + dd_beam_neutrons
    neutron_rate = neutron_rate_thermal + neutron_rate_beam + neutron_rate_bb

    # Diagnostics -- reported, never enforced (see TokamakConfig docstring).
    # P_useful_w==0 (e.g. cx_loss_fraction=1.0, or ne0 low enough that
    # shine-through captures ~nothing) means nb0_total==0 too, so u_fast
    # will be 0 regardless of avg_fast_energy -- guard the division rather
    # than let a real (if extreme) input raise.
    if P_useful_w > 0.0:
        avg_fast_energy = sum(
            physics.average_fast_energy_keV(Te_keV, beam.Eb_keV, beam.species) * (beam.P_NB_W / P_useful_w)
            * e_ratio_beam[j]
            for j, beam in enumerate(useful_beams)
        )
    else:
        avg_fast_energy = 0.0
    n_thermal_axis = n_thermal * pk_n
    pressure_pa = physics.compute_pressure(
        ne_axis, n_thermal_axis, nb0_total, Te0_keV, Ti0_keV, config.fast_ion_mean_pitch2, avg_fast_energy,
        sh_n, sh_te, temperature_peaking_i=sh_ti,
    )
    beta_t = physics.compute_beta_t(pressure_pa, config.Bt0)
    # Second bounding case, always computed (not config-gated): pitch2=1.0, a purely parallel/passing
    # fast-ion population -- p_fast=(1-1)*u_fast=0, so the fast-ion term drops out of the pressure sum
    # entirely. Reuses compute_pressure/compute_beta_t exactly as-is, just called again with a different
    # pitch2 -- no new physics, and Te/Ti/n_thermal etc. don't depend on this choice at all.
    pressure_anisotropic_pa = physics.compute_pressure(
        ne_axis, n_thermal_axis, nb0_total, Te0_keV, Ti0_keV, 1.0, avg_fast_energy,
        sh_n, sh_te, temperature_peaking_i=sh_ti,
    )
    beta_t_anisotropic = physics.compute_beta_t(pressure_anisotropic_pa, config.Bt0)
    u_thermal = physics.thermal_energy_density(
        ne_axis, n_thermal_axis, Te0_keV, Ti0_keV, sh_n, sh_te,
        temperature_peaking_i=sh_ti,
    )
    u_fast = physics.fast_ion_energy_density(nb0_total, avg_fast_energy)
    if prescribed_profiles is not None:
        u_thermal = 1.5 * 1e3 * physics.E_CHARGE * physics.profile_volume_average(
            ne_r * te_fixed + n_th_r * ti_fixed, rho_fixed)
        pressure_anisotropic_pa = (2.0 / 3.0) * u_thermal
        pressure_pa = pressure_anisotropic_pa + (1.0 - config.fast_ion_mean_pitch2) * u_fast
        beta_t = physics.compute_beta_t(pressure_pa, config.Bt0)
        beta_t_anisotropic = physics.compute_beta_t(pressure_anisotropic_pa, config.Bt0)
    R = u_fast / u_thermal if u_thermal > 0.0 else float("inf")

    return OperatingPoint(
        ne0_m3=ne0_m3, feasible=True, Te_keV=Te_keV, Ti_keV=Ti_keV,
        nb0_m3=nb0_total, nD0_m3=nD0, nT0_m3=nT0, nH0_m3=nH0, n_thermal_m3=n_thermal,
        n_thermal_fraction=n_thermal / n_sum,
        P_e_w=P_e_w, P_i_w=P_i_w, P_ei_w=P_ei_w, P_alpha_w=extra_e_source_w + extra_i_source_w,
            P_aux_e_w=aux_e_source_w, P_aux_i_w=aux_i_source_w,
        Le=Le_list, Li=Li_list,
        P_NB_total_w=P_NB_total_w, P_shine_w=P_shine_w, P_capt_w=P_capt_w, f_capture=f_capture_list,
        P_orbit_loss_w=P_orbit_loss_w, f_orbit_loss=f_orbit_loss_list,
        P_cx_loss_w=P_cx_loss_w, f_cx_loss=f_cx_loss_list, cx_f_particle=cx_f_particle_list,
        cx_gamma=cx_gamma_list, cx_escape_probability=cx_escape_list, cx_n0_m3=cx_n0_list,
        P_useful_w=P_useful_w,
        P_delayed_loss_w=P_delayed_loss_w, f_delayed_loss=f_dl_list, f_delayed_loss_N=f_dl_N_list,
        pf_thermal_w=pf_thermal, pf_beam_w=pf_beam, pf_dt_w=pf_dt,
        pf_dd_thermal_w=pf_dd_thermal, pf_dd_beam_w=pf_dd_beam, pf_dd_w=pf_dd,
        pf_total_w=pf_total, neutron_rate_s=neutron_rate,
        neutron_rate_thermal_s=neutron_rate_thermal, neutron_rate_beam_s=neutron_rate_beam,
        neutron_rate_bb_s=neutron_rate_bb, pf_bb_dt_w=pf_bb_dt, pf_bb_dd_w=pf_bb_dd,
        v_phi_m_s=v_phi_m_s, torque_total_Nm=torque_total_Nm,
        Te0_keV=Te0_keV, Ti0_keV=Ti0_keV,
        pressure_pa=pressure_pa, beta_t=beta_t,
        pressure_anisotropic_pa=pressure_anisotropic_pa, beta_t_anisotropic=beta_t_anisotropic,
        avg_fast_energy_keV=avg_fast_energy, R_fast_thermal=R, tau_E_s=tau_E_s, tau_Ei_s=tau_Ei_s,
        rho_profile=rho_out, nb_profile_m3=nb_out, n_fuel_profile_m3=nfuel_out,
        pf_thermal_profile_wm3=pth_out, pf_beam_profile_wm3=pbt_out,
        ne_profile_m3=ne_out, Te_profile_keV=te_out, Ti_profile_keV=ti_out,
        deposition_rho=dep_rho_out, beam_birth_profiles_m3s=birth_out, beam_pitch_profiles=pitch_out,
        beam_tau_ratio_profiles=tau_ratio_out, beam_survival_u=surv_u_out, beam_survival_P=surv_p_out,
        beam_dl_eps_e_profiles=eps_e_out, beam_dl_eps_i_profiles=eps_i_out, beam_dl_lost_N_profiles=lost_n_out,
    )
