"""Reduced current diagnostics adapted from hotjass v0.9.0 (Apache-2.0).

Use the selected equilibrium's q, poloidal field and shell area. See
HOTJASS-LICENSE for the upstream license.
"""

# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np
from hotjass import physics
from hotjass.current import CurrentDrive, _MASS_NUMBER_C, _pitch_integral, _sauter_coefficients


def _integrate(values, rho, surfaces):
    area = surfaces.enclosed_poloidal_area(rho)
    return float(np.dot(0.5 * (values[1:] + values[:-1]), np.diff(area)))


def current_drive(config, beams, op, surfaces, *, capture=None, tabulated=False) -> CurrentDrive | None:
    """Evaluate the reduced Cordey and Sauter formulas on the selected surfaces."""
    if not getattr(op, "feasible", False):
        return None
    flat = not (op.rho_profile and op.ne_profile_m3)
    if flat and not (getattr(op, "deposition_rho", None) and op.beam_birth_profiles_m3s):
        return None
    geo = config.geometry
    a, R0, kappa = geo.minor_radius, geo.major_radius, geo.elongation
    Zeff = max(float(config.Zeff), 1.0)
    if flat:      # flat 0-D: uniform n_e, T_e, T_i, fuel at the 0-D solve's values
        rho = np.asarray(op.deposition_rho, dtype=float)
        ne = np.full_like(rho, max(op.ne0_m3, 1.0e10))
        te = np.full_like(rho, max(op.Te_keV, 0.01))
        ti = np.full_like(rho, max(op.Ti_keV or 0.0, 0.01))
        n_fuel = np.full_like(rho, op.n_thermal_m3)
    else:
        rho = np.asarray(op.rho_profile, dtype=float)
        ne = np.maximum(np.asarray(op.ne_profile_m3, dtype=float), 1.0e10)
        te = np.maximum(np.asarray(op.Te_profile_keV, dtype=float), 0.01)
        ti = np.maximum(np.asarray(op.Ti_profile_keV, dtype=float), 0.01)
        n_fuel = np.asarray(op.n_fuel_profile_m3, dtype=float)
    _ne1, nc1 = physics.compute_charge_neutrality(1.0, Zeff)
    n_c = (nc1 / _ne1) * ne                                  # carbon-like impurity
    mD, mT, mH = float(config.mix_D), float(config.mix_T), float(config.mix_H)
    nD, nT, nH = mD * n_fuel, mT * n_fuel, mH * n_fuel
    Zc = physics.Z_IMPURITY
    eps = np.clip(surfaces.half_width(rho) / R0, 0.0, 0.999)

    # ---------------- NBCD ----------------
    zh = (nH + nD / 2.0 + nT / 3.0 + n_c * Zc ** 2 / _MASS_NUMBER_C) / ne        # sum n Z^2 / (n_e A)
    G = np.clip((1.55 + 0.85 / Zeff) * np.sqrt(eps) - (0.20 + 1.55 / Zeff) * eps, 0.0, 1.0)
    shield = 1.0 - (1.0 / Zeff) * (1.0 - G)
    j_fast, j_nb, I_beam, eta_beam = [], [], [], []
    nline = float(np.trapezoid(ne, rho)) if hasattr(np, "trapezoid") else float(np.trapz(ne, rho))
    beta_out = np.zeros_like(rho)
    for k, b in enumerate(beams):
        if k >= len(op.beam_birth_profiles_m3s):
            break
        src = np.asarray(op.beam_birth_profiles_m3s[k], dtype=float)
        xi0 = np.asarray(op.beam_pitch_profiles[k], dtype=float)
        Ab = physics.beam_mass_number(b.species)
        vb = float(physics.beam_velocity(b.Eb_keV, b.species))
        tau_s = np.array([physics.slowing_down_time(float(n), float(t), b.species) for n, t in zip(ne, te)])
        Ec = 14.8 * Ab * te * zh ** (2.0 / 3.0)
        uc3 = (Ec / b.Eb_keV) ** 1.5
        zbar = (nH * Ab + nD * Ab / 2.0 + nT * Ab / 3.0 + n_c * Zc ** 2 * Ab / _MASS_NUMBER_C) / ne
        beta = Zeff / np.maximum(zbar, 1e-6)
        if k == 0:
            beta_out = beta
        surv = None
        if k < len(getattr(op, "beam_survival_P", [])):
            surv = (op.beam_survival_u[k], op.beam_survival_P[k])
        jf = physics.E_CHARGE * src * tau_s * vb * xi0 * _pitch_integral(uc3, beta, survival=surv)
        jn = jf * shield
        I_k = _integrate(jn, rho, surfaces)
        j_fast.append(jf)
        j_nb.append(jn)
        I_beam.append(I_k)
        eta_beam.append(I_k * R0 * nline * 1e-20 / b.P_NB_W if b.P_NB_W > 0.0 else 0.0)
    jnb_tot = np.sum(j_nb, axis=0) if j_nb else np.zeros_like(rho)
    I_nb = float(sum(I_beam))
    P_inj = sum(b.P_NB_W for b in beams)
    eta = I_nb * R0 * nline * 1e-20 / P_inj if P_inj > 0.0 else 0.0

    # ---------------- bootstrap (Sauter) ----------------
    Ip = config.Ip_MA * 1e6
    q0, q_edge = float(surfaces.q(0.0)), surfaces.q95
    q_cyl = physics.safety_factor_cyl_edge(config.Ip_MA, config.Bt0, R0, a, kappa)
    keV = 1.0e3 * physics.E_CHARGE

    # Analytic profile shapes of the solve, X(rho) = X(0) (1-rho^2)^(2p):
    # the gradients of the low-peaking shapes (2p < 1) diverge at rho = 1,
    # so a finite-difference gradient on the solver's grid would make the
    # edge bootstrap grid-dependent. Gradients are taken analytically and
    # the current integrated on a fine grid clustered at the edge (the
    # integrand stays finite there: nu* -> infinity as T -> 0).
    p_n = 0.0 if flat else max(config.density_peaking, 0.0)        # flat 0-D: no gradients,
    p_te = 0.0 if flat else max(config.temperature_peaking, 0.0)    # j_bs = 0 exactly
    p_ti = p_te if (flat or config.temperature_peaking_i < 0.0) else max(config.temperature_peaking_i, 0.0)
    ne0_, te0_, ti0_ = ne[0], te[0], ti[0]
    nsum_per_ne = 1.0 / _ne1
    nc_per_ne = nc1 / _ne1
    nb_c = np.maximum(nsum_per_ne * ne - n_fuel, 0.0)      # fast ions on the solver grid
    dnb_c = np.gradient(nb_c, rho)

    def shape(r, pk):
        b = np.maximum(1.0 - r ** 2, 1e-12)
        return b ** (2.0 * pk), -4.0 * pk * r * b ** (2.0 * pk - 1.0)

    def tabulated_profile(r, values):
        interval = np.clip(np.searchsorted(rho, r, side="right") - 1, 0, len(rho) - 2)
        return np.interp(r, rho, values), np.diff(values)[interval] / np.diff(rho)[interval]

    def bootstrap(r):
        sn, dsn = shape(r, p_n)
        ste, dste = shape(r, p_te)
        sti, dsti = shape(r, p_ti)
        ne_r, dne = ne0_ * sn, ne0_ * dsn
        te_r, dte = np.maximum(te0_ * ste, 0.01), te0_ * dste
        ti_r, dti = np.maximum(ti0_ * sti, 0.01), ti0_ * dsti
        if tabulated:
            ne_r, dne = tabulated_profile(r, np.asarray(op.ne_profile_m3))
            te_r, dte = tabulated_profile(r, np.asarray(op.Te_profile_keV))
            ti_r, dti = tabulated_profile(r, np.asarray(op.Ti_profile_keV))
            te_r, ti_r = np.maximum(te_r, 0.01), np.maximum(ti_r, 0.01)
        nb_r, dnb = np.interp(r, rho, nb_c), np.interp(r, rho, dnb_c)
        n_main = np.maximum(nsum_per_ne * ne_r - nb_r, 1.0e10)     # thermal D + T
        ni = n_main + nc_per_ne * ne_r                             # all thermal ions
        dni = (nsum_per_ne + nc_per_ne) * dne - dnb
        rr = np.maximum(r, 1e-4)
        q = surfaces.q(rr)
        bp = surfaces.poloidal_field(rr)
        eps_r = np.clip(surfaces.half_width(rr) / R0, 1e-4, 0.999)
        ft = np.array([physics.trapped_particle_fraction(float(e)) for e in eps_r])
        te_ev, ti_ev = te_r * 1e3, ti_r * 1e3
        ne_s = np.maximum(ne_r, 1.0e10)
        lnle = 31.3 - np.log(np.sqrt(ne_s) / te_ev)
        lnli = 30.0 - np.log(np.sqrt(n_main) / ti_ev ** 1.5)
        nue = 6.921e-18 * q * R0 * ne_s * Zeff * lnle / (te_ev ** 2 * eps_r ** 1.5)
        nui = 4.90e-18 * q * R0 * n_main * lnli / (ti_ev ** 2 * eps_r ** 1.5)
        L31, L32, L34, alpha = _sauter_coefficients(ft, nue, nui, Zeff)
        radial_scale = np.maximum(surfaces.half_width_gradient(rr), 1e-6)
        dp = (dne * te_r + ne_r * dte + dni * ti_r + ni * dti) * keV / radial_scale
        j = -(L31 * dp + L32 * ne_r * dte * keV / radial_scale
              + L34 * alpha * ni * dti * keV / radial_scale) / np.maximum(bp, 1e-9)
        j = np.where(np.isfinite(j) & (r < 1.0), j, 0.0)
        return j, q, nue

    r_f = np.sin(np.linspace(0.0, 0.5 * math.pi, 4001))       # clustered at rho = 1
    jbs_f, _q, _n = bootstrap(r_f)
    I_bs = _integrate(jbs_f, r_f, surfaces)
    jbs, q, nue = bootstrap(rho)
    jbs[0] = jbs[1] if len(jbs) > 1 else 0.0
    if flat:                    # no gradients: exactly zero, not round-off
        I_bs, jbs = 0.0, np.zeros_like(jbs)
    q[0] = q0
    if capture is not None:
        capture.update(rho_nb=rho, area_nb_m2=surfaces.enclosed_poloidal_area(rho),
                       rho_bs=r_f, area_bs_m2=surfaces.enclosed_poloidal_area(r_f),
                       j_bs_A_m2=np.zeros_like(jbs_f) if flat else jbs_f)

    return CurrentDrive(
        rho=rho.tolist(),
        j_nb_per_beam=[x.tolist() for x in j_nb], j_fast_per_beam=[x.tolist() for x in j_fast],
        j_nb=jnb_tot.tolist(), j_bs=jbs.tolist(), shielding=shield.tolist(), q=q.tolist(),
        nu_star_e=nue.tolist(), I_nb_per_beam_A=I_beam, I_nb_A=I_nb, I_bs_A=I_bs, I_p_A=Ip,
        I_ind_A=Ip - I_nb - I_bs, f_ni=(I_nb + I_bs) / Ip, f_bs=I_bs / Ip,
        eta_cd=eta, eta_cd_per_beam=eta_beam, n_line_m3=nline, q0=q0, q_edge=q_edge, q_cyl=q_cyl, nu_j=None,
        beta_scatter=beta_out.tolist(),
    )
