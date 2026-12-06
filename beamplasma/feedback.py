"""Conservative source diagnostics for one fixed-boundary profile step."""

import numpy as np
from hotjass import physics


def _weights(coordinates):
    delta = np.diff(coordinates)
    return 0.5 * (np.r_[0, delta] + np.r_[delta, 0])


def _finite_json(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            return np.where(np.isfinite(value), value, None).tolist()
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    return value


def _field_grid(model, *, refinement=1):
    if type(refinement) is not int or refinement < 1:
        raise ValueError("Field-grid refinement must be a positive integer.")
    eq = model.equilibrium
    edge_r, edge_z = eq.boundary.contour()
    if hasattr(eq, "r_m"):
        r, z = eq.r_m, eq.z_m
        provenance = "prescribed" if model.provider == "geqdsk" else "solved"
        sampling = "provider_grid"
    else:
        r0, r1, z0, z1 = eq.boundary.bounds
        r, z = np.linspace(r0, r1, 129), np.linspace(z0, z1, 129)
        provenance, sampling = "reconstructed", "sampled_analytic_field"
    if refinement > 1:
        r, z = (np.interp(np.linspace(0, len(axis) - 1, (len(axis) - 1) * refinement + 1),
                          np.arange(len(axis)), axis) for axis in (r, z))
        sampling += "_refined"
    rr, zz = np.meshgrid(r, z)
    inside = eq.boundary.contains(rr, zz)
    trace_rho = eq.rho(rr, zz)
    valid = inside & np.isfinite(trace_rho)
    rho_volume = np.where(valid, model.volume_radius(trace_rho), np.nan)
    br, bphi, bz, flux = (np.full(rr.shape, np.nan) for _ in range(4))
    br[valid], bphi[valid], bz[valid] = eq.field_at_rho(rr[valid], zz[valid], trace_rho[valid])
    flux[valid] = eq.psi(rr[valid], zz[valid])
    return {
        "r_m": r, "z_m": z, "axis_order": ["Z", "R"], "sample_location": "nodes",
        "sampling": sampling, "inside_lcfs": inside, "field_valid": valid, "provenance": provenance,
        "axis_m": list(eq.axis), "lcfs": {"r_m": edge_r, "z_m": edge_z},
        "psi_Wb_per_rad": flux, "B_R_T": br, "B_phi_T": bphi, "B_Z_T": bz,
        "rho_volume": rho_volume, "trace_rho": trace_rho,
    }


def _beam_shells(source, op):
    rows = []
    for i, (beam, trace) in enumerate(source.components):
        energy = beam.Eb_keV * 1e3 * physics.E_CHARGE
        effective_capture = beam.P_NB_W * op.f_capture[i]
        scale = effective_capture / trace.captured_w if trace.captured_w > 0 else 0.0
        rows.append({
            "component_index": i, "beamline_index": beam.group, "species": beam.species,
            "energy_J": energy, "injected_W": trace.injected_w, "transmitted_W": trace.transmitted_w,
            "intercepted_W": trace.intercepted_w, "traced_raw_birth_s": trace.raw_absorbed_w / energy,
            "solver_raw_birth_s": trace.raw_absorbed_w * scale / energy,
            "solver_post_prompt_birth_s": trace.absorbed_w * scale / energy,
            "capture_scale": scale, "cx_loss_power_fraction": op.f_cx_loss[i],
            "trace_power_residual_W": trace.injected_w - trace.transmitted_w - trace.intercepted_w
            - float(trace.raw_absorbed_w.sum()),
        })
    return rows


def _radial_sources(model, op):
    rho = np.asarray(op.deposition_rho)
    volume_weights = _weights(rho) * (2 * model.plasma_volume() * rho)
    births = np.asarray(op.beam_birth_profiles_m3s)
    beams = model._beam_specs()
    energy_j = np.array([beam.Eb_keV * 1e3 * physics.E_CHARGE for beam in beams])
    confined = births * energy_j[:, None]
    thermalizing = (births * (1 - np.clip(op.beam_dl_lost_N_profiles, 0, 1))
                    if op.beam_dl_lost_N_profiles else births)
    # The coupled solver may already include delayed loss in op.Le/Li.
    # Recover the nominal partition before subtracting the local loss once.
    ion_share = np.array([physics.ion_heating_fraction(
        beam.Eb_keV / max(physics.critical_energy_keV(op.Te_keV, beam.species), 1e-12))
        for beam in beams])
    heating = {}
    for key, share, delayed, target in (
        ("electron", 1 - ion_share, op.beam_dl_eps_e_profiles, op.P_e_w),
        ("ion", ion_share, op.beam_dl_eps_i_profiles, op.P_i_w),
    ):
        fractions = np.asarray(share)[:, None]
        if len(delayed):
            fractions = fractions - np.asarray(delayed)
        density = np.sum(confined * np.maximum(fractions, 0.0), axis=0)
        integral = np.dot(density, volume_weights)
        if target > 0 and integral <= 0:
            # The scalar balance still defines the channel total. Use the
            # confined-birth shape if delayed channels make the split unusable.
            density = confined.sum(axis=0)
            integral = np.dot(density, volume_weights)
        density = density * (target / integral) if integral > 0 else density
        heating[key] = {"density_W_m3": density, "target_W": target,
                        "integral_residual_W": float(np.dot(density, volume_weights) - target),
                        "provenance": "reconstructed"}
    return {
        "rho_volume": rho, "volume_weight_m3": volume_weights, "sample_location": "nodes",
        "confined_birth_density_m3_s": births, "confined_birth_power_density_W_m3": confined,
        "thermalizing_birth_density_m3_s": thermalizing,
        "birth_provenance": "reconstructed", "heating": heating,
        "confined_birth_power_residual_W": float(np.sum(confined @ volume_weights) - op.P_useful_w),
    }


def _pressure(model, op, field):
    rho = np.asarray(op.rho_profile or op.deposition_rho)
    if op.rho_profile:
        ne, te, fuel, ti, nb = map(np.asarray, (op.ne_profile_m3, op.Te_profile_keV,
                                                op.n_fuel_profile_m3, op.Ti_profile_keV, op.nb_profile_m3))
    else:
        ne, te, fuel, ti, nb = (np.full_like(rho, value) for value in
                               (op.ne0_m3, op.Te_keV, op.n_thermal_m3, op.Ti_keV, op.nb0_m3))
    conversion = 1e3 * physics.E_CHARGE
    thermal = conversion * (ne * te + fuel * ti)
    pitch2 = model._tokamak_config().fast_ion_mean_pitch2
    fast = (1 - pitch2) * nb * op.avg_fast_energy_keV * conversion
    valid = field["field_valid"]
    total_map = np.zeros_like(field["rho_volume"])
    total_map[valid] = np.interp(field["rho_volume"][valid], rho, thermal + fast)
    return {"rho_volume": rho, "volume_weight_m3": _weights(rho) * (2 * model.plasma_volume() * rho),
            "thermal_Pa": thermal, "fast_scalar_Pa": fast,
            "total_scalar_Pa": thermal + fast, "provenance": "reconstructed",
            "map_total_scalar_Pa": total_map, "map_grid": "field", "outside_lcfs_fill_Pa": 0.0,
            "model": "thermal fuel pressure plus reduced scalar fast-ion pressure using mean fast energy"}


def _current_feedback(model, field, current, data):
    sign = model.plasma.ip_sign
    rho = field["rho_volume"]
    mask = field["field_valid"]
    area = np.outer(_weights(field["z_m"]), _weights(field["r_m"]))
    active_area = area[mask].sum()

    def reconstruct(radial, density, total):
        grid = np.zeros_like(area)
        grid[mask] = sign * np.interp(rho[mask], radial, density)
        # Enforce the reported signed current on this exported map quadrature.
        grid[mask] += (sign * total - np.sum(grid * area)) / active_area
        return grid

    j_nb = reconstruct(data["rho_nb"], current.j_nb, current.I_nb_A)
    j_bs = reconstruct(data["rho_bs"], data["j_bs_A_m2"], current.I_bs_A)
    return {
        "radial": {
            "frame": "co-current_positive", "provenance": "reconstructed",
            "rho_nb": data["rho_nb"], "area_nb_m2": data["area_nb_m2"],
            "j_nb_A_m2": np.asarray(current.j_nb),
            "rho_bs": data["rho_bs"], "area_bs_m2": data["area_bs_m2"],
            "j_bs_A_m2": data["j_bs_A_m2"],
            "I_nb_A": current.I_nb_A, "I_bs_A": current.I_bs_A, "I_ind_A": current.I_ind_A,
            "I_p_A": current.I_p_A,
        },
        "map": {
            "r_m": field["r_m"], "z_m": field["z_m"], "axis_order": ["Z", "R"],
            "sample_location": "nodes", "provenance": "reconstructed",
            "frame": "positive_counterclockwise_viewed_from_above",
            "reconstruction": "flux-surface projection with an additive current-integral correction",
            "area_weight_m2": area, "inside_lcfs": field["inside_lcfs"],
            "j_nb_A_m2": j_nb, "j_bs_A_m2": j_bs, "j_non_inductive_A_m2": j_nb + j_bs,
        },
    }


def profile_feedback(model, op, current, source, current_data, projection):
    field = _field_grid(model)
    trace_edges = model.trace.edges
    rho_edges = model.volume_radius(trace_edges)
    result = {
        "schema_version": 1, "field": field, "projection": projection,
        "shells": {
            "trace_coordinate": model.equilibrium.radial_coordinate,
            "trace_edges": trace_edges, "rho_volume_edges": rho_edges,
            "volume_m3": model.trace.shell_volume_m3,
            "poloidal_area_m2": np.diff(model.current_surfaces.enclosed_poloidal_area(rho_edges)),
            "provenance": "reconstructed",
        },
        "beam_shells": _beam_shells(source, op),
        "beam_shells_provenance": {"traced": "solved", "solver_scaled": "reconstructed"},
    }
    if op.feasible and op.deposition_rho:
        result.update(radial_sources=_radial_sources(model, op), pressure=_pressure(model, op, field))
    if current is not None:
        result["current"] = _current_feedback(model, field, current, current_data)
    return _finite_json(result)
