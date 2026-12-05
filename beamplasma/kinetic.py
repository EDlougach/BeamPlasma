"""Weighted raw ionization handoff for a separate fast-ion orbit calculation."""

import numpy as np
from hotjass import physics

SPECIES_MASS_KG = {"H": physics.M_H, "D": physics.M_D, "T": physics.M_T}
COLUMNS = ("R_m", "phi_rad", "Z_m", "v_R_m_s", "v_phi_m_s", "v_Z_m_s",
           "pitch_along_B", "birth_rate_s")
WEIGHT_BASIS = "steady_birth_rate_particles_per_second"


def birth_handoff(model, op, source, max_markers):
    if type(max_markers) is not int or not 1 <= max_markers <= 10000:
        raise ValueError("max_markers_per_component must be an integer from 1 to 10000")
    components = []
    for index, (beam, trace) in enumerate(source.components):
        energy = beam.Eb_keV * 1e3 * physics.E_CHARGE
        total = beam.P_NB_W * op.f_capture[index] / energy
        native = trace.birth_markers
        markers = []
        if total > 0:
            if native is None:
                raise ValueError("Positive solver capture has no traced ionization samples")
            rates = native[:, -1]
            if len(native) > max_markers:
                cumulative = np.cumsum(rates)
                quantiles = (np.arange(max_markers) + 0.5) * cumulative[-1] / max_markers
                locations = np.searchsorted(cumulative, quantiles)
                native = native[locations]
                weights = np.full(max_markers, total / max_markers)
            else:
                weights = rates * (total / rates.sum())
            r, z = native[:, :2].T
            velocity = native[:, 2:5] * np.sqrt(2 * energy / SPECIES_MASS_KG[beam.species])
            magnetic = np.asarray(model.equilibrium.field(r, z)).T
            norm = np.linalg.norm(magnetic, axis=1)
            if np.any(~np.isfinite(norm) | (norm <= 0)):
                raise ValueError("A birth sample has no finite nonzero magnetic field")
            pitch = np.sum(velocity * magnetic, axis=1) / (np.linalg.norm(velocity, axis=1) * norm)
            markers = np.column_stack((r, np.zeros(len(r)), z, velocity, np.clip(pitch, -1, 1),
                                       weights)).tolist()
        components.append({"component_id": f"component.{index + 1}", "beamline_index": beam.group,
                           "species": beam.species, "mass_kg": SPECIES_MASS_KG[beam.species],
                           "charge_C": physics.E_CHARGE, "energy_J": energy,
                           "raw_birth_rate_s": total, "markers": markers})
    return {
        "format": "beamplasma-kinetic-births", "schema_version": 1,
        "columns": list(COLUMNS), "weight_basis": WEIGHT_BASIS,
        "source": "ray_segment_midpoints_before_prompt_CX_and_delayed_loss_scaled_to_solver_capture",
        "sampling": "native_segments_or_deterministic_systematic_weighted_resampling",
        "components": components,
    }
