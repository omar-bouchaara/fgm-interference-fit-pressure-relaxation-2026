"""Reproduce the Fukui endpoint-anchored hub case using the manuscript solver."""

import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

import creep_solver as solver

HUB_INNER_MPA = 81_500.0
HUB_OUTER_MPA = 100_800.0
HUB_BORE, HUB_RIM = solver.RADII[1]
HUB_BETA = np.log(HUB_OUTER_MPA / HUB_INNER_MPA) / np.log(HUB_RIM / HUB_BORE)


class SpecimenBody(solver.Body):
    """Use a hub-specific inner modulus in the existing power-law elasticity."""

    def moduli(self, r):
        moduli = super().moduli(r)
        if self.k == 0:
            return moduli
        return tuple(modulus * (HUB_INNER_MPA / solver.E0) for modulus in moduli)


def run_case(beta, nodes, divisions, method="green"):
    with patch.object(solver, "Body", SpecimenBody):
        return solver.run(family=1, design=(0.0, beta), N=nodes,
                          steps=solver.DECADES * divisions, method=method)


def main():
    output = Path.cwd() / "exports"
    output.mkdir(exist_ok=True)
    hub = SpecimenBody(1, HUB_BETA, 1, 80)
    young_mpa = 2 * (1 + solver.NU) * hub.mu
    np.testing.assert_allclose(young_mpa[[0, -1]], [HUB_INNER_MPA, HUB_OUTER_MPA])
    shaft = SpecimenBody(0, 0.0, 1, 80)
    np.testing.assert_allclose(2 * (1 + solver.NU) * shaft.mu, 210_000)
    for body in (hub, shaft):
        np.testing.assert_allclose(body.B[[0, -1]], [1e-16, 1e-17], rtol=1e-12, atol=0)
        assert body.n == 4

    production = run_case(HUB_BETA, 80, 24)
    refined = run_case(HUB_BETA, 120, 48)
    strong = run_case(HUB_BETA, 120, 48, "strong2")
    uniform = run_case(0.0, 80, 24)
    np.testing.assert_allclose(production["t"], refined["t"][::2], atol=0)
    np.testing.assert_array_equal(refined["t"], strong["t"])
    np.testing.assert_array_equal(uniform["t"], production["t"])
    refinement_mpa = np.max(np.abs(production["p"] - refined["p"][::2]))
    strong_difference_mpa = np.max(np.abs(strong["p"] - refined["p"]))
    for result in (production, refined, strong, uniform):
        assert np.all(np.isfinite(result["p"])) and result["min_pressure"] > 0
        assert result["max_compat"] < 1e-9 and result["max_traction"] < 1e-7
    assert refinement_mpa < 1e-3 and strong_difference_mpa < 0.02

    # In Fukui et al., X=0 is the specimen's outer side; the assumed fit maps
    # that side to the hub rim. Eqs. (5) and (11) use volume fraction and vol%.
    fraction_from_bore = np.linspace(0, 1, 1001)
    x_source = 1 - fraction_from_bore
    phase_fraction = (44.20 - 8.78 * (x_source + 0.489)**3) / 100
    source_gpa = 71.0 * (1 - phase_fraction) + 140.0 * phase_fraction
    radius = HUB_BORE + fraction_from_bore * (HUB_RIM - HUB_BORE)
    input_gpa = HUB_INNER_MPA / 1000 * (radius / HUB_BORE)**HUB_BETA

    with (output / "graded_hub_pressure.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_h", "graded_green_80_24_MPa", "graded_green_120_48_MPa",
                         "graded_strong2_120_48_MPa", "uniform_hub_green_80_24_MPa"])
        for row in zip(production["t"], production["p"], refined["p"][::2],
                       strong["p"][::2], uniform["p"]):
            writer.writerow([format(value, ".12g") for value in row])

    checks = {
        "source_doi": "10.1007/BF00363415",
        "specimen_thickness_mm": 6.10,
        "source_and_model_inner_outer_modulus_GPa": [81.5, 100.8],
        "hub_model_radii_mm": list(solver.RADII[1]),
        "shaft_model_radii_mm": list(solver.RADII[0]),
        "radial_interference_mm": solver.DELTA,
        "hub_power_law_exponent": HUB_BETA,
        "source_reconstructed_inner_outer_modulus_GPa": source_gpa[[0, -1]].tolist(),
        "max_abs_profile_difference_GPa_1001_normalized_positions":
            float(np.max(np.abs(source_gpa - input_gpa))),
        "production_graded_assembly_final_pressure_MPa": production["p"][[0, -1]].tolist(),
        "production_uniform_assembly_final_pressure_MPa": uniform["p"][[0, -1]].tolist(),
        "graded_retained_fraction": production["p"][-1] / production["p"][0],
        "max_abs_pressure_change_combined_refinement_MPa": refinement_mpa,
        "max_abs_green_strong2_difference_refined_grid_MPa": strong_difference_mpa,
        "max_compatibility_residual_mm_production": production["max_compat"],
        "max_radial_traction_residual_MPa_production": production["max_traction"],
    }
    (output / "graded_hub_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
