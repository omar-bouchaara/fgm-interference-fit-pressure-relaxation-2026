"""Free thermal expansion from 20 °C for an Alloy 617 shaft and a graded 617–800H hub.

The coefficient at each hub radius is assumed to vary linearly from the Alloy 617
value at the bore to the Alloy 800H value at the rim. The table gives the mean
coefficient over each heating interval in µm/(m K).

Source: S. Sham, Technical Basis of Surrogate Materials Surveillance for
Advanced Reactors, slide 14 (2020).
https://msrworkshop2023.ornl.gov/wp-content/uploads/2020/11/10_MSR-Workshop-Sham1.pdf#page=14
"""
import argparse
import csv
from pathlib import Path

import numpy as np


REFERENCE_C = 20
# Hold temperature (°C): mean coefficients for Alloy 617 and Alloy 800H.
MEAN_CTE_MICRO_PER_K = {400: (13.8, 16.5), 600: (14.6, 17.2), 800: (15.6, 17.9)}


def thermal_profiles(hold_c, nodes=80):
    """Return mean CTE (1/K) and free strain (mm/mm) on each solver's uniform radial grid.

    Both arrays have shape (2, nodes), with shaft first and hub second. Pass the
    strain array directly to the solver's initial_thermal_strain argument.
    """
    if hold_c not in MEAN_CTE_MICRO_PER_K:
        raise ValueError("Choose a tabulated hold temperature of 400, 600 or 800 °C.")
    if not isinstance(nodes, (int, np.integer)) or nodes < 2:
        raise ValueError("Each body needs at least two radial nodes.")
    bore, rim = MEAN_CTE_MICRO_PER_K[hold_c]
    # On a uniform mesh, this interpolates in x = (r - r_inner)/(r_outer - r_inner).
    mean_cte = np.stack((np.full(nodes, bore), np.linspace(bore, rim, nodes))) * 1e-6
    return mean_cte, mean_cte * (hold_c - REFERENCE_C)


def write_profiles(output, nodes):
    if __package__:
        from .creep_solver import RADII
    else:
        from creep_solver import RADII

    mesh = [np.linspace(inner, outer, nodes) for inner, outer in RADII]
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("reference_C", "hold_C", "body", "node", "radius_mm",
                         "mean_cte_per_K", "free_thermal_strain_mm_per_mm"))
        for hold_c in MEAN_CTE_MICRO_PER_K:
            coefficients, strains = thermal_profiles(hold_c, nodes)
            for body, radii, alpha, strain in zip(("shaft", "hub"), mesh, coefficients, strains, strict=True):
                for node, (r, a, e) in enumerate(zip(radii, alpha, strain, strict=True), 1):
                    writer.writerow((REFERENCE_C, hold_c, body, node, f"{r:.15g}", f"{a:.15g}", f"{e:.15g}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="new CSV file for all three holds")
    parser.add_argument("--nodes", type=int, default=80, help="radial nodes per body (default 80)")
    args = parser.parse_args()
    if args.nodes < 2:
        parser.error("each body needs at least two radial nodes")
    write_profiles(args.output, args.nodes)
