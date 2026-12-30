"""Reproduce the graded stress curves in You et al. (2007), Fig. 1(a)."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import creep_solver as solver
from cylinder_mechanics import COMPONENTS, integrate, make_body, steady_stress


OUT = Path.cwd() / "exports"
RI, RO = 300.0, 500.0  # mm
PRESSURE = 200.0  # MPa
E, NU = 210_000.0, 0.3  # Elastic start specified for the numerical comparison
NORTON_N, B1 = 10.0, -5.0
B0 = 0.11e-36  # Use metres in the published coefficient law and seconds in Norton time.
B_INNER = 3600 * B0 * (RI / 1000)**B1  # MPa^-n h^-1
T_SCALE = 1 / (E * B_INNER * 400**(NORTON_N - 1))  # hours per unit of normalized time


def reference_stress(r):
    """Steady stress branch of Eq. (27), given in terms of r/ri."""
    return steady_stress(r, RI, RO, PRESSURE, 0.0, NORTON_N, B1)


def calculate(nodes, refinement=1):
    body = make_body(RI, RO, E, NU, 0.0, nodes)
    body.n = NORTON_N
    body.B = B_INNER * (body.r / RI)**B1
    tau = np.concatenate((np.linspace(0, 1, 400 * refinement + 1),
                          np.linspace(1, 5, 200 * refinement + 1)[1:],
                          np.linspace(5, 40, 700 * refinement + 1)[1:],
                          np.linspace(40, 500, 920 * refinement + 1)[1:]))
    late = int(np.searchsorted(tau, 450))
    final = tau.size - 1
    stresses, creep = integrate(body, PRESSURE, 0.0, tau * T_SCALE, {late})
    difference = stresses[final] - reference_stress(body.r)
    return {
        "r": body.r, "stress": stresses[final], "time_h": float(tau[final] * T_SCALE),
        "late_time_h": float(tau[late] * T_SCALE),
        "max_absolute_difference_MPa": dict(zip(COMPONENTS, np.max(np.abs(difference), axis=1).tolist())),
        "max_late_stress_change_MPa": float(np.max(np.abs(stresses[final] - stresses[late]))),
        "max_accumulated_creep_strain": float(np.max(np.abs(creep))),
        "bore_radial_creep_strain": float(creep[0, 0]),
    }


def plot(r, stress, nodes):
    fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.70, bottom=0.20, wspace=0.35)
    fig.suptitle("Steady creep under 200 MPa bore pressure", x=0.085, y=0.965, ha="left",
                 fontsize=16, fontweight="bold")
    dense = np.linspace(RI, RO, 301)
    reference = reference_stress(dense)
    sample = [*range(0, nodes - 1, max(1, nodes // 10)), nodes - 1]
    for j, ax in enumerate(axes):
        ax.plot(dense / RI, reference[j], color="#323a42", linewidth=1.45, label="You et al. (2007)")
        ax.plot(r[sample] / RI, stress[j, sample], linestyle="none", marker="o", markersize=4.5,
                markerfacecolor="white", markeredgecolor="#17679d", label=f"Green/RK4, {nodes} nodes")
        ax.set_title(COMPONENTS[j].title(), fontweight="bold", pad=8)
        ax.set_xticks([1, 1.25, 1.5, 5 / 3], ["1.00", "1.25", "1.50", "1.67"])
        ax.grid(axis="y", color="#dfe4e8", linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Stress (MPa)")
    fig.supxlabel(r"Radius ratio $r/r_i$", y=0.045, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.075, 0.885), ncol=2, frameon=False)
    fig.savefig(OUT / "you_stress_comparison.png", dpi=195, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    diagnostics = {
        "case": "You et al. (2007), Fig. 1(a), graded Eq. (27) branch",
        "bore_B_MPa_to_minus_n_per_hour": B_INNER,
        "grids": {},
    }
    # Keep the same 40-node plot convention as the Nejad comparison.
    for nodes in (40, 80, 120):
        summary = calculate(nodes)
        r, stress = summary.pop("r"), summary.pop("stress")
        diagnostics["grids"][nodes] = summary
        if nodes == 40:
            half_step = calculate(nodes, refinement=2)["stress"]
            summary["max_change_on_halving_time_step_MPa"] = float(np.max(np.abs(stress - half_step)))
            reference = reference_stress(r)
            with (OUT / "you_stress_profiles.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["radius_mm", "radius_over_ri"] + [f"{series}_{component}_MPa"
                                 for series in ("paper", "green") for component in COMPONENTS])
                writer.writerows(np.column_stack((r, r / RI, reference.T, stress.T)))
            plot(r, stress, nodes)
    (OUT / "you_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
