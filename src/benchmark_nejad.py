"""One-cylinder Green benchmark for Nejad et al. (2015), Figs. 2–4."""

import csv
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import creep_solver as solver

OUT = Path.cwd() / "exports"


# Nejad et al. §3, using mm, MPa, and rad/s for the rotational load.
RI, RO = 300.0, 450.0
PI, PO = 60.0, 40.0
RHO_I, OMEGA = 7860.0, 300.0
BETA = -0.5  # Paper's steady-creep exponent, distinct from the elastic grading exponent.
ALPHA = 0.5 * BETA
ROTATION_SCALE = RHO_I * OMEGA**2 * (RI / 1000)**2 / 1e6  # MPa

# Figs. 2–4 depend on n and b1 through beta = -(b1 + 2)/n.
# The bore coefficient fixes only the time scale. Stresses start from the
# model's homogeneous elastic solution, with the same tractions and rotation.
NORTON_N = 10
B1 = -NORTON_N * BETA - 2
STRESS_SCALE = 180.0  # MPa, used to define dimensionless time
B_INNER = 1 / (solver.E0 * STRESS_SCALE**(NORTON_N - 1))
COMPONENTS = ("radial", "hoop", "axial")
NODES = 40


def paper_stresses(r):
    """Published closed forms, Eqs. (25)–(27), evaluated in MPa."""
    radius = r / RI
    k = RO / RI
    rotation = ROTATION_SCALE / (ALPHA + 2)
    coefficient = (PO - PI + rotation * (1 - k**(ALPHA + 2))) / (1 - k**BETA)
    common = rotation * (k**(ALPHA + 2) - radius**(ALPHA + 2)) - PO
    factors = np.array([1, 1 + BETA, 1 + BETA / 2])[:, None]
    return common + coefficient * (factors * radius**BETA - k**BETA)


def make_body(nodes):
    # Set geometry only during construction of the existing Green body.
    with patch.object(solver, "RADII", (solver.RADII[0], (RI, RO))):
        body = solver.Body(k=1, beta=0.0, family=1, N=nodes)
    body.n = NORTON_N
    body.B = B_INNER * (body.r / RI)**B1
    return body


def elastic_stresses(body):
    """Constant load contribution from pressure tractions and rotation."""
    # For uniform E, the Euler operator applied to r**m returns
    # (m**2 - 1) * r**(m - 2). The centrifugal forcing has power alpha + 1.
    m = ALPHA + 3
    radial_displacement = -ROTATION_SCALE * RI * (body.r / RI)**m / (body.A * (m**2 - 1))
    radial_gradient = m * radial_displacement / body.r
    zero_creep = np.zeros((3, body.N))
    particular = body.stress(radial_displacement, radial_gradient, zero_creep)
    traction = np.array([-PI, -PO])
    coefficients = body.boundary_inv @ (traction - particular[0, [0, -1]])
    return body.stress(radial_displacement + coefficients @ body.phi,
                       radial_gradient + coefficients @ body.dphi, zero_creep)


def integrate(nodes, refinement=1):
    body = make_body(nodes)
    initial = elastic_stresses(body)
    creep = np.zeros_like(initial)

    def recover(eps):
        return initial + body.auxiliary(eps, full_trace=True)[1]

    def rate(eps):
        stress = recover(eps)
        deviator = stress - stress.mean(axis=0)
        equivalent = solver.equivalent(stress)
        return 1.5 * body.B * equivalent**(body.n - 1) * deviator

    # Precomputed dimensionless times, with finer steps during early relaxation.
    times = np.concatenate((np.linspace(0, 10, 100 * refinement + 1),
                            np.linspace(10, 60, 100 * refinement + 1)[1:],
                            np.linspace(60, 500, 220 * refinement + 1)[1:]))
    for time, dt in zip(times[:-1], np.diff(times)):
        if time == 450:
            earlier = recover(creep)
        k1 = rate(creep)
        k2 = rate(creep + dt * k1 / 2)
        k3 = rate(creep + dt * k2 / 2)
        k4 = rate(creep + dt * k3)
        creep += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if not np.isfinite(creep).all():
            raise RuntimeError(f"Non-finite creep at dimensionless time {time + dt:.4g}")

    final = recover(creep)
    np.testing.assert_allclose(final[0, [0, -1]], [-PI, -PO], atol=1e-9, rtol=0)
    drift = float(np.max(np.abs(final - earlier)))
    return body.r, final, drift, float(np.max(np.abs(creep)))


def save_plot(r, green):
    plt.rcParams.update({"font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.axisbelow": True, "grid.color": "#dfe4e8"})
    fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.70, bottom=0.20, wspace=0.32)
    fig.suptitle("Steady creep in a rotating functionally graded cylinder",
                 x=0.085, y=0.965, ha="left", fontsize=16, fontweight="bold")
    curve_radii = np.linspace(RI, RO, 301)
    curves = paper_stresses(curve_radii)
    sample = [*range(0, r.size - 1, 4), r.size - 1]
    for j, ax in enumerate(axes):
        ax.plot(curve_radii / RI, curves[j], color="#323a42", linewidth=1.45,
                label="Nejad et al. (2015)")
        ax.plot(r[sample] / RI, green[j, sample], linestyle="none", marker="o", markersize=4.5,
                markerfacecolor="white", markeredgecolor="#17679d", label=f"Green/RK4, {NODES} nodes")
        ax.set(xlim=(0.99, 1.51), xticks=(1, 1.25, 1.5))
        ax.set_title(COMPONENTS[j].title(), fontweight="bold", pad=8)
        ax.grid(axis="y", linewidth=0.7)
    axes[0].set_ylabel("Stress (MPa)")
    fig.supxlabel(r"Radius ratio $r/r_i$", y=0.045, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.075, 0.885), ncol=2, frameon=False)
    fig.savefig(OUT / "nejad_stress_comparison.png", dpi=195, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    _, coarse_time_stress, _, _ = integrate(NODES, refinement=1)
    r, green, drift, max_creep = integrate(NODES, refinement=2)
    reference = paper_stresses(r)
    np.testing.assert_allclose(reference[0, [0, -1]], [-PI, -PO], atol=1e-10, rtol=0)
    np.testing.assert_allclose(reference[2], (reference[0] + reference[1]) / 2, atol=1e-10, rtol=0)
    error = np.max(np.abs(green - reference), axis=1)
    diagnostics = {
        "case": "Nejad et al. (2015), Figs. 2–4, beta=-0.5, omega=300 rad/s",
        "radial_nodes": NODES,
        "max_absolute_error_MPa": dict(zip(COMPONENTS, error.tolist())),
        "final_stress_change_on_step_halving_MPa": float(np.max(np.abs(green - coarse_time_stress))),
        "final_stress_drift_tau450_to_tau500_MPa": drift,
        "maximum_accumulated_creep_strain": max_creep,
    }
    (OUT / "nejad_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    with (OUT / "nejad_stress_profiles.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["radial_nodes", "radius_mm", "radius_over_ri"] +
                        [f"{series}_{component}_MPa" for series in ("paper", "green", "green_minus_paper")
                         for component in COMPONENTS])
        rows = np.column_stack((r, r / RI, reference.T, green.T, (green - reference).T))
        writer.writerows((NODES, *row) for row in rows)
    save_plot(r, green)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
