"""Esposito et al. (2020), case C of Figs. 3–4, and a mixed-axial Green check."""

import csv
import math
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import creep_solver as solver
from literature_markers import ESPOSITO_C


OUT = Path.cwd() / "exports"
B, C = 22.0, 34.0  # common interface and outer radius, mm
DELTA, E, NU = 0.02, 210_000.0, 0.33
COEFFICIENT, EXPONENT = 2e-14, 3.5


def elastic_face_displacement(radii, beta, radial_tractions, face):
    """Solve the two elastic traction equations for unit contact pressure."""
    inner, outer = radii
    nu, young = 0.3, 210_000.0
    exponents = np.roots([1.0, beta, nu * beta / (1 - nu) - 1])
    radius = np.array([inner, outer])[:, None]
    modes = (radius / inner) ** exponents
    modulus = young * (radius / inner) ** beta
    stiffness = modulus / ((1 + nu) * (1 - 2 * nu))
    tractions = stiffness * ((1 - nu) * exponents + nu) * modes / radius
    coefficients = np.linalg.solve(tractions, radial_tractions)
    return float(modes[face] @ coefficients)


def steady_face_rate(radii, pressure_drop, face):
    """Integrate steady equilibrium with the incompressible velocity v(r) = C/r.

    If d = hoop stress minus radial stress, the J2 law gives
    C/r² = c B(r) |d|^(n-1) d. Equilibrium gives integral(d dr/r) = pi - po.
    This eliminates the entire stress field without reading a saved velocity.
    """
    inner, outer = radii
    b_inner, b_outer = 1e-16, 1e-17
    n = 4
    log_ratio = math.log(outer / inner)
    gamma = math.log(b_outer / b_inner) / log_ratio
    power = -(gamma + 2) / n
    weighted_integral = (b_inner * inner**2) ** (-1 / n) * math.expm1(
        power * log_ratio
    ) / power
    j2_factor = 0.75 * (math.sqrt(3) / 2) ** (n - 1)
    flux = math.copysign(j2_factor * (abs(pressure_drop) / weighted_integral) ** n,
                         pressure_drop)
    return flux / radii[face]


def paper_compliance():
    hub_ratio = (C**2 + B**2) / (C**2 - B**2)
    # Eq. (22), with a=0 and the shaft plane-strain substitution given after Eq. (4).
    return B / E * ((1 - NU**2) * (1 + NU) + hub_ratio - NU)


def paper_equation():
    compliance = paper_compliance()
    exponent = 2 / EXPONENT
    # From Eq. (19), the hub's hoop-minus-radial stress at b, per unit p.
    interface_gap = exponent / (1 - (B / C)**exponent)
    # u_dot(b)/p^n from Eq. (20), retaining its compressive radial-stress term.
    creep_displacement_factor = COEFFICIENT * B * interface_gap**EXPONENT * (1 - 0.5 / interface_gap)
    return DELTA / compliance, creep_displacement_factor / compliance


def scalar_pressure(times, initial, factor):
    """Independently integrate the reduced compatibility equation on the time grid."""
    pressure = np.empty_like(times)
    pressure[0] = initial

    def rate(p):
        return -factor * p**EXPONENT

    for j, dt in enumerate(np.diff(times)):
        p = pressure[j]
        k1 = rate(p)
        k2 = rate(p + dt * k1 / 2)
        k3 = rate(p + dt * k2 / 2)
        k4 = rate(p + dt * k3)
        pressure[j + 1] = p + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return pressure


class PlaneStressHub(solver.Body):
    """Use the Green basis with the homogeneous plane-stress stiffness."""

    def moduli(self, r):
        # A and lambda are the coefficients of the in-plane stiffness.
        a = np.full_like(r, E / (1 - NU**2), dtype=float)
        return NU * a, (1 - NU) * a / 2, a

    def stress(self, u, du, eps):
        stress = super().stress(u, du, eps)
        stress[2] = 0.0
        return stress


def integrate_mixed_axial(nodes, times, criterion, *, shaft_creep=True, trial_pressures=None):
    with patch.object(solver, "RADII", (solver.RADII[0], (B, C))):
        hub = PlaneStressHub(k=1, beta=0.0, family=1, N=nodes)
    shaft_compliance = B * (1 + NU) * (1 - 2 * NU) / E
    compliance = hub.unit_u[0] + shaft_compliance
    analytic_hub_compliance = B / E * ((C**2 + B**2) / (C**2 - B**2) + NU)
    np.testing.assert_allclose(hub.unit_u[0], analytic_hub_compliance, atol=1e-15, rtol=0)
    pressure = np.empty_like(times)
    creep = np.zeros((3, nodes))
    # Row 2 at index 0 is the axial creep strain of the solid shaft. The hub
    # requires only the two in-plane creep strains for plane-stress recovery.

    def fields(state):
        hub_creep = np.stack((state[0], state[1], np.zeros(nodes)))
        hub_free, hub_stress = hub.auxiliary(hub_creep, full_trace=True)
        axial_shaft_creep = state[2, 0]
        # Uniform solid shaft with eps_r^cr = eps_theta^cr = -eps_z^cr/2.
        shaft_free = B * (NU - 0.5) * axial_shaft_creep
        p = (DELTA - (hub_free[0] - shaft_free)) / compliance
        shaft_stress = np.array([-p, -p, -2 * NU * p - E * axial_shaft_creep])
        return p, hub_stress + p * hub.unit_s, shaft_stress

    def rate(state):
        pressure_trial, stress, shaft_stress = fields(state)
        if not np.isfinite(pressure_trial) or pressure_trial <= 0:
            raise FloatingPointError("Invalid trial pressure in mixed-axial calculation")
        if trial_pressures is not None:
            trial_pressures.append(pressure_trial)
        deviator = stress - stress.mean(axis=0)
        equivalent = solver.equivalent(stress) if criterion == "von Mises" else np.ptp(stress, axis=0)
        # Eq. (7) supplies the flow direction. Eq. (11) is the paper's
        # Tresca multiplier for the hub. The source FEA uses von Mises.
        hub_rate = 1.5 * COEFFICIENT * equivalent**(EXPONENT - 1) * deviator[:2]
        derivative = np.zeros_like(state)
        derivative[:2] = hub_rate
        if shaft_creep:
            shaft_equivalent = abs(shaft_stress[2] - shaft_stress[0])  # sigma_r = sigma_theta
            shaft_dev_axial = shaft_stress[2] - shaft_stress.mean()
            derivative[2, 0] = 1.5 * COEFFICIENT * shaft_equivalent**(EXPONENT - 1) * shaft_dev_axial
        return derivative

    for j, dt in enumerate(np.diff(times)):
        pressure[j], stress, _ = fields(creep)
        if not np.isfinite(creep).all() or pressure[j] <= 0:
            raise RuntimeError(f"Invalid mixed-axial state at t={times[j]} h")
        if criterion == "Tresca":
            np.testing.assert_allclose(np.ptp(stress, axis=0), stress[1] - stress[0], atol=1e-8, rtol=0)
        k1 = rate(creep)
        k2 = rate(creep + dt * k1 / 2)
        k3 = rate(creep + dt * k2 / 2)
        k4 = rate(creep + dt * k3)
        creep += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    pressure[-1], final_stress, _ = fields(creep)
    np.testing.assert_allclose(final_stress[0, [0, -1]], [-pressure[-1], 0], atol=1e-8, rtol=0)
    assert np.isfinite(pressure).all() and np.all(pressure > 0)
    return pressure


def plot(times, published, green_vm, green_tresca, fea):
    fig, ax = plt.subplots(figsize=(8.5, 4.65))
    fig.subplots_adjust(left=0.105, right=0.965, top=0.72, bottom=0.15)
    fig.suptitle("Contact pressure relaxation in the Esposito joint", x=0.10, y=0.955,
                 ha="left", fontsize=15, fontweight="bold")
    ax.plot(times, published, color="#323a42", linewidth=1.5, label="Esposito et al., analytical")
    ax.plot(times, green_vm, color="#17679d", linewidth=1.5, label="Green/RK4, von Mises hub")
    ax.plot(times, green_tresca, color="#a74824", linestyle="--", linewidth=1.5,
            label="Green/RK4, Tresca hub")
    ax.plot(*fea.T, linestyle="none", marker="s", markersize=3.5, markerfacecolor="white",
            markeredgecolor="#323a42", label="Esposito et al., digitized FEA")
    ax.set(xlim=(0, 10_000), ylim=(12, 62), xlabel="Time (h)", ylabel="Contact pressure (MPa)")
    ax.grid(axis="y", color="#dfe4e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.087, 0.88), ncol=2, frameon=False)
    fig.savefig(OUT / "esposito_pressure_comparison.png", dpi=195, facecolor="white")
    plt.close(fig)


def make_times(refinement=1):
    return np.concatenate((np.linspace(0, 100, 200 * refinement + 1),
                           np.linspace(100, 1000, 450 * refinement + 1)[1:],
                           np.linspace(1000, 10_000, 900 * refinement + 1)[1:]))


def main():
    OUT.mkdir(exist_ok=True)
    times = make_times()
    p0, factor = paper_equation()
    published = p0 * (1 + (EXPONENT - 1) * factor * p0**(EXPONENT - 1) * times)**(-1 / (EXPONENT - 1))
    integrated = scalar_pressure(times, p0, factor)
    green_vm = integrate_mixed_axial(40, times, "von Mises")
    green_tresca = integrate_mixed_axial(40, times, "Tresca")
    fine_times = make_times(2)
    fine_vm = integrate_mixed_axial(40, fine_times, "von Mises")
    space_vm = integrate_mixed_axial(80, times, "von Mises")
    elastic_shaft_vm = integrate_mixed_axial(40, times, "von Mises", shaft_creep=False)
    fea = np.asarray(ESPOSITO_C)
    curves = {"paper_closed_form": published, "green_von_mises": green_vm, "green_tresca": green_tresca}
    diagnostics = {
        "case": "Esposito et al. (2020), case C of Figs. 3–4, solid shaft",
        "paper_scalar_RK4_max_difference_MPa": float(np.max(np.abs(published - integrated))),
        "Green_von_Mises_N40_time_refinement_max_difference_MPa": float(np.max(np.abs(green_vm - fine_vm[::2]))),
        "Green_von_Mises_N40_to_N80_max_difference_MPa": float(np.max(np.abs(green_vm - space_vm))),
        "Green_von_Mises_effect_of_solid_shaft_creep_MPa": float(np.max(np.abs(green_vm - elastic_shaft_vm))),
        "curves": {},
    }
    for name, pressure in curves.items():
        error = np.interp(fea[:, 0], times, pressure) - fea[:, 1]
        diagnostics["curves"][name] = {"initial_pressure_MPa": float(pressure[0]),
                                        "final_pressure_MPa": float(pressure[-1]),
                                        "max_difference_to_digitized_FEA_MPa": float(np.max(np.abs(error))),
                                        "rmse_to_digitized_FEA_MPa": float(np.sqrt(np.mean(error**2)))}
    (OUT / "esposito_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    with (OUT / "esposito_pressure.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_h", *[f"{name}_MPa" for name in curves]])
        writer.writerows(np.column_stack((times, *curves.values())))
    with (OUT / "esposito_fea_markers.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_h", "pressure_MPa"])
        writer.writerows(fea)
    plot(times, published, green_vm, green_tresca, fea)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
