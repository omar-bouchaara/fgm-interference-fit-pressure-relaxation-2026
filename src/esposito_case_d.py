"""Interior pressure for the free and axially restrained hubs in Esposito case D."""
from unittest.mock import patch

import numpy as np
import creep_solver as solver


# Section 3 and Table 1 of doi:10.1016/j.ijpvp.2020.104126.
B, C = 22.0, 34.0   # nominal interface radius and hub exterior radius
DELTA = 0.02         # radial interference
YOUNG, NU = 210_000.0, 0.33
NORTON_A, NORTON_N = 2.0e-14, 4


def time_grid(subdivisions):
    return np.concatenate((
        np.linspace(0, 100, 400 * subdivisions + 1),
        np.linspace(100, 1000, 900 * subdivisions + 1)[1:],
        np.linspace(1000, 10_000, 4500 * subdivisions + 1)[1:],
    ))


class CaseD:
    def __init__(self, nodes, *, free_hub=True):
        self.nodes = nodes
        self.free_hub = free_hub
        # Construct only the hub on the positive-radius Green grid. The regular
        # centreline solution for the solid shaft is uniform in stress and strain.
        with patch.multiple(solver, NU=NU, E0=YOUNG, RADII=((0.0, B), (B, C))):
            self.hub = solver.Body(k=1, beta=0.0, family=1, N=nodes)
        self.hub.B.fill(NORTON_A)
        self.hub.n = NORTON_N
        self.shaft_compliance = B * (1 + NU) * (1 - 2 * NU) / YOUNG
        self.fixed_compliance = self.shaft_compliance + self.hub.unit_u[0]

        # Integral of sigma_z dA divided by the hub area. Integrate r*sigma_z
        # using the same spline as the manuscript's Green recovery.
        weighted_basis = np.eye(nodes) * self.hub.r
        self.mean = (2 / (C**2 - B**2)
                     * solver.Spline(self.hub.r, weighted_basis).integral_nodes()[:, -1])
        self.axial_stress_per_pressure = self.mean @ self.hub.unit_s[2]
        # At fixed creep state, the independent axial mode adds -nu*r*eta to
        # hub displacement and E*eta to sigma_z. Compatibility and zero force
        # are a two-by-two linear solve, eliminated here analytically.
        self.free_compliance = self.fixed_compliance + NU * B * self.axial_stress_per_pressure / YOUNG

    def stage(self, state, *, check=False, trial_pressures=None):
        radial_creep, hoop_creep = state[:-1].reshape(2, self.nodes)
        hub_creep = np.array([radial_creep, hoop_creep, -radial_creep - hoop_creep])
        shaft_creep_z = state[-1]
        hub_u0, hub_s0 = self.hub.auxiliary(hub_creep)
        shaft_u0 = B * (NU - 0.5) * shaft_creep_z
        mean_z0 = self.mean @ hub_s0[2]
        interference = DELTA + shaft_u0 - hub_u0[0]
        if self.free_hub:
            pressure = (interference - NU * B * mean_z0 / YOUNG) / self.free_compliance
            eta = -(mean_z0 + pressure * self.axial_stress_per_pressure) / YOUNG
        else:
            pressure = interference / self.fixed_compliance
            eta = 0.0
        stress = hub_s0 + pressure * self.hub.unit_s
        stress[2] += YOUNG * eta

        # The local Norton law uses all three normal stresses, including the
        # recovered nonuniform hub sigma_z. Solid-shaft radial/hoop stresses
        # are both -p, and zero total axial strain fixes its axial stress.
        dev = stress - stress.mean(axis=0)
        equivalent = np.sqrt(1.5 * np.sum(dev**2, axis=0))
        hub_rate = 1.5 * self.hub.B * equivalent**(self.hub.n - 1) * dev[:2]
        shaft_stress_z = -2 * NU * pressure - YOUNG * shaft_creep_z
        difference = shaft_stress_z + pressure
        shaft_rate_z = NORTON_A * abs(difference)**(NORTON_N - 1) * difference
        rate = np.append(hub_rate.ravel(), shaft_rate_z)
        if not np.isfinite(rate).all() or not np.isfinite(pressure) or pressure <= 0:
            raise FloatingPointError("Loss of positive contact pressure or finite strain rates")
        if trial_pressures is not None:
            trial_pressures.append(pressure)
        if not check:
            return rate

        # Independent axial-force identity from radial equilibrium and Hooke's
        # law, plus radial tractions and the original displacement compatibility.
        axial_mean_from_boundary = (YOUNG * (eta - self.mean @ hub_creep[2])
                                    + 2 * NU * B**2 * pressure / (C**2 - B**2))
        hub_bore = hub_u0[0] + pressure * self.hub.unit_u[0] - NU * B * eta
        shaft_surface = shaft_u0 - pressure * self.shaft_compliance
        mean_stress = self.mean @ stress[2]
        # Compare the boundary identity with the prescribed zero force or with
        # the integrated support reaction, depending on the axial constraint.
        expected_mean = 0.0 if self.free_hub else mean_stress
        residuals = (
            abs(mean_stress),
            abs(axial_mean_from_boundary - expected_mean),
            abs(hub_bore - shaft_surface - DELTA),
            max(abs(stress[0, 0] + pressure), abs(stress[0, -1])),
        )
        return rate, pressure, eta, residuals


def integrate(nodes, subdivisions, *, free_hub=True, trial_pressures=None):
    case = CaseD(nodes, free_hub=free_hub)
    time = time_grid(subdivisions)
    data = np.empty((len(time), 4))
    state = np.zeros(2 * nodes + 1)
    maxima = np.zeros(4)
    for i, t in enumerate(time):
        # At the final output time the field is recovered without advancing another step.
        k1, pressure, eta, residuals = case.stage(
            state, check=True, trial_pressures=trial_pressures if i + 1 < len(time) else None)
        maxima = np.maximum(maxima, residuals)
        data[i] = t, pressure, eta, state[-1]
        if i + 1 == len(time):
            break
        dt = time[i + 1] - t
        k2 = case.stage(state + dt * k1 / 2, trial_pressures=trial_pressures)
        k3 = case.stage(state + dt * k2 / 2, trial_pressures=trial_pressures)
        k4 = case.stage(state + dt * k3, trial_pressures=trial_pressures)
        state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return data, maxima
