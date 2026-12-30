"""Plane-strain cylinder benchmarks under prescribed pressures."""

from unittest.mock import patch

import numpy as np

import creep_solver as solver


COMPONENTS = ("radial", "hoop", "axial")


def make_body(ri, ro, modulus, nu, beta, nodes):
    with patch.multiple(solver, RADII=(solver.RADII[0], (ri, ro)), E0=modulus, NU=nu):
        return solver.Body(k=1, beta=beta, family=1, N=nodes)


def steady_stress(r, ri, ro, pressure_inner, pressure_outer, n, gamma):
    """You et al. Eq. (27), generalized to inner and outer traction."""
    power = -(2 + gamma) / n
    pressure_gap = pressure_inner - pressure_outer
    log_radius = np.log(r / ri)
    log_outer = np.log(ro / ri)
    if power == 0:
        radial = pressure_gap * (log_radius / log_outer - 1) - pressure_outer
        hoop = radial + pressure_gap / log_outer
    else:
        factor = pressure_gap / np.expm1(power * log_outer)
        outer = np.exp(power * log_outer)
        radial = factor * outer * np.expm1(power * (log_radius - log_outer)) - pressure_outer
        hoop = radial + factor * power * np.exp(power * log_radius)
    return np.stack((radial, hoop, (radial + hoop) / 2))


def build_stress_rate_recovery(r, modulus_field, nu, beta, n, creep_coefficient):
    """Finite-difference stress-rate recovery for Chen's Eq. (24) with zero traction rates."""
    nodes = len(r)
    h = r[1] - r[0]
    derivative = np.zeros((nodes, nodes))
    interior = np.arange(1, nodes - 1)
    derivative[interior, interior - 1] = -0.5 / h
    derivative[interior, interior + 1] = 0.5 / h
    derivative[0, :3] = np.array([-3, 4, -1]) / (2 * h)
    derivative[-1, -3:] = np.array([1, -4, 3]) / (2 * h)
    lhs = np.zeros((nodes, nodes))
    lhs[interior, interior - 1] = 1 / h**2
    lhs[interior, interior] = -2 / h**2 - beta * (1 - 2 * nu) / ((1 - nu) * r[interior]**2)
    lhs[interior, interior + 1] = 1 / h**2
    lhs[interior] += ((3 - beta) / r[interior])[:, None] * derivative[interior]
    inverse = np.linalg.inv(lhs[1:-1, 1:-1])

    def rate(stress):
        deviator = stress - stress.mean(axis=0)
        creep = 1.5 * creep_coefficient * solver.equivalent(stress)**(n - 1) * deviator
        forcing = derivative @ (creep[1] + nu * creep[2]) + (creep[1] - creep[0]) / r
        radial = np.zeros_like(r)
        radial[1:-1] = inverse @ (-modulus_field * forcing / ((1 - nu**2) * r))[1:-1]
        hoop = radial + r * (derivative @ radial)
        axial = nu * (radial + hoop) - modulus_field * creep[2]
        return np.array([radial, hoop, axial])

    return rate


def chen_hub(body, times, pressures):
    """Integrate Chen's hub stress rates under the supplied bore-pressure history."""
    modulus = solver.E0 * (body.r / body.ri)**body.beta
    rate = build_stress_rate_recovery(body.r, modulus, solver.NU, body.beta, body.n, body.B)
    # Elastic unit-pressure lift from the independent radial-stress basis.
    nu = solver.NU
    powers = np.roots([1, 2 - body.beta, -body.beta * (1 - 2 * nu) / (1 - nu)])
    basis = (body.r / body.ri)[None, :] ** powers[:, None]
    coefficients = np.linalg.solve(basis[:, [0, -1]].T, (-1.0, 0.0))
    radial = coefficients @ basis
    hoop = (coefficients * (1 + powers)) @ basis
    unit_stress = np.stack((radial, hoop, nu * (radial + hoop)))

    correction = np.zeros_like(unit_stress)
    stress = np.empty((len(times), *unit_stress.shape))
    for j, dt in enumerate(np.diff(times)):
        p_left, p_right = pressures[j:j + 2]
        p_mid = (p_left + p_right) / 2
        stress[j] = p_left * unit_stress + correction
        k1 = rate(stress[j])
        k2 = rate(p_mid * unit_stress + correction + dt * k1 / 2)
        k3 = rate(p_mid * unit_stress + correction + dt * k2 / 2)
        k4 = rate(p_right * unit_stress + correction + dt * k3)
        correction += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    stress[-1] = pressures[-1] * unit_stress + correction
    if not np.isfinite(stress).all():
        raise ValueError("Non-finite stress in the adapted Chen hub history")
    np.testing.assert_allclose(stress[:, 0, 0], -pressures, atol=1e-9, rtol=0)
    np.testing.assert_allclose(stress[:, 0, -1], 0, atol=1e-9, rtol=0)
    return stress


def check_adapted_chen():
    """Compare all hub nodes, normal stresses, and saved times for the two §5.1.5 cases."""
    for design, reported in ((0, "0.131"), (3, "0.310")):
        case = f"F1/D{design}"
        hub = solver.Fit(1, solver.DESIGNS[design], 40).bodies[1]
        data = solver.run(1, solver.DESIGNS[design], N=40, steps=144)
        times, pressures, green = data["t"], data["p"], data["stress"][:, 1]
        np.testing.assert_allclose(times, solver.time_grid(144), atol=1e-9, rtol=0)
        np.testing.assert_equal(green.shape, (145, 3, 40))
        chen = chen_hub(hub, times, pressures)
        np.testing.assert_allclose(chen[0], green[0], atol=1e-10, rtol=0)
        differences = np.max(np.abs(chen - green), axis=(0, 2))
        maximum = f"{max(differences):.3f}"
        if maximum != reported:
            raise ValueError(f"{case} gives {maximum} MPa, expected {reported} MPa in §5.1.5")
        values = ", ".join(f"{c} {v:.6f}" for c, v in zip(COMPONENTS, differences))
        print(f"{case}, 145 times and 40 hub nodes: {values} MPa; maximum {maximum} MPa.")


def integrate(body, pressure_inner, pressure_outer, times, sample_indices):
    """Advance accumulated J2 creep strain on a precomputed time grid in hours."""
    applied = -np.array([pressure_inner, pressure_outer])
    coeff = body.boundary_inv @ applied
    creep = np.zeros((3, body.N))
    initial = body.stress(coeff @ body.phi, coeff @ body.dphi, creep)

    def recover(state):
        return initial + body.auxiliary(state, full_trace=True)[1]

    def rate(state):
        stress = recover(state)
        deviator = stress - stress.mean(axis=0)
        return 1.5 * body.B * solver.equivalent(stress)**(body.n - 1) * deviator

    stresses = {}
    for index, dt in enumerate(np.diff(times)):
        if index in sample_indices:
            stresses[index] = recover(creep)
        k1 = rate(creep)
        k2 = rate(creep + dt * k1 / 2)
        k3 = rate(creep + dt * k2 / 2)
        k4 = rate(creep + dt * k3)
        creep += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if not np.isfinite(creep).all():
            raise RuntimeError(f"Non-finite creep strain at t={times[index + 1]:.6g} h")

    stresses[len(times) - 1] = recover(creep)
    for stress in stresses.values():
        np.testing.assert_allclose(stress[0, [0, -1]], applied, atol=1e-8, rtol=0)
    return stresses, creep


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chen", action="store_true", required=True,
                        help="verify the two adapted transient Chen comparisons reported in §5.1.5")
    parser.parse_args()
    check_adapted_chen()
