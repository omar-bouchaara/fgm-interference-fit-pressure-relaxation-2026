"""Total-plane-strain Ritz solution for the 20 prescribed isothermal cases.

All lengths, stresses and times use mm, MPa and h. This module requires NumPy
and SciPy only. It does not import the Green kernel or its material routines.
"""

import math

import numpy as np
from numpy.polynomial import legendre
from scipy.integrate import solve_ivp

WALLS = ((25., 50.02), (50., 100.))
GRADES = ((0., 0.), (-1.5, -1.5), (-1.5, 1.5), (1.5, -1.5), (1.5, 1.5))


def solve(family, design, times, modes=22, points=48, rtol=5e-11):
    """Return saved pressures and consistency diagnostics for one case."""
    nu = .30
    dofs = 2 * modes
    nodes = 2 * points
    z, w = legendre.leggauss(points)
    phi = legendre.legvander(z, modes - 1)
    derivative = phi[:, :-1] @ legendre.legder(np.eye(modes))
    strain = np.zeros((nodes, 3, dofs))
    jump = np.zeros(dofs)
    radius, weight, modulus = [], [], []
    for wall, (a, b) in enumerate(WALLS):
        # Map [-1,1] to log radius. Wall-specific reference radii make the
        # interface multiplier a common pressure in both weak equations.
        h = math.log(b / a) / 2
        r = a * np.exp((1 + z) * h)
        radius.extend(r)
        weight.extend(w * h * r * r / (a if wall else b))
        modulus.extend(210000 * (r / a)**GRADES[design][wall])
        ix = slice(wall * points, (wall + 1) * points)
        iy = slice(wall * modes, (wall + 1) * modes)
        strain[ix, 0, iy] = derivative / h / r[:, None]
        strain[ix, 1, iy] = phi / r[:, None]
        # epsilon_z = 0. Positive jump means hub bore minus shaft surface.
        jump[iy] = (-1.)**np.arange(modes) if wall else -np.ones(modes)

    weight = np.asarray(weight)
    modulus = np.asarray(modulus)
    elasticity = modulus[:, None, None] / (1 + nu) * (
        np.eye(3) + nu / (1 - 2 * nu) * np.ones((3, 3)))
    recovery = elasticity @ strain
    load = (weight[:, None, None] * recovery).reshape(3 * nodes, dofs).T
    stiffness = load @ strain.reshape(3 * nodes, dofs)
    system = np.block([[stiffness, -jump[:, None]],
                       [jump[None, :], np.zeros((1, 1))]])
    # Solve once for the linear response to creep strains and interference.
    rhs = np.zeros((dofs + 1, 3 * nodes + 1))
    rhs[:-1, :-1] = load
    rhs[-1, -1] = 1.
    response = np.linalg.solve(system, rhs)
    delta = WALLS[0][1] - WALLS[1][0]
    initial = response[:, -1] * delta
    compliance = 1 / response[-1, -1]
    unit_stress = recovery @ response[:-1, -1] / response[-1, -1]

    x = np.array(radius[:points]) / 25.
    y = np.array(radius[points:]) / 50.
    hub_n = (4 * y**np.log2(1.25) if family == 4 else
             np.full(points, 5. if family == 3 else 4.))
    exponent = np.r_[np.full(points, 4.), hub_n]
    hub_ratio = 1e-5 if family in (2, 3) else .1
    coefficient = 1e-16 * np.r_[x**(np.log(.1) / np.log(50.02 / 25)),
                                y**np.log2(hub_ratio)]

    def derivative_state(tau, state):
        # tau = log(1 + sqrt(t)). Last two unknowns integrate dissipation.
        creep = state[:-2].reshape(nodes, 3)
        dof = initial + response[:, :-1] @ state[:-2]
        stress = recovery @ dof[:-1] - (elasticity @ creep[:, :, None])[:, :, 0]
        dev = stress - stress.mean(axis=1, keepdims=True)
        vm = np.sqrt(1.5 * np.sum(dev**2, axis=1))
        dt = 2 * np.expm1(tau) * np.exp(tau)
        factor = dt * coefficient * vm**(exponent - 1.)
        rate = np.empty_like(state)
        rate[:-2] = (1.5 * factor[:, None] * dev).ravel()
        rate[-2:] = (weight * factor * vm * vm).reshape(2, points).sum(axis=1)
        return rate

    tau = np.log1p(np.sqrt(times))
    trajectory = solve_ivp(derivative_state, (0., tau[-1]), np.zeros(3 * nodes + 2),
                           method="DOP853", rtol=rtol, atol=rtol * 1e-5, t_eval=tau)
    if not trajectory.success:
        raise RuntimeError(trajectory.message)
    state = trajectory.y[:-2].T
    creep = state.reshape(-1, nodes, 3)
    solution = initial + state @ response[:, :-1].T
    pressure = solution[:, -1]
    elastic = (solution[:, :-1] @ strain.reshape(3 * nodes, dofs).T).reshape(
        -1, nodes, 3) - creep
    stress = np.einsum("qij,tqj->tqi", elasticity, elastic)
    energy = .5 * np.einsum("tqi,tqi,q->t", elastic, stress, weight)
    dissipated = trajectory.y[-2:].sum(axis=0)
    work = np.einsum("tqi,qi,q->tq", creep, unit_stress, weight)
    losses = work.reshape(-1, 2, points).sum(axis=2) / compliance
    return {
        "p": pressure,
        "energy_residual": np.max(abs(energy + dissipated - energy[0])) / energy[0],
        "jump_residual_mm": np.max(abs(solution[:, :-1] @ jump - delta)),
        "loss_residual_MPa": np.max(abs(pressure + losses.sum(axis=1) - pressure[0])),
    }
