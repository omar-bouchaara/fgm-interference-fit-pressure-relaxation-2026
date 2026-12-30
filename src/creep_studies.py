"""Compute the paper's auxiliary numerical experiments from model parameters."""
import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.integrate import solve_ivp
import creep_solver as solver
from unittest.mock import patch
import axial_restraint
import benchmark_esposito
import benchmark_you
import benchmark_nejad
import cylinder_mechanics
import first_interval
import graded_hub
from results_db import save_reference

STRESS_MPA = 50.0
TARGET_OUTER_RATE = {1: 6.25e-11, 2: 6.25e-15}  # h^-1; both start at 6.25e-10


def matched_run(target, family, design, nodes, divisions):
    fit = solver.Fit(family=family, design=design, N=nodes)
    hub = fit.bodies[1]
    inner_rate = 6.25e-10
    gradient = np.log(TARGET_OUTER_RATE[target] / inner_rate) / np.log(hub.ro / hub.ri)
    reference_rate = inner_rate * (hub.r / hub.ri) ** gradient
    hub.B = reference_rate / STRESS_MPA ** hub.n

    # Verify the actual J2 flow routine under uniaxial tension at every hub node.
    stress = np.zeros((2, 3, nodes))
    stress[:, 1, :] = STRESS_MPA
    with patch.object(fit, "recover", return_value=(0, None, stress)):
        rate_tensor = fit.rate(np.zeros_like(stress))[1]
    equivalent_rate = np.sqrt(2 / 3 * np.sum(rate_tensor ** 2, axis=0))
    np.testing.assert_allclose(equivalent_rate, reference_rate, rtol=2e-14, atol=0)
    rate_error = np.max(np.abs(equivalent_rate / reference_rate - 1))

    # Supply this configured fit to the production RK4 driver, including all
    # four Green/J2 stage recoveries and the usual physical-time schedule.
    with patch.object(solver, "Fit", return_value=fit):
        result = solver.run(family, design, N=nodes, steps=solver.DECADES * divisions)
    return result, rate_error


def observe_run(family, design):
    stages, committed = [], []
    inside_rate = False
    original_recover, original_rate = solver.Fit.recover, solver.Fit.rate

    def observe_recovery(fit, state):
        recovered = original_recover(fit, state)
        (stages if inside_rate else committed).append(float(recovered[0]))
        return recovered

    def observe_rate(fit, state):
        nonlocal inside_rate
        inside_rate = True
        try:
            return original_rate(fit, state)
        finally:
            inside_rate = False

    with patch.object(solver.Fit, "rate", observe_rate), patch.object(solver.Fit, "recover", observe_recovery):
        result = solver.run(family, design, N=80, steps=144, method="green")
    assert len(stages) == 576 and len(committed) == len(result["p"]) == 145
    np.testing.assert_array_equal(committed, result["p"])
    np.testing.assert_array_equal(stages[::4], result["p"][:-1])
    return result, np.asarray(stages).reshape(144, 4)


def columns(rows):
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}


def generate(database):
    def save(name, **fields):
        save_reference(database, "evidence/" + name + ".npz", fields)

    grid = solver.time_grid(144)
    split_rows, anchor_rows = [], []
    for family in range(1, 5):
        for design_id, design in enumerate(solver.DESIGNS):
            case = f"F{family}_D{design_id}"
            control, stages = observe_run(family, design)
            save("contact/" + case, time_h=grid, stage_pressure_MPa=stages, pressure_MPa=control["p"])
            for divisions in first_interval.SPLITS:
                p, stress = ((control["p"], control["stress"]) if divisions == 1 else
                             first_interval.split_history(family, design, grid, divisions))
                split_rows.append(dict(case=case, first_interval_steps=divisions, first_substep_h=grid[1]/divisions,
                                       **first_interval.difference_metrics(p, stress, control)))
            for nodes in (80, 120):
                for outer in (False, True):
                    run = (control if nodes == 80 and not outer else
                           solver.run(family, design, N=nodes, steps=144, outer_modulus_anchor=outer))
                    p = run["p"]
                    anchor_rows.append(dict(case=case, nodes=nodes, anchor="outer" if outer else "inner",
                                            initial_MPa=p[0], final_MPa=p[-1], minimum_MPa=p.min(),
                                            retention_pct=100*p[-1]/p[0]))
            for nodes, divisions in ((80, 24), (120, 48)):
                t, fixed, free, strain, checks = axial_restraint.compare(design, nodes, divisions, family)
                save(f"axial-restraint/{case}_N{nodes}", time_h=t, fixed_MPa=fixed, free_MPa=free,
                     axial_strain=strain, **checks)
                for target in (1, 2):
                    result, err = matched_run(target, family, design, nodes, divisions)
                    save(f"matched-rate/target{target}_{case}_N{nodes}", time_h=t,
                         pressure_MPa=result["p"], max_relative_rate_error=err)
            if (family, design_id) in ((1, 0), (1, 2), (1, 3), (2, 1)):
                save(f"grid/{case}_N120_L96", **solver.run(family, design, N=120, steps=576))
            if (family, design_id) in ((1, 0), (4, 4)):
                fit = solver.Fit(family, design, 80)
                solution = solve_ivp(lambda _, y: fit.rate(y.reshape(2, 3, 80)).ravel(),
                                     (0, solver.TF), np.zeros(480), method="DOP853",
                                     t_eval=grid, rtol=1e-11, atol=1e-15)
                if not solution.success:
                    raise ValueError(solution.message)
                states = solution.y.T.reshape(-1, 2, 3, 80)
                p, u, stress = zip(*(fit.recover(state) for state in states))
                save(f"adaptive/{case}_DOP853_N80", t=grid, r=control["r"], p=p, u=u,
                     creep=states, stress=stress)
            if family == 1 and design_id in (0, 3):
                result = solver.run(family, design, N=40, steps=144)
                save(f"grid/{case}_N40", **result)
                hub = solver.Fit(family, design, 40).bodies[1]
                chen = cylinder_mechanics.chen_hub(hub, grid, result["p"])
                shaft_r, hub_r = solver.RADII
                displacement = benchmark_esposito.elastic_face_displacement
                compliance = displacement(hub_r, design[1], [-1, 0], 0) - displacement(shaft_r, design[0], [0, -1], 1)
                velocity = benchmark_esposito.steady_face_rate
                factor = (velocity(hub_r, 1, 0) - velocity(shaft_r, -1, 1)) / compliance
                initial = solver.DELTA / compliance
                reduced = initial * (1 + 3 * factor * initial**3 * grid)**(-1/3)
                save(f"literature/{case}_adapted", time_h=grid, coupled_MPa=result["p"], reduced_MPa=reduced,
                     hub_radius_mm=hub.r, chen_stress_MPa=chen, green_stress_MPa=result["stress"][:, 1])
            print(f"Computed sensitivity and benchmark comparisons for {case}", flush=True)
    save("first-interval/sweep", **columns(split_rows))
    save("first-interval/interior", **columns(first_interval.calculate_rows()))
    save("modulus-anchors", **columns(anchor_rows))
    for label, beta, nodes, divisions, method in (
            ("graded", graded_hub.HUB_BETA, 80, 24, "green"),
            ("refined", graded_hub.HUB_BETA, 120, 48, "green"),
            ("fd", graded_hub.HUB_BETA, 120, 48, "strong2"), ("uniform", 0, 80, 24, "green")):
        result = graded_hub.run_case(beta, nodes, divisions, method)
        save("graded-hub/" + label, **result)
    result = benchmark_you.calculate(40)
    save("literature/you", radius_mm=result["r"], green_MPa=result["stress"],
         analytical_MPa=benchmark_you.reference_stress(result["r"]))
    r, stress, _, _ = benchmark_nejad.integrate(40)
    save("literature/nejad", radius_mm=r, green_MPa=stress, analytical_MPa=benchmark_nejad.paper_stresses(r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    generate(parser.parse_args().database)
