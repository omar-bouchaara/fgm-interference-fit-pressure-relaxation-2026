"""Sensitivity to the first RK4 step and its interior sampling times."""
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp

import creep_solver as solver

NODES = 80
DIVISIONS = 24
SPLITS = (1, 2, 4, 8, 16, 32, 64)


def run_on_grid(family, design, grid):
    # Supply just the time table. All steps, including the first substeps,
    # use the production solver's RK4 update and field recovery.
    with patch.object(solver, "time_grid", return_value=grid):
        return solver.run(family, design, N=NODES, steps=len(grid) - 1)


def split_history(family, design, times, count):
    before_first_endpoint = np.linspace(0, times[1], count, endpoint=False)
    grid = np.concatenate((before_first_endpoint, times[1:]))
    result = run_on_grid(family, design, grid)
    common = np.r_[0, count:len(grid)]
    np.testing.assert_array_equal(result["t"][common], times)
    return result["p"][common], result["stress"][common]


def difference_metrics(pressure, stress, control):
    dp = np.abs(pressure - control["p"])
    ds = np.abs(stress - control["stress"])
    return {
        "t1_pressure_abs_MPa": dp[1],
        "t1_stress_max_abs_MPa": ds[1].max(),
        "history_pressure_max_abs_MPa": dp.max(),
        "history_stress_max_abs_MPa": ds.max(),
        "history_pressure_max_relative_pct": 100 * np.max(dp / np.abs(control["p"])),
        "history_stress_relative_L2_pct": 100 * np.linalg.norm(ds) / np.linalg.norm(control["stress"]),
    }


def adaptive_fields(fit, times, *, rtol, atol, max_step):
    shape = (2, 3, NODES)

    def rate(time, state):
        return fit.rate(state.reshape(shape)).ravel()

    sol = solve_ivp(rate, (0.0, times[-1]), np.zeros(shape).ravel(),
                    t_eval=times, method="DOP853", rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    np.testing.assert_array_equal(sol.t, times)
    recovered = [fit.recover(y.reshape(shape)) for y in sol.y.T]
    pressure = np.array([f[0] for f in recovered])
    stress = np.array([f[2] for f in recovered])
    if not (np.isfinite(pressure).all() and np.isfinite(stress).all()):
        raise ValueError("Nonfinite field in the adaptive reference")
    return pressure, stress


def metrics(case, md, count, sample, times, pressure, stress, reference, check,
            reference_times, radii):
    ix = np.searchsorted(reference_times, times)
    np.testing.assert_array_equal(reference_times[ix], times)
    ref_p, ref_s = reference[0][ix], reference[1][ix]
    change = ref_s - reference[1][0]
    t, body, component, node = np.unravel_index(np.abs(change).argmax(), change.shape)
    return {
        "case": case, "divisions_per_decade": md, "first_interval_steps": count,
        "sample": sample, "times_compared": len(times),
        "first_sample_h": times[0], "last_sample_h": times[-1],
        "rk4_dop853_max_abs_pressure_MPa": np.max(np.abs(pressure - ref_p)),
        "rk4_dop853_max_abs_stress_MPa": np.max(np.abs(stress - ref_s)),
        "dop853_repeat_max_abs_pressure_MPa": np.max(np.abs(check[0][ix] - ref_p)),
        "dop853_repeat_max_abs_stress_MPa": np.max(np.abs(check[1][ix] - ref_s)),
        "max_abs_pressure_change_since_assembly_MPa": np.max(np.abs(ref_p - reference[0][0])),
        "largest_stress_change_since_assembly_MPa_signed": change[t, body, component, node],
        "stress_change_time_h": times[t], "stress_change_body": ("shaft", "hub")[body],
        "stress_change_component": ("radial", "hoop", "axial")[component],
        "stress_change_radius_mm": radii[body][node],
    }


def calculate_rows():
    # First endpoints of the five schedules in the manuscript's temporal ladder.
    endpoints = {md: solver.time_grid(6 * md)[1] for md in (3, 6, 12, 24, 48)}
    finest_grid = np.linspace(0, endpoints[DIVISIONS], max(SPLITS) + 1)
    reference_times = np.unique(np.r_[finest_grid, list(endpoints.values())])
    rows = []
    for family in range(1, 5):
        for design_number, design in enumerate(solver.DESIGNS):
            case = f"F{family}/D{design_number}"
            fit = solver.Fit(family, design, N=NODES)
            reference = adaptive_fields(fit, reference_times, rtol=1e-12, atol=1e-18,
                                        max_step=reference_times[-1] / 32)
            repeat = adaptive_fields(fit, reference_times, rtol=1e-10, atol=1e-16,
                                     max_step=reference_times[-1] / 8)

            for md, t1 in endpoints.items():
                result = run_on_grid(family, design, np.array([0.0, t1]))
                rows.append(metrics(case, md, 1, "first endpoint", result["t"][1:],
                                    result["p"][1:], result["stress"][1:], reference,
                                    repeat, reference_times, result["r"]))

            for count in SPLITS[1:]:
                grid = finest_grid[::max(SPLITS) // count]
                result = run_on_grid(family, design, grid)
                # Only committed interior states. The original unsplit step has none.
                interior = slice(1, -1)
                rows.append(metrics(case, DIVISIONS, count, "interior nodes",
                                    result["t"][interior], result["p"][interior],
                                    result["stress"][interior], reference, repeat,
                                    reference_times, result["r"]))

    return rows
