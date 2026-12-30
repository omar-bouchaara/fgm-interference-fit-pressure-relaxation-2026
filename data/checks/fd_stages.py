"""Replay direct FD/RK4 on all twenty principal grids, observing every trial.

Example from the repository root
    python -B data/checks/fd_stages.py new-fd-stages.csv

The RK4 loop here uses the supplied spatial solver and constitutive law. It
checks FD endpoint and committed minima against the packaged comparison.
Overlapping configurations refer to the 757-replay study, irrespective of
whether its original logs are available in the extracted folder.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


def replay(solver, family, design_id, reference):
    case = f"F{family}/D{design_id}"
    fit = solver.Fit(family, solver.DESIGNS[design_id], 80, "strong2")
    creep = np.zeros((2, 3, 80))
    trials = np.empty((144, 4))
    for j, dt in enumerate(np.diff(solver.time_grid(144))):
        def stage(state, m):
            pressure, _, stress = fit.recover(state)
            trials[j, m] = pressure
            return fit.rate_from_stress(stress)

        k1 = stage(creep, 0)
        k2 = stage(creep + dt * k1 / 2, 1)
        k3 = stage(creep + dt * k2 / 2, 2)
        k4 = stage(creep + dt * k3, 3)
        creep += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    final = float(fit.recover(creep)[0])
    # k1 reuses the committed state at the start of each step.
    saved_min = min(float(trials[:, 0].min()), final)
    if not np.isfinite(trials).all() or trials.min() <= 0 or not math.isfinite(final) or final <= 0:
        raise ValueError(f"{case} has a nonpositive or nonfinite pressure")
    np.testing.assert_allclose(
        [saved_min, final],
        [float(reference["min_FD_pressure_MPa"]), float(reference["final_FD_pressure_MPa"])],
        rtol=1e-10, atol=1e-10, err_msg=case,
    )
    j, m = np.unravel_index(trials.argmin(), trials.shape)
    # supplement/verification-grid-stages.csv, filtered to
    # strong2 at N = 80 and 144 steps, identifies exactly nine overlaps.
    group = "additional"
    if case in {"F1/D0", "F1/D2", "F1/D3", "F2/D1"}:
        group = "four-case grid study"
    elif family == 4:
        group = "local comparator to MAPDL"
    return dict(case=case, method="strong2", nodes=80, steps=144,
                trial_count=trials.size, min_trial_MPa=float(trials[j, m]),
                min_step=int(j + 1), min_stage=int(m + 1),
                min_committed_MPa=saved_min, final_FD_pressure_MPa=final, group=group)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Path for a new CSV file")
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                     help="Directory containing src and data/checks (default: this repository)")
    args = cli.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "src"))
    import creep_solver as solver

    path = root / "data" / "checks" / "twenty-FD-pairs.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        refs = {r["case"]: r for r in csv.DictReader(file)}
    rows = [replay(solver, f, d, refs[f"F{f}/D{d}"]) for f in range(1, 5) for d in range(5)]
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = min(rows, key=lambda r: r["min_trial_MPa"])
    print("All trials finite and positive", sum(r["trial_count"] for r in rows))
    print("Minimum (MPa)", best["min_trial_MPa"], best["case"],
          "step", best["min_step"], "stage", best["min_stage"])
    print("Trials outside the 757 replays",
          sum(r["trial_count"] for r in rows if r["group"] == "additional"))


if __name__ == "__main__":
    main()
