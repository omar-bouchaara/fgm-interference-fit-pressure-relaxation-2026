"""Verify the Alloy 617 pressure histories and trial pressures for Table S7.

The replay starts from the archived nominal parameters. Use --output to save
the corrected histories and trial minima in a new directory.
"""
from pathlib import Path
from unittest.mock import patch
import argparse
import csv
import os
import sys

for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
PRIMARY = HERE.parent / "primary"
sys.path.insert(0, str(HERE.parents[1] / "src"))
import creep_solver as solver
from section5_studies import primary_history

# The time grids define the published slope correction. They contain no measurements.
WINDOW = np.linspace(1., 2., 41)
ANCHOR = .1
EARLY = np.geomspace(.11, 1., 50)
D = EARLY - ANCHOR
X = 2 * (np.sqrt(EARLY) - np.sqrt(ANCHOR))
A = (X @ D) / (X @ X)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-11, atol=2e-11)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def slope(y):
    center = WINDOW - WINDOW.mean()
    return center @ (y - y.mean()) / (center @ center)


G = slope(2 * np.sqrt(WINDOW))


def consistent(n, rate, u):
    """Apply the closed-form correction to the nominal Table S7 parameters."""
    denominator = 1 - G * (u + A)
    require(denominator > 0, "Invalid fitting windows")
    updated = u / denominator
    return n, rate / (1 + G * updated), updated


def pair(law, grid):
    n, rate, u = law
    with patch.multiple(solver, E0=149000., NU=.30, DELTA=.020,
                        RADII=((25., 50.020), (50., 100.))):
        fit = solver.Fit(1, solver.DESIGNS[0], 160, method="green")
        for wall in fit.bodies:
            wall.n = n
            wall.B.fill(rate / 60.**n)
        recover = fit.recover
        series, stats = [], []
        for mode, tc in enumerate([0., u*u]):
            calls = []

            def observed(state):
                result = recover(state)
                calls.append(result[0])
                return result

            with patch.object(fit, "recover", observed):
                p, vm = primary_history(fit, grid, (tc, tc))
            # Initial output, then eight stage calls and one saved state per interval.
            calls = np.array(calls)
            require(calls.size == 1 + 9*(len(grid) - 1), "Unexpected recovery count")
            require(np.isfinite(calls).all() and calls.min() > 0, "Loss of contact")
            np.testing.assert_array_equal(calls[::9], p)
            trials = calls[1:].reshape(-1, 9)[:, :8].ravel()
            i = int(np.argmin(trials))
            stats.append([mode, len(trials), trials[i], i // 4 + 1, i % 4 + 1])
            series.append((p, vm))
    (secondary, vs), (combined, vc) = series
    reduction = secondary - combined
    return np.column_stack((grid, secondary, combined, vs, vc, reduction,
                            100 * reduction / secondary)), stats


def verify_table(name, header, values, output):
    with (HERE / name).open(encoding="utf8", newline="") as f:
        reader = csv.reader(f)
        require(next(reader) == header.split(), f"{name} columns changed")
        close(values, np.array(list(reader), dtype=float))
    if output:
        with (output / name).open("x", encoding="utf8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for recomputed tables")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)

    row, = [r for r in read_table(PRIMARY / "Fitting-sensitivity.csv")
            if r["protocol"] == "nominal"]
    nominal = (float(row["exponent"]), float(row["q60_per_h"]),
               np.sqrt(float(row["crossover_s"]) / 3600.))
    adjusted = consistent(*nominal)

    reference = [r for r in read_table(PRIMARY / "Alloy617-24h.csv")
                 if r["protocol"] == "nominal"]
    grid = np.array([float(r["time_h"]) for r in reference])
    require(len(grid) == 263 and grid[0] == 0 and grid[-1] == 24 and
            ANCHOR in grid and 1 in grid and np.all(np.diff(grid) > 0), "Unexpected time grid")
    columns = ("time_h secondary_MPa combined_MPa peak_eq_secondary_MPa "
               "peak_eq_combined_MPa difference_MPa difference_pct")
    first, _ = pair(nominal, grid)
    close(first, [[float(r[k]) for k in columns.split()] for r in reference])
    second, trials = pair(adjusted, grid)
    require(sum(row[1] for row in trials) == 4192, "Unexpected additional stage count")
    verify_table("consistent.csv", columns, second, args.output)
    verify_table("stages.csv", "combined RK4_trials minimum_MPa substep stage",
                 trials, args.output)

    frac = G * nominal[2]
    print(f"g = {G:.9f}, A = {A:.9f}")
    print(f"Primary increment to window slope: {100*frac:.5f}% of asymptotic rate, "
          f"{100*frac/(1+frac):.5f}% of fitted slope")
    print("Maximum nominal stresses from 0.1 h (MPa)", first[grid >= ANCHOR, 3:5].max(axis=0))
    for name, (n, rate, u), data in [("Nominal", nominal, first),
                                     ("Slope-consistent", adjusted, second)]:
        print(f"{name}   n = {n:.8f}   q60 = {rate:.10f} /h   crossover = {3600*u*u:.5f} s")
        for t in (1, 24):
            r, = data[grid == t]
            print(f"  {t:2d} h   {r[1]:.6f} -> {r[2]:.6f} MPa   {r[6]:.6f}%")
    print(f"Additional pair: 4192 positive trial pressures, minimum "
          f"{min(row[2] for row in trials):.10f} MPa.")


if __name__ == "__main__":
    main()
