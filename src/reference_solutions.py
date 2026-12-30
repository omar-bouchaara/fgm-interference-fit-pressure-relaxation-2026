"""Recompute the five F3/D4 numerical references into a working SQLite database."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.interpolate import CubicSpline

import creep_solver as solver
from results_db import check_working_database, save_reference


class BandedSpline(solver.Spline):
    """Construct the same not-a-knot spline using the banded SciPy solve."""
    def __init__(self, r, y):
        self.r, self.y = r, np.asarray(y)
        self.h = r[1] - r[0]
        self.M = CubicSpline(r, self.y, axis=-1)(r, 2)


def generate(database):
    database = check_working_database(database)
    base = solver.run(family=3, design=solver.DESIGNS[4], N=513, steps=1152)
    save_reference(database, "reference.npz", base)
    print("Saved 513-node Green reference", flush=True)
    times, radii = base["t"], base["r"]
    del base
    with patch.object(solver, "Spline", BandedSpline):
        fine = solver.run(family=3, design=solver.DESIGNS[4], N=1025, steps=1152)
        save_reference(database, "reference_N1025_M192.npz", fine)
        del fine
        print("Saved 1025-node spatial reference", flush=True)
        fine = solver.run(family=3, design=solver.DESIGNS[4], N=513, steps=2304)
        np.testing.assert_array_equal(fine["t"][::2], times)
        save_reference(database, "F3_D4_Green_N513_L384.npz", {k: fine[k] for k in ("t", "r", "p", "stress")})
        del fine
        print("Saved 2304-step temporal reference", flush=True)

    previous = None
    for nodes in (201, 401, 801):
        fd = solver.run(family=3, design=solver.DESIGNS[4], N=nodes, steps=1152, method="strong2_factorized")
        np.testing.assert_array_equal(fd["t"], times)
        stress = np.stack([CubicSpline(fd["r"][b], fd["stress"][:, b], axis=-1)(radii[b])
                           for b in range(2)], axis=1)
        current = {"p": fd["p"], "stress": stress}
        del fd
        if previous is not None:
            fields = {k: (4 * current[k] - previous[k]) / 3 for k in current}
            name = f"F3_D4_FD_{(nodes+1)//2}_{nodes}_on_Green513.npz"
            save_reference(database, name, dict(t=times, r=radii, **fields))
            print(f"Saved {name}", flush=True)
        previous = current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    generate(parser.parse_args().database)
