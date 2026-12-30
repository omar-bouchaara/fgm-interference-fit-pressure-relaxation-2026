"""Measure the 56 cost/accuracy candidates on this machine in seven shuffled rounds."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

# Native numerical libraries read thread settings when the interpreter loads them.
THREAD_ENV = dict.fromkeys((
    "OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "MKL_NUM_THREADS",
    "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
), "1")
THREAD_ENV["MKL_DOMAIN_NUM_THREADS"] = "MKL_DOMAIN_ALL=1"


def measure(database):
    """Launch a fresh benchmark even when the caller has already initialized BLAS."""
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--database", str(database)],
                   env={**os.environ, **THREAD_ENV}, check=True)


def _measure(database):
    import numpy as np
    import scipy
    from scipy.interpolate import CubicSpline
    import creep_solver as solver
    from results_db import _reference_arrays, _snapshot, save_reference

    with _snapshot(database) as db:
        ref = _reference_arrays(db, "reference.npz")
    common_pressure = ref["p"][::96]
    interpolate = [CubicSpline(ref["r"][b], ref["stress"][::96, b], axis=-1) for b in range(2)]
    cases = [(method, n, div) for method, nodes in (
        ("green", (20,40,80,120,200,300)), ("strong2_factorized", (20,40,80,120,200,300,600,900)))
             for n in nodes for div in (2,4,8,16)]
    samples = np.empty((len(cases),7))
    errors = []
    for method, n, div in cases:
        solver.second_derivative_map.cache_clear()
        run = solver.run(N=n, steps=6*div, method=method)
        stride = div // 2
        stress = np.stack([interpolate[b](run["r"][b]) for b in range(2)], axis=1)
        pressure_pct = 100*np.max(np.abs(run["p"][::stride]-common_pressure)/np.abs(common_pressure))
        stress_pct = 100*np.linalg.norm(run["stress"][::stride]-stress)/np.linalg.norm(stress)
        errors.append((run["seconds"], pressure_pct, stress_pct))
    for n in sorted({n for method,n,_ in cases if method=="green"}):
        solver.second_derivative_map(n)
    rng = random.Random(20261117)
    for i in range(7):
        order = list(range(len(cases)))
        rng.shuffle(order)
        for j in order:
            method, nodes, divisions = cases[j]
            samples[j,i] = solver.run(N=nodes, steps=6*divisions, method=method)["seconds"]
        print(f"Measured timing round {i+1}/7", flush=True)
    cold, p, s = np.asarray(errors).T
    blas = []
    for package in (np, scipy):
        config = package.show_config(mode="dicts")["Build Dependencies"]["blas"]
        blas.append({"package": package.__name__, "name": config["name"], "version": config["version"]})
    save_reference(database, "evidence/timing.npz", dict(
        method=[c[0] for c in cases], nodes=[c[1] for c in cases], divisions=[c[2] for c in cases],
        cold_seconds=cold, samples_seconds=samples, median_seconds=np.median(samples,axis=1),
        pressure_error_pct=p, stress_error_pct=s, operating_system=platform.platform(),
        processor=platform.processor(), python=sys.version, numpy=np.__version__,
        scipy=scipy.__version__, blas=json.dumps(blas, sort_keys=True),
        thread_environment=json.dumps({key: os.environ[key] for key in THREAD_ENV}, sort_keys=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    database = parser.parse_args().database
    if all(os.environ.get(key) == value for key, value in THREAD_ENV.items()):
        _measure(database)
    else:
        measure(database)
