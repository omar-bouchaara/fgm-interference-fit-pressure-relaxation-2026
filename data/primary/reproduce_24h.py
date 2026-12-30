"""Recompute the Alloy 617 and F1/D0 pressure sensitivities from exported CSV tables."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root.parent / "src"))
import creep_solver as cs
from section5_studies import primary_history, primary_tables


def read_table(name):
    with (here / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=False)


def emit(folder, filename, columns, rows):
    """Check all samples before writing to the new output folder."""
    expected = read_table(filename)
    keys = columns.split()
    if keys != list(expected[0]) or len(expected) != len(rows):
        raise ValueError("Unexpected columns or length in " + filename)
    skip = int(keys[0] == "protocol")
    if skip and [r["protocol"] for r in expected] != [r[0] for r in rows]:
        raise ValueError("Protocol mismatch in " + filename)
    want = np.array([[float(r[k]) for k in keys[skip:]] for r in expected])
    compare(np.array([r[skip:] for r in rows], dtype=float), want)
    with (folder / filename).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows(rows)
    print("Checked", len(rows), "rows in", filename, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the three comparison CSVs")
    out = parser.parse_args().output.resolve()
    if out.exists():
        parser.error("Choose a fresh output directory.")
    a = np.loadtxt(root / "section5/alloy617.csv", delimiter=",", skiprows=1)
    f = np.loadtxt(root / "section5/primary-f1.csv", delimiter=",", skiprows=1)
    t = a[:, 0]
    if a.shape != (263, 5) or t[-1] != 24 or f.shape != (582, 5) or f[-1, 0] != 1e6:
        raise ValueError("Unexpected primary-creep grids.")
    # Replay all four F1/D0 controls and both nominal Alloy 617 histories.
    # Use the verified stored F1 values for Pa differences between nearly equal MPa inputs.
    fresh_f, fresh_a = primary_tables()
    compare(fresh_f, f)
    compare(fresh_a, a)
    print("Recomputed F1/D0 and nominal Alloy 617 histories.", flush=True)
    calibration = json.loads((root / "calibration/calibration.json").read_text("utf-8"))
    first = {row["protocol"]: row for row in read_table("Fitting-sensitivity.csv")}
    laws = [("nominal", calibration["solver"]["combined"]), *calibration["window_sensitivity"].items()]
    curves, records = [], []
    with patch.multiple(cs, E0=149000., NU=.30, DELTA=.020, RADII=((25., 50.020), (50., 100.))):
        fit = cs.Fit(1, cs.DESIGNS[0], 160)
        for name, law in laws:
            tc = law["tc_h"]
            for body in fit.bodies:
                body.n = law["n"]
                body.B.fill(law["secondary_rate_ref_per_h"] / 60**body.n)
            sec, ps = primary_history(fit, t, (0., 0.))
            comb, pc = primary_history(fit, t, (tc, tc))
            if sec[0] != comb[0] or min(comb) <= 0 or min(sec) <= 0:
                raise ValueError("Contact check failed for " + name)
            z = 100 * (sec - comb) / sec
            compare(z[t == 1], float(first[name]["drop_1h_pct"]))
            if name == "nominal":
                compare(np.column_stack([sec, comb, ps, pc]), a[:, 1:])
            curves.append(z)
            i = np.argmax(z)
            print(name, "peak sampled reduction (%)", z[i], "at", t[i] * 60, "min", flush=True)
            records.extend([[name, *v] for v in zip(t, sec, comb, ps, pc, sec-comb, z, strict=True)])
    out.mkdir(parents=True)
    emit(out, "Alloy617-24h.csv",
         "protocol time_h secondary_MPa combined_MPa peak_eq_secondary_MPa peak_eq_combined_MPa difference_MPa difference_pct",
         records)
    fp = 100 * (f[:, 1] - f[:, 4]) / f[:, 1]
    emit(out, "F1-D0-full.csv",
         "time_h secondary_MPa shaft_primary_MPa hub_primary_MPa both_primary_MPa both_difference_Pa both_difference_pct",
         np.column_stack((f, 1e6 * (f[:, 1] - f[:, 4]), fp)))
    x = np.array(curves)
    rows = []
    for ti in (1/60, 5/60, .25, .5, 1, 2, 4, 8, 12, 24):
        i, = np.flatnonzero(t == ti)
        j, = np.flatnonzero(f[:, 0] == ti)
        rows.append([ti, *a[i, 1:3], a[i, 1]-a[i, 2], x[0, i], x[:, i].min(), x[:, i].max(),
                     1e6 * (f[j, 1] - f[j, 4]), fp[j]])
    emit(out, "Comparison.csv",
         "time_h alloy_secondary_MPa alloy_combined_MPa alloy_difference_MPa nominal_pct protocols_min_pct protocols_max_pct F1_both_difference_Pa F1_both_difference_pct",
         rows)


if __name__ == "__main__":
    main()
