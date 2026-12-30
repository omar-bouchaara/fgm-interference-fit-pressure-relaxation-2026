"""Offline Figure 4 and Table 2 replay. Run python -B data/literature/replay.py NEW_OUTPUT."""
import argparse
import csv
import io
import os
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "src"))
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image
import section5_export as plot
import section5_literature as check


def read(name):
    return list(csv.DictReader(io.StringIO((ROOT / name).read_bytes().decode("utf-8-sig"))))


def columns(rows, names):
    return np.array([[float(row[n]) for n in names] for row in rows]).T


def reference(base, name):
    with np.load(HERE / Path(name).name, allow_pickle=False) as data:
        return dict(data)


def write(path, header, rows):
    expected = read("section5/" + path.name)
    if list(header) != list(expected[0]) or len(rows) != len(expected):
        raise ValueError("Unexpected table layout in " + path.name)
    for row, saved in zip(rows, expected, strict=True):
        for x, s in zip(row, saved.values(), strict=True):
            if x is None or isinstance(x, str):
                if (x or "") != s:
                    raise ValueError("Unexpected label in " + path.name)
            else:
                np.testing.assert_allclose(float(x), float(s), rtol=1e-8,
                                           atol=1e-20 if path.name == "table2-literature.csv" else 1e-9)
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    c_rows = read("exports/literature__esposito.csv")
    c = {k: np.array([float(row[k]) for row in c_rows]) for k in c_rows[0]}
    d = columns(read("section5/esposito-d.csv"), ("time_h", "free_hub_MPa", "both_fixed_MPa"))
    markers = read("section5/esposito-markers.csv")
    if markers != read("exports/esposito-markers.csv"):
        raise ValueError("Inconsistent marker lists")
    groups = []
    for case, count in (("C", 20), ("D", 11)):
        rows = [m for m in markers if m["case_id"] == case]
        if len(rows) != count:
            raise ValueError("Incorrect marker count for " + case)
        groups.extend(columns(rows, ("time_h", "pressure_MPa")))
    plot.pressure_figure(c, d, *groups, output)
    with Image.open(output / "esposito.png") as made, Image.open(
            io.BytesIO((ROOT / "section5/esposito.png").read_bytes())) as saved:
        identical = np.array_equal(np.asarray(made.convert("RGB")), np.asarray(saved.convert("RGB")))
    print("Figure 4 matches pixel for pixel." if identical else
          "Rendering differs. Compare local Matplotlib, Pillow and font versions.")
    # Give the archived exporter its two small lookup tables entirely in memory.
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE section5_chen_markers(component TEXT, radius_mm REAL, fe_stress_MPa REAL)")
        db.executemany("INSERT INTO section5_chen_markers VALUES (:component,:radius_mm,:fe_stress_MPa)",
                       read("section5/chen-markers.csv"))
        db.execute("CREATE TABLE section5_jahed(time_h REAL, stress_MPa REAL, primary_strain REAL)")
        db.executemany("INSERT INTO section5_jahed VALUES (:time_h,:stress_MPa,:primary_strain)",
                       read("section5/jahed.csv"))
        with patch.object(check, "_reference_arrays", reference):
            check.export(None, db, c, d, *groups, output, write)
    finally:
        db.close()
    print("Verified 22 Table 2 rows, 14 diagnostics, 82,000 Esposito trial pressures and Table S5.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
