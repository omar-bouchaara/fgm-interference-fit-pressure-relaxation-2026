"""Check the printed values in supplementary Tables S1–S3 at their stated precision."""
import csv
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[1] / "data" / "reference"


def _compare(filename, expected_count, results):
    # Each row ends in two printed results. The preceding columns identify the case and grid.
    actual = {}
    for row in results:
        key = tuple(str(value) for value in row[:-2])
        if key in actual:
            raise ValueError(f"{filename}: duplicate entry for {key}.")
        actual[key] = row[-2:]
    with (REFERENCE / filename).open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        expected = list(rows)
    if len(expected) != expected_count:
        raise ValueError(f"{filename} must contain {expected_count} data rows.")
    for row in expected:
        key = tuple(row[:-2])
        values = actual.pop(key, None)
        if values is None:
            raise ValueError(f"{filename}: missing or duplicate entry for {key}.")
        for name, printed, value in zip(header[-2:], row[-2:], values, strict=True):
            digits = len(printed.partition(".")[2])
            if not isinstance(value, (int, float)) or f"{value:.{digits}f}" != printed:
                raise ValueError(f"{filename}: {key} {name} is {value}, expected {printed}.")
    if actual:
        raise ValueError(f"{filename}: unexpected entries {sorted(actual)}.")


def check_exports(matrix, comparisons):
    """Check the printed S1–S3 values directly from the distributed CSVs."""
    initial, final = matrix[0], matrix[-1]
    if float(initial["time_h"]) != 0 or float(final["time_h"]) != 1e6:
        raise ValueError("Table S1 requires the assembly and million-hour pressures.")
    _compare("table-s1.csv", 20, (
        (column.removesuffix("_MPa"), float(final[column]),
         100 * float(final[column]) / float(initial[column]))
        for column in initial if column.endswith("_MPa")
    ))
    _compare("tables-s2-s3.csv", 54, (
        (row["case"], row["nodes"], row["substeps"],
         float(row["green_pressure_max_diff_pct"]), float(row["green_stress_norm_diff_pct"]))
        for row in comparisons
    ))


def check_supplement(db):
    """Compare Green endpoints and constrained-interface MAPDL comparisons with the supplement."""
    if db.execute("PRAGMA user_version").fetchone()[0] != 4:
        raise ValueError("Tables S1–S3 require the constraint-equation paper-data.sqlite (version 4).")

    endpoints = db.execute("""
        SELECT final.case_id, final.pressure_MPa, 100.0 * final.pressure_MPa / initial.pressure_MPa
        FROM pressure_history AS initial JOIN pressure_history AS final USING (case_id, run_id)
        WHERE initial.time_h = 0 AND final.time_h = 1000000
    """)
    _compare("table-s1.csv", 20, endpoints)

    comparisons = db.execute("""
        SELECT case_id, nodes, substeps, green_pressure_max_diff_pct, green_stress_norm_diff_pct
        FROM mapdl_green_comparison
    """)
    _compare("tables-s2-s3.csv", 54, comparisons)
