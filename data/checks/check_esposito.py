"""Verify case C against the 20 reported FE pressures from Esposito et al. (2020).

L. Esposito, M. Bruno and A. Bertocco, International Journal of Pressure
Vessels and Piping 185, 104126, Fig. 3. DOI 10.1016/j.ijpvp.2020.104126.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_table(name, columns, count):
    """Validate every row, including case D in the shared Figure 4 table."""
    header = columns.split()
    cases, values = [], []
    with (HERE.parent / name).open(newline="", encoding="utf-8-sig") as stream:
        try:
            rows = list(csv.reader(stream, strict=True))
        except (csv.Error, UnicodeError) as exc:
            raise ValueError(f"Invalid CSV in {name}: {exc}") from exc
        if not rows or rows[0] != header:
            raise ValueError(f"{name} is empty or has unexpected columns")
        for line, row in enumerate(rows[1:], 2):
            if len(row) != len(header):
                raise ValueError(f"{name} record {line} needs {len(header)} fields")
            if header[0] == "case_id":
                cases.append(row.pop(0))
            try:
                values.append([float(value) for value in row])
            except ValueError as exc:
                raise ValueError(f"{name} record {line} has an invalid number") from exc
    data = np.asarray(values)
    if len(values) != count or not np.isfinite(data).all():
        raise ValueError(f"{name} needs {count} finite data rows")
    if cases:
        if np.any(data[:, 0] < 0) or np.any(data[:, 1] <= 0):
            raise ValueError(f"{name} needs nonnegative times and positive pressures")
        labels = np.asarray(cases)
        for case, size in (("C", 20), ("D", 11)):
            points = data[labels == case]
            if len(points) != size or not np.all(np.diff(points[:, 0]) > 0):
                raise ValueError(f"{name} needs {size} ordered case {case} markers")
        return data[labels == "C"]
    return data


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    data = read_table("checks/esposito-green.csv", "time_h pressure_MPa", 1551)
    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError("checks/esposito-green.csv times must increase")
    times, pressures = data.T
    results = read_table("checks/esposito-markers.csv", "time_h FE_MPa Green_MPa Green_minus_FE_MPa", 20)
    t, fe, expected_pressure, expected_gap = results.T
    if not (times[0] <= t[0] and t[-1] <= times[-1] and np.all(np.diff(t) > 0)):
        raise ValueError("checks/esposito-markers.csv times must increase within the Green time range")
    reference = read_table("section5/esposito-markers.csv", "case_id time_h pressure_MPa", 31)
    if not np.array_equal(results[:, :2], reference):
        raise ValueError("Case C differs between checks/esposito-markers.csv and section5/esposito-markers.csv")
    green = np.interp(t, times, pressures)
    gap = green - fe
    if not (np.allclose(green, expected_pressure, rtol=0, atol=1e-10) and
            np.allclose(gap, expected_gap, rtol=0, atol=1e-10)):
        raise ValueError("checks/esposito-markers.csv disagrees with the Green pressure interpolation")
    print(f"First comparison at {t[0]:.3f} h, Green minus FE {gap[0]:+.6f} MPa")
    print(f"Maximum absolute difference for the remaining 19 points {max(abs(gap[1:])):.6f} MPa")
    print("All 20 case C comparisons passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Esposito check failed: {exc}") from None
