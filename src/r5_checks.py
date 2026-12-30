"""Offline checks for supplementary Tables S6 and S7 and their RK4 trial records."""
import csv
import json
import math
from itertools import product
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
GRIDS = ((80, 24), (120, 48))  # nodes per wall, divisions per decade

# Printed values from supplementary.tex. Only the first grid is printed in S6.
# Matching stress in MPa -> positive count, minimum and maximum difference in MPa.
S6 = {25: (0, "-1.6494", "-0.0114"),
      35: (10, "-0.2602", "+0.2894"),
      50: (20, "+0.0097", "+1.3005")}
# Calibration and hours -> secondary MPa, combined MPa, reduction in percent.
S7 = {("nominal", 1): ("15.414", "15.028", "2.50"),
      ("corrected", 1): ("15.762", "14.993", "4.87"),
      ("nominal", 24): ("8.840", "8.756", "0.95"),
      ("corrected", 24): ("9.199", "9.012", "2.04")}


def _rows(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_matching():
    cases = list(product((1, 2), range(5), ("constant_5", "graded_4_to_5")))
    deltas = {}
    for row in _rows("revision-export/matching.csv"):
        grid = int(row["nodes"]), int(row["div"])
        case = int(row["family"]), int(row["design"]), row["alternative"]
        key = grid, float(row["match_MPa"]), case
        _require(key not in deltas, f"Duplicate Table S6 comparison: {key}")
        delta = float(row["alternative_final_MPa"]) - float(row["control_final_MPa"])
        _require(math.isfinite(delta) and abs(delta - float(row["delta_MPa"])) < 1e-12,
                 f"Inconsistent Table S6 pressure difference: {key}")
        deltas[key] = delta
    _require(set(deltas) == set(product(GRIDS, S6, cases)), "Unexpected Table S6 case coverage")

    pending = set(product(GRIDS, S6))
    for row in _rows("revision-export/ranges.csv"):
        grid = int(row["nodes"]), int(row["div"])
        stress = float(row["match_MPa"])
        _require((grid, stress) in pending, f"Unexpected Table S6 range: {grid}, {stress}")
        pending.remove((grid, stress))
        values = [deltas[grid, stress, case] for case in cases]
        count = sum(x > 0 for x in values)
        low, high = min(values), max(values)
        _require(count == int(row["positive"]) and abs(low - float(row["min_MPa"])) < 1e-12
                 and abs(high - float(row["max_MPa"])) < 1e-12,
                 f"Table S6 range disagrees with individual cases: {grid}, {stress}")
        if grid == GRIDS[0]:
            _require((count, f"{low:+.4f}", f"{high:+.4f}") == S6[stress],
                     f"Table S6 differs at {stress:g} MPa")
    _require(not pending, f"Missing Table S6 ranges: {pending}")
    for stress, case in product(S6, cases):
        coarse, fine = (deltas[grid, stress, case] for grid in GRIDS)
        _require(coarse * fine > 0 and abs(fine - coarse) < 4.8e-5,
                 f"Table S6 refinement check failed: {stress} MPa, {case}")
    return {(f"matched {stress}", f"F{family}/D{design} {shape}", grid)
            for grid, stress, (family, design, shape) in product(GRIDS, S6, cases)}


def _check_trials(row, count_key, step_key, steps):
    minimum = float(row["minimum_MPa"])
    _require(int(row[count_key]) == 4 * steps and 1 <= int(row[step_key]) <= steps
             and 1 <= int(row["stage"]) <= 4 and math.isfinite(minimum) and minimum > 0,
             f"Invalid RK4 trial record: {row}")


def _check_extra_trials(expected):
    # These checks overlap the original 757 replays and are counted separately.
    expected.update(("graded example", name, grid) for grid in GRIDS
                    for name in ("graded", "bore", "equal_preload"))
    total = 0
    for row in _rows("checks/extra-trials.csv"):
        grid = int(row["nodes"]), int(row["divisions"])
        key = row["group"], row["case"], grid
        _require(key in expected, f"Unexpected or duplicate trial replay: {key}")
        expected.remove(key)
        _check_trials(row, "trials", "step", 6 * grid[1])
        _require(0 <= float(row["endpoint_error_MPa"]) < 1e-9, f"Replay endpoint differs: {key}")
        total += int(row["trials"])
    _require(not expected and total == 108864, "Expected 126 replays with 108,864 RK4 trials")


def _check_slope():
    nominal = [r for r in _rows("primary/Alloy617-24h.csv") if r["protocol"] == "nominal"]
    corrected = _rows("slope/consistent.csv")
    times = [float(r["time_h"]) for r in nominal]
    _require(len(times) == 263 and times == sorted(set(times)) and times[0] == 0
             and 1 in times and times[-1] == 24 and times == [float(r["time_h"]) for r in corrected],
             "Unexpected Table S7 output times")
    for label, history in (("nominal", nominal), ("corrected", corrected)):
        for t, row in zip(times, history):
            secondary, combined = float(row["secondary_MPa"]), float(row["combined_MPa"])
            _require(secondary > 0 and combined > 0, f"Invalid pressure for {label} at {t} h")
            drop = secondary - combined
            reduction = 100 * drop / secondary  # Use unrounded pressure values.
            _require(abs(drop - float(row["difference_MPa"])) < 1e-12
                     and abs(reduction - float(row["difference_pct"])) < 1e-12,
                     f"Inconsistent Table S7 reduction for {label} at {t} h")
            if (label, t) in S7:
                printed = f"{secondary:.3f}", f"{combined:.3f}", f"{reduction:.2f}"
                _require(printed == S7[label, t], f"Table S7 differs for {label} at {t} h")

    stages = _rows("slope/stages.csv")
    _require(sorted(r["combined"] for r in stages) == ["0", "1"], "Missing slope-corrected pair")
    for row in stages:
        _check_trials(row, "RK4_trials", "substep", 2 * (len(times) - 1))


def check_alloy_summaries():
    """Cross-check the stored Alloy 617 tables against the reported calibration."""
    summary = json.loads((DATA / "calibration/calibration.json").read_text(encoding="utf-8"))
    stresses = {45, 60, 75}
    laws = {"nominal": summary["solver"]["combined"], **summary["window_sensitivity"]}
    fits = _rows("primary/Fitting-sensitivity.csv")
    _require(len(fits) == 4 and {r["protocol"] for r in fits} == set(laws), "Alloy 617 protocols")
    for row in fits:
        law = laws[row["protocol"]]
        for name, expected in (("exponent", law["n"]),
                               ("q60_per_h", law["secondary_rate_ref_per_h"]),
                               ("crossover_s", 3600 * law["tc_h"])):
            _require(math.isclose(float(row[name]), expected, rel_tol=1e-12),
                     f"Alloy 617 {row['protocol']} {name}")

    slopes = _rows("primary/Coupon-slopes.csv")
    windows = [(0.1, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 6)]
    expected = set(product(stresses, windows))
    shared = {(1, 2): "secondary_slope_1_2h", (2, 6): "slope_2_6h"}
    for row in slopes:
        stress = int(row["stress_MPa"])
        window = float(row["start_h"]), float(row["end_h"])
        value = float(row["slope_microstrain_per_h"]) * 1e-6
        _require((stress, window) in expected and math.isfinite(value) and value > 0,
                 f"Alloy 617 slope at {stress} MPa over {window} h")
        expected.remove((stress, window))
        if window in shared:
            reference = summary["tests"][str(stress)][shared[window]]
            _require(math.isclose(value, reference, rel_tol=1e-12), "Alloy 617 slope mismatch")
    _require(not expected, "Missing Alloy 617 slopes")

    rows = _rows("slope/holdouts.csv")
    _require(len(rows) == 3 and {int(r["omitted_MPa"]) for r in rows} == stresses,
             "Alloy 617 holdout coverage")
    for row in rows:
        omitted = int(row["omitted_MPa"])
        record = summary["leave_one_stress_out"][str(omitted)]
        _require(sorted(record["train_mpa"]) == sorted(stresses - {omitted}), "Holdout stress set")
        for key in ("nominal_secondary_ue", "nominal_combined_ue",
                    "consistent_secondary_ue", "consistent_combined_ue"):
            error = float(row[key])
            _require(math.isfinite(error) and error >= 0, "Invalid Alloy 617 holdout error")
        # Only the nominal errors have a second record in the calibration summary.
        _require(float(row["nominal_secondary_ue"]) == record["norton_rmse_microstrain"]
                 and float(row["nominal_combined_ue"]) == record["combined_rmse_microstrain"],
                 f"Alloy 617 nominal holdout mismatch at {omitted} MPa")


def check_revision():
    """Validate the stored matching, stage and slope results without running a solver."""
    _check_extra_trials(_check_matching())
    _check_slope()
    check_alloy_summaries()
    print("Checked four stored Alloy 617 parameter sets, 15 slope records and three holdout rows.")
    print("Tables S6 and S7 verified, including 60 refinement signs, 126 replays "
          "(108,864 trials) and 4,192 slope-corrected trials.")


if __name__ == "__main__":
    check_revision()
