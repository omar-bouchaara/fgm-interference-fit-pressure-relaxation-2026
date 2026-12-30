"""Recalculate constrained-interface metrics from the original nodal histories.

Run python -B replay.py NEW_RESULTS_DIRECTORY after extracting the archive.
Requires Python 3.11+, NumPy 2+, SciPy 1.13+. There is no licensed solver call.
"""
import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.integrate import simpson

ROOT = Path(__file__).resolve().parent
CASES = "F1_D0 F1_D2 F1_D3 F2_D1 F4_D0 F4_D1 F4_D2 F4_D3 F4_D4".split()
LEVELS = ((80, 1), (129, 1), (257, 1), (129, 2), (129, 4), (257, 4))
PAIRS = (("mesh_s1", 0, 1), ("mesh_s1", 1, 2), ("time_N129", 1, 3),
         ("time_N129", 3, 4), ("mesh_s4", 4, 5), ("time_N257", 2, 5))
TIMES = np.r_[0., 10.**(np.arange(1, 145)/24)]
SHAFT = (25.0, 50.02)
HUB = (50.0, 100.0)


def require(test, message):
    if not test:
        raise ValueError(message)


def verify():
    try:
        loaded = json.loads((ROOT / "SHA256.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid data/ce/SHA256.json: {exc}") from exc
    fields = {f"{case}-N{n}_s{sub}.npz" for case in CASES for n, sub in LEVELS}
    expected = fields | {f"{case}-provenance.json" for case in CASES}
    expected.update(["README.md", "replay.py", "creep_solver.py", "FE-versus-Green.csv", "successive-FE.csv"])
    require(isinstance(loaded, dict) and set(loaded) == expected,
            "data/ce/SHA256.json must list all field arrays, provenance and replay files")
    missing = sorted(n for n in fields if not (ROOT / n).is_file())
    if missing:
        raise ValueError(f"Missing {len(missing)} NPZ files including data/ce/{missing[0]}. "
                         "See README.md and manifests/OPTIONAL.tsv or use data/ce-export/metrics.csv.")
    for relative, digest in loaded.items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT), f"Path outside data/ce/ in data/ce/SHA256.json: {relative}")
        require(path.is_file(), f"Missing file: data/ce/{relative}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f"Checksum mismatch for data/ce/{relative}. Check data/ce/SHA256.json.")
    print(len(loaded), "payload hashes match")


def get_reference(name, keys):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["interface"] == "CE"]
    tab = {(r["case"], *(int(r[k]) for k in keys)): r for r in rows}
    require(len(rows) == len(tab) == 54, name)
    return tab


def save(folder, filename, rows):
    with (folder / filename).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def nodal(field):
    return -field[:, 0, 0, -1]


def pressure_error(p, reference):
    require(np.all(reference > 0), "reference must stay compressed")
    return 100*np.max(np.abs(p-reference)/reference)


def stress_error(test, reference):
    return 100*np.sqrt(np.sum((test-reference)**2)/np.sum(reference**2))


def estimate(field, integrate=np.trapezoid):
    """Both walls on the shaft-pressure scale, using zero free-surface tractions."""
    dx = (SHAFT[1] - SHAFT[0])/(field.shape[-1]-1)
    dy = (HUB[1] - HUB[0])/(field.shape[-1]-1)
    shaft = -integrate(field[:, 0, 1, :], dx=dx, axis=-1)/SHAFT[1]
    hub = integrate(field[:, 1, 1, :], dx=dy, axis=-1)/SHAFT[1]
    return shaft, hub


def local_rates(field, family):
    """Equivalent-stress sensitivity at nodes, evaluated with shared continuous laws."""
    dev = field - field.mean(axis=2, keepdims=True)
    vm = np.sqrt(1.5*np.sum(dev*dev, axis=2))
    r = np.stack([np.linspace(*wall, field.shape[-1]) for wall in (SHAFT, HUB)])
    x = np.log(r/r[:, :1])/np.log(r[:, -1:]/r[:, :1])
    power = np.full_like(r, 4.)
    if family == 4:
        power[1] *= 1.25**x[1]
    coeff = 1e-16 * np.array([[.1], [1e-5 if family == 2 else .1]])**x
    return vm, coeff*vm**power


def restrict(fine, n):
    # Both wall grids are uniform. Fractional index in each separate fine grid.
    pos = np.linspace(0, fine.shape[-1]-1, n)
    low = np.floor(pos).astype(int)
    high = np.ceil(pos).astype(int)
    return fine[..., low] + (fine[..., high]-fine[..., low])*(pos-low)


def summarize(label, field, reference):
    case, n, sub = label
    p, g = nodal(field), reference["p"]
    shaft, hub = estimate(field)
    ss, hh = estimate(field, simpson)
    family = int(case[1])
    vm, r = local_rates(field, family)
    vg, rg = local_rates(reference["stress"], family)
    pos = np.unravel_index(np.argmax(np.abs(r-rg)), r.shape)
    t, body, i = pos
    vm0 = (1, 0, 0)  # first positive time, shaft bore
    result = dict(
        case=case, nodes=n, substeps=sub, outputs=len(g),
        pressure_diff_pct=pressure_error(p, g),
        stress_diff_pct=stress_error(field, reference["stress"]),
        initial_node_MPa=p[0], final_node_MPa=p[-1], final_green_MPa=g[-1],
        final_shaft_MPa=shaft[-1], final_hub_on_shaft_MPa=hub[-1],
        final_hub_on_hub_MPa=hub[-1]*SHAFT[1]/HUB[0],
        final_node_minus_shaft_MPa=p[-1]-shaft[-1],
        final_node_vs_green_pct=100*(p[-1]/g[-1]-1),
        final_shaft_vs_green_pct=100*(shaft[-1]/g[-1]-1),
        final_hub_on_shaft_vs_green_pct=100*(hub[-1]/g[-1]-1),
        max_shaft_vs_green_pct=pressure_error(shaft, g),
        max_hub_on_shaft_vs_green_pct=pressure_error(hub, g),
        max_wall_mismatch_pct=pressure_error(shaft, hub),
        max_quadrature_shift_pct=max(pressure_error(shaft, ss), pressure_error(hub, hh)),
        bore_green_vm_MPa=vg[vm0], bore_FE_vm_MPa=vm[vm0],
        bore_green_per_h=rg[vm0], bore_FE_per_h=r[vm0],
        bore_rate_vs_green_pct=100*(r[vm0]/rg[vm0]-1),
        peak_rate_diff_per_h=abs(r[pos]-rg[pos]), peak_green_rate_per_h=rg.max(),
        peak_rate_diff_normalized_pct=100*abs(r[pos]-rg[pos])/rg.max(),
        peak_rate_diff_time_h=TIMES[t], peak_rate_diff_member=("shaft", "hub")[body],
        peak_rate_diff_r_mm=reference["r"][body, i],
        peak_abs_vm_diff_MPa=np.max(abs(vm-vg)),
        peak_abs_shaft_bore_radial_MPa=np.max(abs(field[:, 0, 0, 0])))
    return result, tuple(zip(TIMES, g, p, shaft, hub, hub*SHAFT[1]/HUB[0]))


def bracket(rows, settings, method):
    a, b = rows["F4_D4", *settings], rows["F4_D2", *settings]
    gap = np.array(a)[:, method] - np.array(b)[:, method]
    crossing, = np.flatnonzero(gap[1:]*gap[:-1] < 0)
    return dict(nodes=settings[0], substeps=settings[1],
                pressure_method=("green", "node", "shaft", "hub_on_shaft")[method-1],
                lower_h=TIMES[crossing], upper_h=TIMES[crossing+1],
                lower_gap_MPa=gap[crossing], upper_gap_MPa=gap[crossing+1],
                final_gap_MPa=gap[-1])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for generated CSV files")
    folder = parser.parse_args().output
    require(not folder.exists(), "Use an unused output directory")
    verify()
    import creep_solver as cs
    ref = get_reference("FE-versus-Green.csv", ["nodes", "substeps"])
    pairs = get_reference("successive-FE.csv",
                          ["coarse_nodes", "coarse_substeps", "fine_nodes", "fine_substeps"])
    discrepancies = []
    modes, all_rows, changes, histories = Counter(), [], [], {}
    for case in CASES:
        family, design = int(case[1]), int(case[4])
        source = ROOT
        doc = json.loads((source / f"{case}-provenance.json").read_text(encoding="utf-8-sig"))
        require(doc["case"] == case and doc["batch_warnings"] == [] and doc["batch_errors"] == 0, case)
        origins = {(v["nodes"], v["substeps"]): v["mode"] for v in doc["levels"]}
        require(len(doc["levels"]) == 6 and set(origins) == set(LEVELS), case)
        modes.update(origins.values())
        green, saved = {}, {}
        for n, sub in LEVELS:
            label = case, n, sub
            with np.load(source / f"{case}-N{n}_s{sub}.npz", allow_pickle=False) as data:
                np.testing.assert_allclose(data["time_h"], TIMES, rtol=2e-14, atol=0)
                fe = data["stress_MPa"].astype(float)
                require(fe.shape == (145, 2, 3, n) and np.isfinite(fe).all(), label)
                saved[n, sub] = fe
            if n not in green:
                green[n] = cs.run(family, cs.DESIGNS[design], N=n, steps=144, method="green")
                np.testing.assert_allclose(green[n]["t"], TIMES, rtol=2e-14, atol=0)
                np.testing.assert_allclose(nodal(green[n]["stress"]), green[n]["p"],
                                           rtol=1e-12, atol=2e-10)
            row, histories[label] = summarize(label, fe, green[n])
            row["historical_source"] = origins[n, sub]
            all_rows.append(row)
            require(int(ref[label]["outputs"]) == 145, label)
            for field, key in (("pressure_diff_pct", "pressure_diff_pct"),
                               ("stress_diff_pct", "stress_diff_pct"),
                               ("final_node_MPa", "final_MPa")):
                discrepancies.append(abs(float(ref[label][key])-row[field]))
        for series, j, k in PAIRS:
            coarse, fine = LEVELS[j], LEVELS[k]
            key = case, *coarse, *fine
            a, b = saved[coarse], saved[fine]
            delta = dict(max_pressure_change_pct=pressure_error(nodal(a), nodal(b)),
                         stress_norm_change_pct=stress_error(a, restrict(b, coarse[0])),
                         final_pressure_change_MPa=nodal(b)[-1]-nodal(a)[-1])
            require(pairs[key]["series"] == series, key)
            for name, value in delta.items():
                discrepancies.append(abs(float(pairs[key][name])-value))
            changes.append(dict(case=case, series=series, coarse_nodes=coarse[0],
                                coarse_substeps=coarse[1], fine_nodes=fine[0],
                                fine_substeps=fine[1], **delta))
        for i in (-6, -4):
            for name in ("max_pressure_change_pct", "stress_norm_change_pct"):
                require(changes[i][name] > changes[i+1][name], (case, name))
    require(max(discrepancies) < 1e-8, max(discrepancies))
    require(modes == {"archived nodal fields": 9, "archived binary result": 28,
                      "new solution": 17}, modes)
    brackets = [bracket(histories, setting, j) for setting in LEVELS for j in (1, 2, 3, 4)]
    folder.mkdir(parents=True)
    save(folder, "metrics.csv", all_rows)
    save(folder, "successive.csv", changes)
    save(folder, "F4_D4_minus_D2.csv", brackets)
    with (folder / "pressures.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "nodes", "substeps", "time_h", "Green_MPa", "node_MPa",
                         "shaft_MPa", "hub_on_shaft_MPa", "hub_on_hub_MPa"])
        for setting, series in histories.items():
            writer.writerows((*setting, *line) for line in series)
    print("54 CE/Green and 54 CE/CE rows match. All 36 paired decreases verified.")
    print("Largest discrepancy in archived numeric columns (MPa or percentage points)",
          max(discrepancies))
    print(dict(modes))
    print("Finest settings, case, nodal, shaft integral, hub integral on shaft scale, Green (MPa)")
    for row in all_rows:
        if row["nodes"] == 257 and row["substeps"] == 4:
            print(row["case"], *(f"{row[k]:.8f}" for k in
                  ["final_node_MPa", "final_shaft_MPa", "final_hub_on_shaft_MPa", "final_green_MPa"]))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"CE replay failed: {exc}") from None
