"""Check the distributed data, study counts and file digests with the standard library."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from src import r5_checks, supplement_checks

root = Path(__file__).resolve().parent
data = root / "data"
archive = root / "archive"

def require(condition, why):
    if not condition:
        raise ValueError(why)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def rows(path):
    with (data / path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def compare_ce():
    green = rows("evidence/green-comparison.csv")
    changes = rows("evidence/mapdl-self-comparison.csv")
    cases = {"F1_D0","F1_D2","F1_D3","F2_D1","F4_D0","F4_D1","F4_D2","F4_D3","F4_D4"}
    levels = [(80,1),(129,1),(257,1),(129,2),(129,4),(257,4)]
    lookup = {(r["case"],int(r["nodes"]),int(r["substeps"])):r for r in green}
    require(len(green)==54 and set(lookup)=={(c,n,s) for c in cases for n,s in levels}, "CE grid")
    require(all(r["outputs"]=="145" for r in green), "CE output counts")
    pairs = {("mesh_s1",80,1,129,1),("mesh_s1",129,1,257,1),
             ("time_N129",129,1,129,2),("time_N129",129,2,129,4),
             ("mesh_s4",129,4,257,4),("time_N257",257,1,257,4)}
    seen=set()
    for r in changes:
        case=r["case"]
        a,b,c,d=(int(r[k]) for k in ("coarse_nodes","coarse_substeps","fine_nodes","fine_substeps"))
        seen.add((case,r["comparison"],a,b,c,d))
        delta=float(lookup[case,c,d]["final_MPa"])-float(lookup[case,a,b]["final_MPa"])
        require(abs(delta-float(r["final_pressure_change_MPa"]))<1e-9, "CE final pressure change")
    require(len(changes)==54 and seen=={(case,*pair) for case in cases for pair in pairs},"CE pairs")
    for key in ("green_pressure_max_diff_pct","green_stress_norm_diff_pct"):
        print(key, "(percent)   ", *[f"{n}/{s}" for n,s in levels])
        for case in sorted(cases):
            print(case, *[format(float(lookup[case,n,s][key]), ".3f") for n,s in levels])

def check_exports():
    index = rows("exports/pressure_history_index.csv")
    require(len(index)==42 and len({r["csv"] for r in index})==42, "history index")
    matrix = rows("exports/green-pressure-matrix.csv")
    require(len(matrix)==145, "Green matrix")
    supplement_checks.check_exports(matrix, rows("evidence/green-comparison.csv"))
    print("All 20 Table S1 rows and 54 pairs in Tables S2 and S3 match the printed precision.")
    counts = {"Green":0, "MAPDL":0}
    totals = dict(counts)
    for item in index:
        key, name = item["solver"], item["csv"]
        require(Path(name).name==name and key in counts, "invalid history name")
        series = rows("exports/"+name)
        tp = [(float(x["time_h"]), float(x["pressure_MPa"])) for x in series]
        require(len(tp)==int(item["samples"])==int(item["exact_pairs"]), name)
        require(tp[0][0]==0 and all(math.isfinite(t) and math.isfinite(p) and p>0 for t,p in tp), name)
        require(all(a[0]<b[0] for a,b in zip(tp,tp[1:])), name)
        counts[key]+=1
        totals[key]+=len(tp)
        if key=="Green":
            case = item["case_id"]
            expected=rows("histories/"+case+".csv")
            require(tp==[(float(x["time_h"]),float(x["pressure_MPa"])) for x in expected], case)
            require(tp==[(float(x["time_h"]),float(x[case+"_MPa"])) for x in matrix], case+" matrix")
    require(counts=={"Green":20,"MAPDL":22} and totals=={"Green":2900,"MAPDL":2326}, "run counts")
    for name in ("mapdl_green_comparison","mapdl_self_comparison"):
        require(len(rows("exports/"+name+".csv"))==54, name)
    grid=rows("section5/grid-effects.csv")
    require(len(grid)==204 and sum(x["method"]=="implicit-creep" for x in grid)==12, "Figure S3 grid")
    if (data / "ce-export/pressures.csv").is_file():
        require(len(rows("ce-export/pressures.csv")) == 54*145, "CE history length")
        print("Checked 7,830 optional CE pressure records.")
    ref=list((data/"references").glob("*.csv"))
    require(len(ref)==5, "reference count")
    total=0
    for f in ref:
        refrows=rows("references/"+f.name)
        require(len(refrows)==(2305 if f.stem=="F3_D4_Green_N513_L384" else 1153), f.name)
        total+=len(refrows)
    require(total==6917,"reference history length")
    print("42 histories and 5226 samples, 5 reference histories and 204 S3 points checked.")


def check_index(manifest):
    with (root / "manifests/FILES.tsv").open(encoding="utf-8-sig", newline="") as stream:
        index = list(csv.DictReader(stream, delimiter="\t"))
    expected = set(manifest) - {"manifests/FILES.tsv"}
    require(len(index) == len(expected) and {x["path"] for x in index} == expected,
            "manifests/FILES.tsv and SHA256.json list different files")
    for item in index:
        key = item["path"]
        require(int(item["bytes"]) == (root/key).stat().st_size, key + " size")
        require(item["sha256"] == manifest[key], key + " index checksum")
        require(item["description"].strip(), key + " description")


def check_literature():
    markers = rows("section5/esposito-markers.csv")
    require(markers == rows("exports/esposito-markers.csv"), "Esposito marker copies")
    for case, n in [("C",20), ("D",11)]:
        times = [float(v["time_h"]) for v in markers if v["case_id"] == case]
        require(len(times) == n and times == sorted(set(times)), "case " + case + " marker times")
    require(len(markers)==31 and round(float(markers[0]["time_h"]))==362, "Figure 4 early marker")
    table = rows("section5/table2-literature.csv")
    require(len(table)==22 and [sum(t["panel"]==p for t in table) for p in "abcd"]==[8,7,4,3],
            "Table 2 panel counts")
    require(len(rows("section5/table2-diagnostics.csv"))==14, "Table 2 diagnostics")
    stages = rows("section5/esposito-rk4.csv")
    require(len(stages)==5 and sum(int(v["trials"]) for v in stages)==82000, "Esposito stage count")
    low = min(stages,key=lambda x: float(x["minimum_MPa"]))
    require(low["case_id"]=="D" and low["model"]=="Plane stress" and
            round(float(low["minimum_MPa"]),5)==9.72027, "Esposito minimum")
    points = rows("section5/chen-markers.csv")
    all_points = rows("chen/markers.csv")
    require(len(points)==87 and len(all_points)==143, "Chen counts")
    profiles = sorted((p["component"],float(p["radius_mm"]),float(p["fe_stress_MPa"])) for p in points)
    require(profiles==sorted((p["component"],float(p["x"]),float(p["stress_MPa"]))
            for p in all_points if p["figure"] in ("2","3","4")), "Chen profile coordinates")
    detailed = [v for name in ("auxiliary-stage-results","control-stages","verification-grid-stages")
                for v in rows("supplement/"+name+".csv")]
    require(len(detailed)==757 and sum(int(v["trial_count"]) for v in detailed)==409424,
            "coupled-fit stage count")
    times = rows("supplement/Table-S4-original-timings.csv")
    require(len(times)==56 and sum(bool(v["selected_target_pct"]) for v in times)==8, "Table S4 grids")
    print("Figure 4 markers, Table 2 panels, Chen coordinates, timing grids and both RK4 summaries checked.")


def check_contact():
    pressure_files=list((data/"mapdl-ce").glob("*_pressure.csv"))
    require(len(pressure_files)==22 and sum(len(rows(p)) for p in pressure_files)==2326,
            "original CE pressure histories")
    ce_inputs = {p.stem for p in (archive / "mapdl-ce").glob("*.inp")}
    ce_cases = {p.stem.removeprefix("mapdl_").removesuffix("_pressure") for p in pressure_files}
    require(ce_inputs == ce_cases and "F4_D2_N80_M144" in ce_inputs, "original CE input decks")
    completed=rows("mapdl-129/completion.csv")
    selected = data / "mapdl-129/selected-node-histories.csv"
    histories = rows(selected) if selected.is_file() else None
    require(len(completed) == 20, "129-node completion count")
    if histories is not None:
        require(len(histories) == 2900, "129-node check")
        print("Checked 2,900 optional nodal states.")
    require({x["case"] for x in completed}=={f"F{f}_D{d}" for f in range(1,5) for d in range(5)},
            "129-node fit coverage")
    for item in completed:
        case=item["case"]
        require((archive/"mapdl-129"/(case+".inp")).is_file(), "129-node input "+case)
        require(int(item["saved_states"])==145, "129-node states "+case)
        require(item["logged_warnings"]==item["logged_errors"]=="0", "129-node completion "+case)
        if histories is None:
            continue
        saved = [v for v in histories if v["case"] == case]
        require(len(saved) == 145, "129-node history " + case)
        require(all(float(s["pressure_MPa"])==-float(s["shaft_outer_radial_MPa"]) for s in saved),
                "129-node traction "+case)
        require(saved[0]["pressure_MPa"]==item["initial_pressure_MPa"] and
                saved[-1]["pressure_MPa"]==item["final_pressure_MPa"], "129-node endpoints "+case)
    flags=rows("unilateral/log-flags.csv")
    require(len(flags)==22 and sum(int(x["possible_overconstraint"]) for x in flags)==22 and
            sum(int(x["matrix_ratio_warning"]) for x in flags)==18, "unilateral warning flags")
    require(sum(int(x["saved_states"]) for x in flags)==2326, "unilateral states")
    for item in flags:
        saved=rows("unilateral/"+item["configuration"]+"-contact.csv")
        require(len(saved)==int(item["saved_states"]) and
                all(float(s["status_i"])==float(s["status_j"])==2 for s in saved), "unilateral closure")
    print("22 CE pressure histories, 20 additional 129-node completion records and 22 unilateral runs checked.")


def check_timing():
    timing=data/"timing"
    for n in (1,2,3):
        metadata=json.loads((timing/f"session-{n}.json").read_text("utf-8"))
        require(metadata["solver_sha256"]==sha(root/"src/creep_solver.py"),"timing solver")
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)/"summary"
        result = subprocess.run([sys.executable, "-B", str(timing/"summarize.py"), str(out)],
                                stderr=subprocess.PIPE, text=True)
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            raise ValueError("data/timing/summarize.py failed" + (f": {detail[-1]}" if detail else ""))
        for name in ("blocks.csv","candidates.csv","selected.csv"):
            require(sha(out/name)==sha(timing/name),name)

def check_optional(full):
    with (root / "manifests/OPTIONAL.tsv").open(encoding="utf-8", newline="") as stream:
        items = list(csv.DictReader(stream, delimiter="\t"))
    entries = {item["path"]: item for item in items}
    ce = json.loads((data / "ce/SHA256.json").read_text(encoding="utf-8"))
    fields = {"data/ce/" + name: digest for name, digest in ce.items() if name.endswith(".npz")}
    expected = set(fields) | {"data/ce-export/pressures.csv", "data/timing/reference-49.csv",
                              "data/mapdl-129/selected-node-histories.csv"}
    require(len(items) == 57 and set(entries) == expected, "Optional data index coverage")
    missing = []
    for name, item in entries.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), name)
        if name in fields:
            require(fields[name] == item["sha256"], "CE field digest " + name)
        if not path.is_file():
            missing.append(name)
            continue
        require(path.stat().st_size == int(item["bytes"]) and sha(path) == item["sha256"],
                f"Size or checksum mismatch for {name}. Restore it from r5-numerical-data.zip.")
    print(f"Optional R5 records verified: {len(items)-len(missing)}/{len(items)}.")
    if missing:
        require(not full, f"Missing {len(missing)} optional files including {missing[0]}. "
                "See manifests/OPTIONAL.tsv and the data instructions in README.md.")
        print("Absent optional files skipped. Use --full to require all 57.")


def main(full=False):
    try:
        manifest = json.loads((root / "manifests/SHA256.json").read_text("utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid SHA256.json: {exc}") from exc
    require(isinstance(manifest, dict) and "manifests/FILES.tsv" in manifest,
            "SHA256.json must list manifests/FILES.tsv and the payload files")
    for name,digest in manifest.items():
        path=(root/name).resolve()
        require(path.is_relative_to(root), f"Path outside the repository in SHA256.json: {name}")
        require(path.is_file(), f"Missing file: {name}")
        require(sha(path) == digest, f"Checksum mismatch for {name}. Check SHA256.json.")
    print(len(manifest),"file checksums match.")
    check_index(manifest)
    check_optional(full)
    check_exports()
    check_literature()
    check_contact()
    compare_ce()
    r5_checks.check_revision()
    check_timing()
    print("All package checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="require all files in manifests/OPTIONAL.tsv")
    try:
        main(parser.parse_args().full)
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Verification failed: {exc}") from None
