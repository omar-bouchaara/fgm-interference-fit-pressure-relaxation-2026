"""Check the R5 files with 'check'. Database commands support separate research workflows."""
import argparse
import csv
import os
import re
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import numpy as np
import creep_solver as solver
from mapdl_refinement import CASES, LEVELS, SELECTED_CASES, SELECTED_GRIDS, check_reference_contact, compare, reference_name, summarize_case
from results_db import (MAPDL_CONTACT_METHOD, PENALTY_METHOD, _reference_arrays, _run_arrays,
                        _snapshot, export_csv, export_npz, export_sweep)
from mapdl_solver import CONFIGURATIONS
import section5_studies
from supplement_checks import check_supplement

BASE_REFERENCES = {"reference.npz", "reference_N1025_M192.npz", "F3_D4_Green_N513_L384.npz",
                   "F3_D4_FD_201_401_on_Green513.npz", "F3_D4_FD_401_801_on_Green513.npz"}
GREEN_CASES = {f"F{family}_D{design}" for family in range(1, 5) for design in range(5)}
CONTACT_VERSION = 6
MAPDL_METHOD = {4: "implicit-creep", 5: PENALTY_METHOD, CONTACT_VERSION: MAPDL_CONTACT_METHOD}

# Four baseline and four refinement percentages per case, retained as regression checks.
PAPER_PERCENTAGES = {
    "F1_D0": (1.419, 0.255, 0.459, 0.181, 0.074, 0.121, 0.078, 0.042),
    "F1_D2": (1.544, 0.360, 0.608, 0.278, 0.032, 0.104, 0.051, 0.055),
    "F1_D3": (1.246, 0.392, 0.518, 0.247, 0.126, 0.128, 0.143, 0.052),
    "F2_D1": (0.721, 0.149, 0.498, 0.327, 0.022, 0.053, 0.038, 0.062),
    "F4_D0": (2.658, 0.619, 0.603, 0.208, 0.072, 0.200, 0.092, 0.047),
    "F4_D1": (1.402, 0.354, 0.527, 0.313, 0.022, 0.103, 0.051, 0.061),
    "F4_D2": (3.365, 0.851, 0.744, 0.305, 0.031, 0.200, 0.130, 0.061),
    "F4_D3": (1.845, 0.392, 0.606, 0.261, 0.124, 0.175, 0.143, 0.055),
    "F4_D4": (5.166, 1.212, 1.101, 0.327, 0.144, 0.396, 0.204, 0.069),
}


def write_table(path, headers, rows):
    """Write a small mixed-type table and verify every serialized cell and its order."""
    original = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(original)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(headers):
            raise ValueError(f"CSV header differs: {path}")
        for row, expected in zip(reader, original, strict=True):
            if row != ["" if v is None else str(v) for v in expected]:
                raise ValueError(f"CSV data differs: {path}")


def validate_rows(db, version):
    keys = set()
    total = 0
    for run, engine, method, case, config, nodes, steps, sub, states in db.execute(
        "SELECT run_id,solver,method,case_id,configuration,nodes_per_body,steps,substeps,saved_times "
        "FROM solver_runs JOIN publication_runs USING(run_id)"):
        key = config or case
        if engine == "Green" and method == "green" and key in GREEN_CASES:
            expected = (80, 144, 1)
        elif engine == "MAPDL" and method == MAPDL_METHOD[version] and key in CONFIGURATIONS:
            expected = CONFIGURATIONS[key][2:]
        else:
            raise ValueError(f"Unexpected {engine} method or configuration for v{version}: {key}, {method}.")
        if key in keys or (nodes, steps, sub) != expected or states != steps + 1:
            raise ValueError(f"Unexpected run settings for {key}")
        lengths = db.execute("""SELECT count(*),min(time_h),max(time_h),
              (SELECT count(*) FROM solver_radial_fields WHERE run_id=?)
              FROM solver_pressure_history WHERE run_id=?""", (run,run)).fetchone()
        count, first, last, radial = lengths
        if count != states or first != 0 or abs(last-1e6) > 2e-8 or radial != states*nodes*2:
            raise ValueError(f"Unexpected time range or field dimensions for {key}: {lengths}")
        keys.add(key)
        total += states
    if keys != GREEN_CASES | set(CONFIGURATIONS):
        raise ValueError("The published run catalog must contain all 20 Green and 22 MAPDL runs.")
    names = {n for n, in db.execute("SELECT DISTINCT name FROM reference_arrays")}
    expected = BASE_REFERENCES | {reference_name(c,n,s) for c in CASES for n,s in LEVELS}
    expected.update(f"selected/{case}/N{n}_L{div}.npz" for case in SELECTED_CASES for n, div in SELECTED_GRIDS)
    expected.update(f"evidence/{name}.npz" for name in ("timing", "selected-grid-errors", "radial-comparison",
        "modulus-anchors", "first-interval/sweep", "first-interval/interior", "design-map",
        "literature/you", "literature/nejad", "literature/chen", "literature/esposito",
        "spatial-residuals", "material-rates", "baseline-comparison", "radial-components", "radial-final-profiles"))
    for case in GREEN_CASES:
        expected.add(f"evidence/contact/{case}.npz")
        for n in (80, 120):
            expected.add(f"evidence/axial-restraint/{case}_N{n}.npz")
            expected.update(f"evidence/matched-rate/target{target}_{case}_N{n}.npz" for target in (1,2))
    expected.update(f"evidence/graded-hub/{name}.npz" for name in ("fd","graded","refined","uniform"))
    expected.update(f"evidence/grid/{case}_N120_L96.npz" for case in SELECTED_CASES)
    expected.update(f"evidence/adaptive/{case}_DOP853_N80.npz" for case in ("F1_D0","F4_D4"))
    for case in ("F1_D0","F1_D3"):
        expected.update((f"evidence/grid/{case}_N40.npz", f"evidence/literature/{case}_adapted.npz"))
    if expected - names:
        raise ValueError(f"Missing reference calculations: {sorted(expected-names)}")
    return total


def refinement_tables(db, method):
    def fields(case, nodes, substeps):
        result = _reference_arrays(db, reference_name(case, nodes, substeps))
        check_reference_contact(result, method, reference_name(case, nodes, substeps))
        return result

    for case in CASES:
        levels, pairs = summarize_case(case, solver.run, fields)
        yield "mapdl_green_comparison", levels, ("case", "nodes", "substeps")
        yield "mapdl_self_comparison", pairs, ("case", "comparison", "coarse_nodes", "coarse_substeps",
                                               "fine_nodes", "fine_substeps")


def finalize(database):
    with closing(sqlite3.connect(database.resolve(strict=True), timeout=60)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='solver_native_files'").fetchone():
            if db.execute("SELECT 1 FROM solver_native_files LIMIT 1").fetchone():
                raise ValueError("A fresh build may contain only calculated results.")
            db.execute("DROP TABLE solver_native_files")
        db.execute("CREATE TABLE publication_runs(run_id INTEGER PRIMARY KEY REFERENCES solver_runs)")
        db.execute("INSERT INTO publication_runs SELECT run_id FROM solver_runs")
        validate_rows(db, CONTACT_VERSION)
        for view, source, method, key in (
                ("pressure_history", "solver_pressure_history", "Green", "case_id"),
                ("radial_fields", "solver_radial_fields", "Green", "case_id"),
                ("mapdl_pressure_history", "solver_pressure_history", "MAPDL", "configuration"),
                ("mapdl_radial_fields", "solver_radial_fields", "MAPDL", "configuration")):
            db.execute(f"""CREATE VIEW {view} AS SELECT r.{key},s.* FROM {source} s
                JOIN publication_runs USING(run_id) JOIN solver_runs r USING(run_id) WHERE r.solver='{method}'""")
        for name, method in (("cases", "Green"), ("mapdl_configurations", "MAPDL")):
            db.execute(f"""CREATE VIEW {name} AS SELECT r.* FROM solver_runs r
                JOIN publication_runs USING(run_id) WHERE solver='{method}'""")

        for name, spec in (
                ("mapdl_green_comparison", "case_id TEXT,nodes INTEGER,substeps INTEGER,outputs INTEGER,"
                 "green_pressure_max_diff_pct REAL,green_stress_norm_diff_pct REAL,assembly_MPa REAL,final_MPa REAL,"
                 "PRIMARY KEY(case_id,nodes,substeps)"),
                ("mapdl_self_comparison", "case_id TEXT,comparison TEXT,coarse_nodes INTEGER,coarse_substeps INTEGER,"
                 "fine_nodes INTEGER,fine_substeps INTEGER,max_pressure_change_pct REAL,stress_norm_change_pct REAL,"
                 "final_pressure_change_MPa REAL,PRIMARY KEY(case_id,coarse_nodes,coarse_substeps,fine_nodes,fine_substeps)")):
            db.execute(f"CREATE TABLE {name}({spec}) WITHOUT ROWID")
        for table, rows, _ in refinement_tables(db, MAPDL_CONTACT_METHOD):
            columns = [c if c != "case" else "case_id" for c in rows[0]]
            db.executemany(f"INSERT INTO {table}({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                           (tuple(row.values()) for row in rows))
        db.execute(f"PRAGMA user_version={CONTACT_VERSION}")


def validate(database, reference=None):
    with _snapshot(database) as db:
        version, = db.execute("PRAGMA user_version").fetchone()
        if version not in MAPDL_METHOD:
            raise ValueError(f"Unsupported paper database version: {version}.")
        total = validate_rows(db, version)
        expected_tables = {"solver_runs", "publication_runs", "solver_pressure_history", "solver_radial_fields",
                           "reference_arrays", "mapdl_axial_arrays", "mapdl_green_comparison", "mapdl_self_comparison", "sqlite_sequence"}
        tables = {n for n, in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if any(t.startswith("section5_") for t in tables):
            expected_tables.update("section5_"+name for name in section5_studies.TABLES)
            section5_studies.verify(db)
        if tables - {"solver_initial_thermal_strain", "solver_creep_law"} != expected_tables:
            raise ValueError(f"Unexpected results schema: {sorted(tables)}")
        if "solver_initial_thermal_strain" in tables and db.execute("""
                SELECT 1 FROM solver_initial_thermal_strain JOIN publication_runs USING(run_id)
                WHERE strain != 0 LIMIT 1""").fetchone():
            raise ValueError("The principal paper runs require zero initial thermal strain.")
        if "solver_creep_law" in tables and db.execute("""
                SELECT 1 FROM solver_creep_law JOIN publication_runs USING(run_id)
                WHERE creep_option != 10 LIMIT 1""").fetchone():
            raise ValueError("The principal paper runs require secondary Norton creep (option 10).")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Database integrity or foreign-key check failed.")
        for name in ("mapdl_green_comparison", "mapdl_self_comparison"):
            if db.execute(f"SELECT count(*) FROM {name}").fetchone() != (54,):
                raise ValueError(f"Incomplete table {name}")
        expected_fields = {"native_time_h", "stress_axial_row_1_MPa", "u_axial_row_1_mm", "equivalent_stress_MPa"}
        if version >= 5:
            expected_fields.update(("contact_status", "contact_penetration_mm"))
        for (run,) in db.execute("SELECT run_id FROM mapdl_configurations"):
            fields = {k for k, in db.execute("SELECT field FROM mapdl_axial_arrays WHERE run_id=?", (run,))}
            if fields != expected_fields:
                raise ValueError(f"Unexpected native fields for MAPDL run {run}: {sorted(fields)}")
        if version == 4:
            check_paper_tables(db)
            check_supplement(db)
            report = "72 regression values and 148 values from Tables S1-S3"
        else:
            check_contact_tables(db, MAPDL_METHOD[version])
            report = "22 baseline comparisons, 54 refinement pairs and 12 selected contact grids"
        if reference is not None:
            if database.resolve().samefile(reference):
                raise ValueError("Choose a separate reference database for the numerical comparison.")
            with _snapshot(reference) as published:
                compare_results(db, published)
    print(f"Verified 42 histories, {total} time/pressure pairs, 54 refinement levels and {report}.", flush=True)


def compare_results(db, published):
    """Compare numerical values from independent executions. Wall times vary by machine."""
    method_query = "SELECT DISTINCT method FROM mapdl_configurations"
    methods = {m for m, in db.execute(method_query)}
    reference_methods = {m for m, in published.execute(method_query)}
    if len(methods) != 1 or methods != reference_methods:
        raise ValueError(f"Independent MAPDL comparisons require the same contact formulation: "
                         f"{sorted(methods)} versus {sorted(reference_methods)}.")
    for table, key in (("pressure_history", "case_id"), ("mapdl_pressure_history", "configuration")):
        query = f"SELECT {key},time_h,pressure_MPa FROM {table} ORDER BY {key},time_h"
        for actual, expected in zip(db.execute(query), published.execute(query), strict=True):
            if actual != expected:
                raise ValueError(f"Pressure history differs: {actual} versus {expected}")
    for name in sorted(BASE_REFERENCES):
        actual = _reference_arrays(db, name)
        expected = _reference_arrays(published, name)
        if actual.keys() != expected.keys():
            raise ValueError(f"Reference field names differ for {name}")
        for field in actual.keys() - {"seconds"}:
            np.testing.assert_array_equal(actual[field], expected[field], strict=True, err_msg=f"{name}: {field}")
    print("All 42 pressure histories and five reference solutions match the reference database.")


def check_paper_tables(db):
    base = _reference_arrays(db, "evidence/baseline-comparison.npz")
    for case in CASES:
        indices = []
        for steps in (48, 144):
            suffix = f"M{steps}" if case.startswith("F4") else f"L{steps//6}"
            mask = (base["configuration"] == f"{case}_N80_{suffix}") & (base["solver"]=="MAPDL")
            index, = np.flatnonzero(mask)
            indices.append(index)
        values = [base[k][i] for k in ("pressure_max_pct","stress_sample_norm_pct") for i in indices]
        if tuple(round(float(v), 3) for v in values) != PAPER_PERCENTAGES[case][:4]:
            raise ValueError(f"Baseline comparison differs for {case}")
        values = []
        for n1,s1,n2,s2 in ((129,4,257,4),(129,2,129,4)):
            row = db.execute("""SELECT max_pressure_change_pct FROM mapdl_self_comparison WHERE case_id=?
                            AND coarse_nodes=? AND coarse_substeps=? AND fine_nodes=? AND fine_substeps=?""",
                             (case,n1,s1,n2,s2)).fetchone()
            values.append(row[0])
        values.extend(db.execute("""SELECT green_pressure_max_diff_pct,green_stress_norm_diff_pct
                                   FROM mapdl_green_comparison WHERE case_id=? AND nodes=257 AND substeps=4""",
                                 (case,)).fetchone())
        if tuple(round(float(v), 3) for v in values) != PAPER_PERCENTAGES[case][4:]:
            raise ValueError(f"Refinement comparison differs for {case}")


def check_contact_tables(db, method):
    """Recalculate MAPDL table metrics from contact-element pressures and solid stresses."""
    base = _reference_arrays(db, "evidence/baseline-comparison.npz")
    rows = np.flatnonzero(base["solver"] == "MAPDL")
    index = {base["configuration"][i]: i for i in rows}
    if len(rows) != len(CONFIGURATIONS) or set(index) != set(CONFIGURATIONS):
        raise ValueError("Incomplete baseline surface-contact configuration catalog.")
    for run, name in db.execute("SELECT run_id,configuration FROM mapdl_configurations"):
        c = CONFIGURATIONS[name]
        source = _run_arrays(db, run)
        green = solver.run(c.family, solver.DESIGNS[c.design], N=c.nodes, steps=c.steps)
        np.testing.assert_allclose(source["t"], green["t"], rtol=1e-12, atol=1e-13)
        ep, es = compare(source["p"], green["p"], source["stress"], green["stress"])
        expected = [source["p"][-1], ep, es]
        reported = [base[key][index[name]] for key in ("final_pressure_MPa", "pressure_max_pct", "stress_sample_norm_pct")]
        np.testing.assert_allclose(reported, expected, rtol=1e-10, atol=1e-12, err_msg=name)
    for case in SELECTED_CASES:
        for nodes, div in SELECTED_GRIDS:
            fields = _reference_arrays(db, f"selected/{case}/N{nodes}_L{div}.npz")
            np.testing.assert_array_equal(fields["time_h"], solver.time_grid(6*div))
            if "contact_pressure_MPa" not in fields:
                raise ValueError(f"Missing selected contact pressure for {case}, N{nodes}, L{div}.")
            p = fields["contact_pressure_MPa"]
            if p.shape != fields["time_h"].shape:
                raise ValueError(f"Incomplete selected contact history for {case}, N{nodes}, L{div}.")
            check_reference_contact(fields, method, f"{case}, N{nodes}, L{div}")
    for table, rows, keys in refinement_tables(db, method):
        metrics = [k for k in rows[0] if k not in keys]
        condition = " AND ".join(f"{'case_id' if k == 'case' else k}=?" for k in keys)
        query = f"SELECT {','.join(metrics)} FROM {table} WHERE {condition}"
        for row in rows:
            key = tuple(row[k] for k in keys)
            saved = db.execute(query, key).fetchone()
            if saved is None:
                raise ValueError(f"Missing {table} row for {key}.")
            expected = [row[k] for k in metrics]
            np.testing.assert_allclose(np.asarray(saved, dtype=float), np.asarray(expected, dtype=float),
                                       rtol=1e-10, atol=1e-12, err_msg=f"{table} {key}")


def export_all(database, output):
    database = database.resolve(strict=True)
    output = output.absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "exports"
        export_sweep(database, database, stage)
        export_csv("green-matrix", database, stage / "green-pressure-matrix.csv")
        for name, selection in (("green", {"case":"F4_D2"}), ("mapdl", {"configuration":"F4_D2_N80_M144"})):
            export_csv("profile", database, stage / f"F4_D2-{name}-final-hub.csv", **selection)
        with _snapshot(database) as db:
            for run, method, name in db.execute("""SELECT run_id,solver,coalesce(configuration,case_id)
                    FROM solver_runs JOIN publication_runs USING(run_id) ORDER BY run_id"""):
                export_npz(database, stage / f"{method.lower()}_{name}_fields.npz", run_id=run)
            for (name,) in db.execute("SELECT DISTINCT name FROM reference_arrays ORDER BY name"):
                if not re.fullmatch(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.npz", name):
                    raise ValueError(f"Invalid reference name: {name}")
                export_npz(database, stage / name.replace("/", "__"), name=name)
            for name, order in (("cases","family,design"),("mapdl_configurations","configuration"),
                                ("mapdl_green_comparison","case_id,nodes,substeps"),
                                ("mapdl_self_comparison","case_id,comparison,coarse_nodes,coarse_substeps,fine_nodes,fine_substeps")):
                rows = db.execute(f"SELECT * FROM {name} ORDER BY {order}")
                write_table(stage / (name+".csv"), [c[0] for c in rows.description], rows)
            for name in ("modulus-anchors","selected-grid-errors","radial-comparison","first-interval/sweep",
                         "first-interval/interior","design-map","literature/esposito","timing","spatial-residuals",
                         "material-rates","baseline-comparison","radial-components","radial-final-profiles"):
                data = _reference_arrays(db,"evidence/"+name+".npz")
                series = {k:v for k,v in data.items() if v.ndim == 1}
                if name == "timing":
                    series.update({f"warm_{i+1}_seconds":v for i,v in enumerate(data["samples_seconds"].T)})
                write_table(stage / (name.replace("/", "__") + ".csv"), series.keys(), zip(*series.values(), strict=True))
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='section5_opening'").fetchone():
                from section5_export import export_study_tables
                export_study_tables(db, stage, write_table)
        stage.rename(output)
    print(f"Exported {sum(p.is_file() for p in output.rglob('*'))} files to {output}", flush=True)


def build(database, args):
    from results_db import check_working_database
    check_working_database(database)
    database = database.absolute()
    if database.exists() or database.is_symlink():
        raise FileExistsError(f"Choose an absent database path: {database}")
    database.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=database.parent) as directory:
        stage = Path(directory)
        working = stage / "calculations.sqlite"
        def run(script, *options, mapdl=False):
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            if mapdl and args.mapdl_pythonpath:
                env["PYTHONPATH"] = args.mapdl_pythonpath
            if mapdl:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    env["PYMAPDL_PORT"] = str(sock.getsockname()[1])
            exe = ["--exec-file", str(args.exec_file)] if mapdl and args.exec_file else []
            subprocess.run([args.mapdl_python if mapdl else sys.executable, "-B", SRC / script,
                            "--database", working, *options, *exe], env=env, check=True)
        run("creep_solver.py", "--all-cases")
        run("reference_solutions.py")
        for name in CONFIGURATIONS:
            with tempfile.TemporaryDirectory(dir=stage) as scratch:
                run("mapdl_solver.py", "--config", name, "--output-dir", scratch, mapdl=True)
        run("mapdl_refinement.py", mapdl=True)
        run("mapdl_refinement.py", "--selected-grids", mapdl=True)
        run("creep_studies.py")
        run("paper_tables.py")
        run("solver_timing.py")
        section5_studies.calculate(working)
        finalize(working)
        validate(working)
        if os.name == "nt":
            working.rename(database)
        else:
            os.link(working, database)
    print(database)


def build_section5(database):
    from results_db import check_working_database
    database = check_working_database(database)
    if database.exists() or database.is_symlink():
        raise FileExistsError(f"Choose a new database filename: {database}")
    database.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=database.parent) as directory:
        working = Path(directory) / "studies.sqlite"
        section5_studies.calculate(working)
        if os.name == "nt":
            working.rename(database)
        else:
            os.link(working, database)
    print(f"Verified the Section 5 calculations in {database}", flush=True)


def check_section5_contact(database):
    """Read the unilateral sweep independently of the constraint-equation figures."""
    with _snapshot(database) as db:
        catalog = ("mapdl_configurations" if db.execute("SELECT 1 FROM sqlite_schema WHERE "
                   "name='mapdl_configurations'").fetchone() else "solver_runs")
        rows = db.execute(f"SELECT configuration,run_id,family,design,nodes_per_body,steps,substeps "
                          f"FROM {catalog} WHERE method=? ORDER BY configuration", (MAPDL_CONTACT_METHOD,)).fetchall()
        if len(rows) != len(CONFIGURATIONS) or {r[0] for r in rows} != set(CONFIGURATIONS):
            raise ValueError("The Section 5 contact check requires the 22 normal-Lagrange configurations.")
        states, overlap = 0, 0.
        for name, run, family, design, nodes, steps, substeps in rows:
            if (family, design, nodes, steps, substeps) != tuple(CONFIGURATIONS[name]):
                raise ValueError(f"Unexpected mesh or time settings for {name}.")
            fe = _run_arrays(db, run)
            if len(fe["t"]) != steps+1 or not np.all(fe["contact_status"] >= 2):
                raise ValueError(f"Incomplete history or open endpoint in {name}.")
            states += len(fe["t"])
            for displacement in (fe["u"], fe["u_axial_row_1_mm"]):
                initial_overlap = fe["r"][0,-1] - fe["r"][1,0]
                closure = initial_overlap + displacement[:,0,-1] - displacement[:,1,0]
                overlap = max(overlap, float(np.max(np.abs(closure))))
            if name == "F4_D2_N80_M144":
                green = solver.run(family, solver.DESIGNS[design], N=nodes, steps=steps)
                np.testing.assert_allclose(fe["t"], green["t"], rtol=1e-12, atol=2e-8)
                difference = 100 * np.max(np.abs(fe["p"] - green["p"]) / green["p"])
    if states != 2326:
        raise ValueError(f"Expected 2326 unilateral contact states, found {states}.")
    np.testing.assert_allclose(difference, .742, rtol=0, atol=.0005)
    if overlap > 1e-8:
        raise ValueError(f"Reconstructed overlap exceeds the contact check tolerance: {overlap} mm.")
    print(f"Both endpoints closed at {states} states in {len(rows)} runs; maximum absolute overlap "
          f"{overlap:.3g} mm; F4/D2 maximum pressure difference from Green {difference:.4f}%.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("build", help="run a new unilateral-contact study with licensed MAPDL")
    create.add_argument("--mapdl-python", default=sys.executable)
    create.add_argument("--mapdl-pythonpath", help="package search path for a separate MAPDL Python installation")
    create.add_argument("--exec-file", type=Path, help="local licensed MAPDL executable")
    export = sub.add_parser("export", help="export histories, fields and reference arrays")
    export.add_argument("--output-dir", type=Path, required=True)
    check = sub.add_parser("check", help="check the distributed files or an explicitly supplied study database")
    check.add_argument("--reference", type=Path, help="independent SQLite database for exact comparison of numerical results")
    studies = sub.add_parser("build-section5", help="run the additional Section 5 studies without MAPDL")
    prepare_ce = sub.add_parser("prepare-s3-ce", help="legacy database workflow for Figure S3 (requires a separate CE database)")
    prepare_ce.add_argument("--ce-reference", type=Path, required=True, help="external CE database, not distributed with R5")
    figures = sub.add_parser("export-section5", help="legacy figure export (requires a separate CE database)")
    figures.add_argument("--ce-reference", type=Path, required=True,
                         help="external CE database or a compact database with the Figure 2 run and Figure S3 markers")
    figures.add_argument("--output-dir", type=Path, required=True)
    contact = sub.add_parser("check-section5-contact", help="check the independent normal-Lagrange sweep")
    for command in (create, export, check, studies, figures, contact, prepare_ce):
        command.add_argument("--database", type=Path, required=command is not check)
    args = parser.parse_args()
    if args.action == "build":
        build(args.database, args)
    elif args.action == "export":
        export_all(args.database, args.output_dir)
    elif args.action == "build-section5":
        build_section5(args.database)
    elif args.action == "check-section5-contact":
        check_section5_contact(args.database)
    elif args.action == "export-section5":
        from section5_export import export as export_section5
        export_section5(args.database, args.ce_reference, args.output_dir, write_table)
    elif args.action == "prepare-s3-ce":
        from section5_export import prepare_s3_ce
        prepare_s3_ce(args.database, args.ce_reference)
    elif args.database is None:
        if args.reference:
            parser.error("--reference requires --database")
        import verify_data
        verify_data.main()
    else:
        validate(args.database, args.reference)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"Reproduction failed: {exc}") from None
