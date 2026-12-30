"""Store Green, FD and MAPDL runs in SQLite and export verified CSV and NumPy data."""
import argparse
import csv
import json
import math
import os
import re
import sqlite3
import sys
import tempfile
import zlib
from contextlib import closing, contextmanager
from pathlib import Path


PENALTY_METHOD = "implicit-creep-frictionless-pure-penalty"
MAPDL_CONTACT_METHOD = "implicit-creep-frictionless-normal-lagrange"
CONTACT_METHODS = {PENALTY_METHOD, MAPDL_CONTACT_METHOD}
CLOSURE_CHECK_MM = 1e-8  # Independent postprocessing tolerance on the paper geometry


def check_working_database(database):
    """Return an independent working path, protecting the published reference."""
    if database == ":memory:":
        return database
    supplied = Path(database)
    path = supplied.resolve()
    for candidate in (supplied, path):
        if candidate.name.casefold() in {"paper-data.sqlite", "section5.sqlite"}:
            raise ValueError(f"Use a new working filename to protect {candidate.name}.")
    if path.exists() and path.stat().st_nlink > 1:
        raise ValueError("The database has hard links. Make an independent working copy before writing.")
    return path


_RUN_COLUMNS = (
    "case_id", "family", "design", "shaft_beta", "hub_beta", "method", "nodes_per_body",
    "steps", "time_grid", "modulus_anchor", "requested_samples", "saved_times",
    "initial_pressure_MPa", "final_pressure_MPa", "retention_pct", "min_pressure_MPa",
    "max_trace", "max_compat_mm", "max_traction_MPa", "elapsed_seconds",
)
_NEW_RUN_COLUMNS = ("solver", "configuration", "substeps")
_RADIAL_COLUMNS = (
    "run_id", "time_h", "body", "node", "radius_mm", "displacement_mm", "radial_stress_MPa",
    "hoop_stress_MPa", "axial_stress_MPa", "radial_creep_strain", "hoop_creep_strain",
    "axial_creep_strain",
)


def _create_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS solver_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, family INTEGER NOT NULL, design INTEGER,
        shaft_beta REAL NOT NULL, hub_beta REAL NOT NULL, method TEXT NOT NULL,
        nodes_per_body INTEGER NOT NULL, steps INTEGER NOT NULL, time_grid TEXT NOT NULL,
        modulus_anchor TEXT NOT NULL, requested_samples INTEGER, saved_times INTEGER NOT NULL,
        initial_pressure_MPa REAL NOT NULL, final_pressure_MPa REAL NOT NULL, retention_pct REAL,
        min_pressure_MPa REAL NOT NULL, max_trace REAL, max_compat_mm REAL,
        max_traction_MPa REAL, elapsed_seconds REAL,
        solver TEXT NOT NULL CHECK (solver IN ('Green','FD','MAPDL')), configuration TEXT,
        substeps INTEGER NOT NULL CHECK (substeps > 0),
        created_utc TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS solver_pressure_history (
        run_id INTEGER NOT NULL REFERENCES solver_runs, time_h REAL NOT NULL, pressure_MPa REAL NOT NULL,
        PRIMARY KEY (run_id, time_h)
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS solver_radial_fields (
        run_id INTEGER NOT NULL, time_h REAL NOT NULL, body TEXT NOT NULL, node INTEGER NOT NULL,
        radius_mm REAL NOT NULL, displacement_mm REAL, radial_stress_MPa REAL NOT NULL,
        hoop_stress_MPa REAL NOT NULL, axial_stress_MPa REAL NOT NULL,
        radial_creep_strain REAL, hoop_creep_strain REAL, axial_creep_strain REAL,
        PRIMARY KEY (run_id, time_h, body, node),
        FOREIGN KEY (run_id, time_h) REFERENCES solver_pressure_history
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS solver_initial_thermal_strain (
        run_id INTEGER NOT NULL REFERENCES solver_runs, body TEXT NOT NULL CHECK(body IN ('shaft','hub')),
        node INTEGER NOT NULL CHECK(node > 0),
        radius_mm REAL NOT NULL, strain REAL NOT NULL, PRIMARY KEY (run_id, body, node)
    ) WITHOUT ROWID""")


def _columns(db, table):
    return tuple(row[1] for row in db.execute(f"PRAGMA table_info({table})"))


def _migrate_green_tables(db):
    """Rebuild the two old tables whose unavailable MAPDL fields must admit NULL."""
    if (set(_columns(db, "solver_runs")) != {"run_id", *_RUN_COLUMNS}
            or set(_columns(db, "solver_radial_fields")) != set(_RADIAL_COLUMNS)):
        raise ValueError("Unrecognized solver table layout. Migration would discard columns or data.")
    schema_objects = db.execute("""
        SELECT sql FROM sqlite_schema
        WHERE tbl_name IN ('solver_runs','solver_radial_fields')
          AND type IN ('index','trigger') AND sql IS NOT NULL
        ORDER BY type, name
    """).fetchall()
    old_columns = ", ".join(("run_id", *_RUN_COLUMNS))
    radial_columns = ", ".join(_RADIAL_COLUMNS)
    db.execute(f"CREATE TEMP TABLE old_runs AS SELECT {old_columns} FROM solver_runs")
    db.execute(f"CREATE TEMP TABLE old_fields AS SELECT {radial_columns} FROM solver_radial_fields")
    db.execute("DROP TABLE solver_radial_fields")
    db.execute("DROP TABLE solver_runs")
    _create_tables(db)
    # The original solver advanced explicit RK4 once per integration interval.
    # A legacy result has no trustworthy creation timestamp.
    db.execute(f"""INSERT INTO solver_runs ({old_columns}, solver, substeps, created_utc)
        SELECT {old_columns}, CASE method WHEN 'green' THEN 'Green'
          WHEN 'strong2' THEN 'FD' WHEN 'strong2_factorized' THEN 'FD' END, 1, NULL
        FROM old_runs""")
    db.execute(f"INSERT INTO solver_radial_fields ({radial_columns}) SELECT {radial_columns} FROM old_fields")
    for (statement,) in schema_objects:
        db.execute(statement)
    db.execute("DROP TABLE temp.old_runs")
    db.execute("DROP TABLE temp.old_fields")


@contextmanager
def write_run(database):
    """Create/migrate the schema and commit the complete run in one transaction."""
    with closing(sqlite3.connect(check_working_database(database), timeout=60)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        columns = _columns(db, "solver_runs")
        migrating = bool(columns and "solver" not in columns)
        if migrating:
            # SQLite changes foreign_keys only outside transactions. Disable it during
            # the rebuild so other tables and their ON DELETE actions survive intact.
            db.rollback()
            db.execute("PRAGMA foreign_keys = OFF")
            db.execute("BEGIN IMMEDIATE")
            if "solver" not in _columns(db, "solver_runs"):
                _migrate_green_tables(db)
        _create_tables(db)
        yield db
        if migrating:
            violation = db.execute("PRAGMA foreign_key_check").fetchone()
            if violation:
                raise sqlite3.IntegrityError(f"Foreign key violation during migration: {violation}")
        db.commit()
        # Closing the connection rolls back on any exception, including DDL failures.


def insert_run(db, metadata):
    """Insert one run header; SQLite allocates the run ID and UTC timestamp."""
    columns = _RUN_COLUMNS + _NEW_RUN_COLUMNS
    unknown = metadata.keys() - set(columns)
    if unknown:
        raise ValueError(f"Unknown run metadata: {', '.join(sorted(unknown))}")
    names = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    return db.execute(
        f"INSERT INTO solver_runs ({names}) VALUES ({placeholders})",
        tuple(metadata.get(name) for name in columns),
    ).lastrowid


def save_initial_thermal_strain(db, run_id, radii, profiles):
    """Store the prescribed shaft and hub nodal strains in the run transaction."""
    if profiles is None:
        return
    for body, mesh, strain in zip(("shaft", "hub"), radii, profiles, strict=True):
        db.executemany("INSERT INTO solver_initial_thermal_strain VALUES (?,?,?,?,?)",
                       ((run_id, body, node, r, value)
                        for node, (r, value) in enumerate(zip(mesh, strain, strict=True), 1)))


def save_creep_law(db, run_id, creep_option, crossover_hours):
    """Option 10 is the historical default. Record the parameters for option 11."""
    if creep_option == 10:
        return
    db.execute("""CREATE TABLE IF NOT EXISTS solver_creep_law (
        run_id INTEGER PRIMARY KEY REFERENCES solver_runs,
        creep_option INTEGER NOT NULL CHECK (creep_option = 11),
        shaft_crossover_h REAL NOT NULL CHECK (shaft_crossover_h >= 0),
        hub_crossover_h REAL NOT NULL CHECK (hub_crossover_h >= 0)
    )""")
    db.execute("INSERT INTO solver_creep_law VALUES (?,?,?,?)", (run_id, creep_option, *crossover_hours))


_PRESSURE_COLUMNS = ("time_h", "pressure_MPa")
_PROFILE_COLUMNS = (
    "time_h", "body", "node", "radius_mm", "radial_stress_MPa",
    "hoop_stress_MPa", "axial_stress_MPa",
)


def _export_query(db, kind, case, run_id, configuration, body, time_h):
    if kind not in ("pressure", "profile"):
        raise ValueError("Select pressure or profile.")
    if sum(key is not None for key in (case, run_id, configuration)) != 1:
        raise ValueError("Select exactly one case, run ID, or MAPDL configuration.")
    if body not in ("shaft", "hub"):
        raise ValueError("Select hub or shaft.")
    if kind == "pressure" and (time_h is not None or body != "hub"):
        raise ValueError("Time and body selection apply only to profiles.")
    if run_id is not None:
        key, value = "run_id", run_id
        table = "solver_pressure_history" if kind == "pressure" else "solver_radial_fields"
    elif configuration is not None:
        key, value = "configuration", configuration
        table = "mapdl_pressure_history" if kind == "pressure" else "mapdl_radial_fields"
    else:
        key, value = "case_id", case
        table = "pressure_history" if kind == "pressure" else "radial_fields"
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
                      (table,)).fetchone():
        raise ValueError(f"This database has no {table} data.")
    # Table, key and columns come from the fixed schema above. All selector values are bound.
    if kind == "pressure":
        return (_PRESSURE_COLUMNS, f"SELECT time_h, pressure_MPa FROM {table} "
                f"WHERE {key}=? ORDER BY time_h", (value,))
    if time_h is None:
        time_h = db.execute(f"SELECT MAX(time_h) FROM {table} WHERE {key}=? AND body=?",
                            (value, body)).fetchone()[0]
    elif not math.isfinite(time_h):
        raise ValueError("The requested profile time must be finite.")
    return (_PROFILE_COLUMNS, f"SELECT {', '.join(_PROFILE_COLUMNS)} FROM {table} "
            f"WHERE {key}=? AND body=? AND time_h=? ORDER BY node", (value, body, time_h))


def _csv_number(value):
    if value is None or not math.isfinite(value):
        raise ValueError("A result is missing or non-finite.")
    return format(value, ".17g")


def _write_verified_csv(db, columns, query, params, staged):
    count = 0
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in db.execute(query, params):
            writer.writerow(val if col in ("body", "node") else _csv_number(val)
                            for col, val in zip(columns, row))
            count += 1
    if count == 0:
        raise ValueError("No saved rows match the selection.")
    with staged.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader)) != columns:
            raise ValueError("CSV check failed for the column names.")
        for index, expected in enumerate(db.execute(query, params), 1):
            row = next(reader, [])
            if len(row) != len(columns):
                raise ValueError(f"CSV check failed for the width of row {index}.")
            for col, cell, val in zip(columns, row, expected):
                if col == "body":
                    matches = cell == val
                elif col == "node":
                    matches = int(cell) == val
                else:
                    matches = float(cell).hex() == float(val).hex()
                if not matches:
                    raise ValueError(f"CSV check failed at row {index}, column {col}.")
        if next(reader, None) is not None:
            raise ValueError("CSV check found extra rows.")
    return count


@contextmanager
def _staged_file(database, output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if output.resolve() in (Path(str(database) + suffix) for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("The output path is reserved for SQLite.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "export"
        yield staged
        if os.name == "nt":
            staged.rename(output)
        else:
            os.link(staged, output)


@contextmanager
def _snapshot(database):
    uri = Path(database).resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        yield db


def export_csv(kind, database, output, *, case=None, run_id=None, configuration=None,
               body="hub", time_h=None):
    """Export one ordered series/profile, verify every CSV value, and return its row count."""
    database = Path(database).resolve(strict=True)
    with _snapshot(database) as db, _staged_file(database, output) as staged:
        if kind == "green-matrix":
            cases = tuple(r[0] for r in db.execute("SELECT case_id FROM cases ORDER BY family,design"))
            if not cases:
                raise ValueError("The database has no published Green cases.")
            columns = ("time_h", *(c + "_MPa" for c in cases))
            pivot = ", ".join("MAX(CASE WHEN case_id=? THEN pressure_MPa END)" for _ in cases)
            query = f"SELECT time_h, {pivot} FROM pressure_history GROUP BY time_h ORDER BY time_h"
            params = cases
        else:
            columns, query, params = _export_query(db, kind, case, run_id, configuration, body, time_h)
        return _write_verified_csv(db, columns, query, params, staged)


def _run_arrays(db, run_id):
    import numpy as np

    meta = db.execute("SELECT nodes_per_body,saved_times,method FROM solver_runs WHERE run_id=?",
                      (run_id,)).fetchone()
    if not meta or not meta[1]:
        raise ValueError(f"No saved states for run {run_id}.")
    nodes, states, method = meta
    times, pressure = np.asarray(db.execute(
        "SELECT time_h,pressure_MPa FROM solver_pressure_history WHERE run_id=? ORDER BY time_h",
        (run_id,)).fetchall(), dtype=float).T
    if len(times) != states:
        raise ValueError("Pressure samples differ from the run catalog.")
    fields = np.empty((states, 2, nodes, 8))
    for b, body in enumerate(("shaft", "hub")):
        cursor = db.execute("""SELECT time_h,node,radius_mm,displacement_mm,radial_stress_MPa,
            hoop_stress_MPa,axial_stress_MPa,radial_creep_strain,hoop_creep_strain,axial_creep_strain
            FROM solver_radial_fields WHERE run_id=? AND body=? ORDER BY time_h,node""", (run_id, body))
        for i, t in enumerate(times):
            rows = np.asarray(cursor.fetchmany(nodes), dtype=float)
            if (rows.shape != (nodes, 10) or not np.all(rows[:, 0] == t)
                    or not np.array_equal(rows[:, 1], np.arange(1, nodes+1))):
                raise ValueError(f"Incomplete {body} field at {t} h.")
            fields[i, b] = rows[:, 2:]
        if cursor.fetchone() is not None:
            raise ValueError(f"Unexpected extra {body} field rows.")
    if not np.all(fields[..., 0] == fields[0, ..., 0]):
        raise ValueError("The radial mesh changes across saved states.")
    result = dict(t=times, p=pressure, r=fields[0, ..., 0], u=fields[..., 1],
                  stress=fields[..., 2:5].transpose(0, 1, 3, 2),
                  creep=fields[..., 5:8].transpose(0, 1, 3, 2))
    if _columns(db, "solver_initial_thermal_strain"):
        rows = db.execute("""SELECT radius_mm,strain FROM solver_initial_thermal_strain
            WHERE run_id=? ORDER BY CASE body WHEN 'shaft' THEN 0 ELSE 1 END,node""", (run_id,)).fetchall()
        if rows:
            radii, strain = np.asarray(rows).T
            if not np.array_equal(radii, result["r"].ravel()):
                raise ValueError("The thermal strain profile does not match the run mesh.")
            result["initial_thermal_strain"] = strain.reshape(2, nodes)
    if _columns(db, "solver_creep_law"):
        law = db.execute("""SELECT creep_option,shaft_crossover_h,hub_crossover_h
                            FROM solver_creep_law WHERE run_id=?""", (run_id,)).fetchone()
        if law is not None:
            result["creep_option"] = np.asarray(law[0])
            result["crossover_hours"] = np.asarray(law[1:])
    if _columns(db, "mapdl_axial_arrays"):
        for key, dtype, shape, blob in db.execute("SELECT field,dtype,shape,values_zlib "
                    "FROM mapdl_axial_arrays WHERE run_id=? ORDER BY field",(run_id,)):
            result[key] = np.frombuffer(zlib.decompress(blob), dtype=dtype).reshape(json.loads(shape))
    if method in CONTACT_METHODS:
        _check_contact_history(pressure, result, method)
    return result


def array_rows(owner, fields):
    import numpy as np

    rows = []
    for key, value in fields.items():
        array = np.asarray(value)
        if array.dtype.kind not in "fiuU":
            raise ValueError(f"Unsupported reference field {key}: {array.dtype}")
        rows.append((owner, key, array.dtype.str, json.dumps(array.shape),
                     zlib.compress(array.tobytes(order="C"))))
    if not rows:
        raise ValueError("A reference calculation returned no fields.")
    return rows


def _check_contact_history(pressures, fields, method):
    """Check both ends of the CONTA172 edge against its normal pressure."""
    import numpy as np

    if not {"contact_status", "contact_penetration_mm"} <= fields.keys():
        raise ValueError("Surface contact requires status and penetration at both endpoints.")
    pressure = np.asarray(pressures)
    status = np.asarray(fields["contact_status"])
    penetration = np.asarray(fields["contact_penetration_mm"])
    shape = (pressure.size, 2)
    if pressure.ndim != 1 or not pressure.size or status.shape != shape or penetration.shape != shape:
        raise ValueError("Contact states and penetrations must have two endpoint values per pressure sample.")
    if (not np.isin(status, [0, 1, 2, 3]).all() or not np.isfinite(penetration).all()
            or not np.isfinite(pressure).all() or np.any(pressure < 0)):
        raise ValueError("Invalid unilateral contact status, penetration or pressure.")
    closed = status >= 2
    if method == MAPDL_CONTACT_METHOD:
        if np.any(np.abs(penetration[closed]) > CLOSURE_CHECK_MM):
            raise ValueError("A closed normal-Lagrange endpoint exceeds the zero-gap check.")
    elif method == PENALTY_METHOD:
        if np.any(penetration[closed] < 0):
            raise ValueError("A closed penalty endpoint has negative penetration.")
    else:
        raise ValueError(f"Unknown surface contact formulation: {method}")
    if np.any(pressure[~closed.any(axis=1)] > 0):
        raise ValueError("Contact penetration or normal pressure is inconsistent with the endpoint states.")


def save_axial_fields(db, run_id, fields):
    """Store the additional native FE quantities in the same transaction as the run."""
    method, states = db.execute("SELECT method,saved_times FROM solver_runs WHERE run_id=?", (run_id,)).fetchone()
    if method in CONTACT_METHODS:
        pressures = [p for p, in db.execute("SELECT pressure_MPa FROM solver_pressure_history "
                     "WHERE run_id=? ORDER BY time_h", (run_id,))]
        if len(pressures) != states:
            raise ValueError("Contact pressure sample count differs from the run catalog.")
        _check_contact_history(pressures, fields, method)
    db.execute("""CREATE TABLE IF NOT EXISTS mapdl_axial_arrays (
        run_id INTEGER NOT NULL REFERENCES solver_runs, field TEXT NOT NULL, dtype TEXT NOT NULL,
        shape TEXT NOT NULL, values_zlib BLOB NOT NULL, PRIMARY KEY(run_id,field)) WITHOUT ROWID""")
    db.executemany("INSERT INTO mapdl_axial_arrays VALUES (?,?,?,?,?)", array_rows(run_id, fields))


def save_reference(database, name, fields):
    """Commit a named calculation directly from its typed NumPy arrays."""
    rows = array_rows(name, fields)
    with write_run(database) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS reference_arrays (
            name TEXT NOT NULL, field TEXT NOT NULL, dtype TEXT NOT NULL, shape TEXT NOT NULL,
            values_zlib BLOB NOT NULL, PRIMARY KEY(name,field)) WITHOUT ROWID""")
        db.execute("DELETE FROM reference_arrays WHERE name=?", (name,))
        db.executemany("INSERT INTO reference_arrays VALUES (?,?,?,?,?)", rows)


def _reference_arrays(db, name):
    import numpy as np

    arrays = {}
    for key, dtype, shape, data in db.execute(
            "SELECT field,dtype,shape,values_zlib FROM reference_arrays WHERE name=? ORDER BY field", (name,)):
        arrays[key] = np.frombuffer(zlib.decompress(data), dtype=dtype).reshape(json.loads(shape))
    if not arrays:
        raise ValueError(f"Unknown reference calculation: {name}")
    return arrays


def export_npz(database, output, *, name=None, run_id=None):
    """Encode freshly calculated arrays as a portable NumPy archive and read it back."""
    import numpy as np

    database = Path(database).resolve(strict=True)
    if (name is None) == (run_id is None):
        raise ValueError("Select one calculation name or run ID.")
    with _snapshot(database) as db, _staged_file(database, output) as staged:
        arrays = _run_arrays(db, run_id) if run_id is not None else _reference_arrays(db, name)
        with staged.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        with np.load(staged, allow_pickle=False) as exported:
            if set(exported.files) != arrays.keys():
                raise ValueError("NPZ field names differ.")
            for key, values in arrays.items():
                if exported[key].dtype != values.dtype or exported[key].shape != values.shape:
                    raise ValueError(f"NPZ type or shape changed: {key}")
                np.testing.assert_array_equal(exported[key], values)


def export_sweep(database, reference, output_dir):
    """Recreate the paper sweep and its verification index in a new directory."""
    output_dir = Path(output_dir).absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new export directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with _snapshot(database) as work, _snapshot(reference or database) as ref, tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
        stage = Path(temp) / "results"
        if work.execute("SELECT 1 FROM sqlite_master WHERE name='solver_runs'").fetchone():
            selection = ("JOIN publication_runs USING(run_id)" if _columns(work, "publication_runs") else "")
            runs = work.execute(f"""SELECT run_id,solver,case_id,configuration,nodes_per_body,steps,substeps,saved_times,method
                FROM solver_runs {selection} ORDER BY run_id""").fetchall()
        else:
            runs = work.execute("""SELECT NULL,'Green',c.case_id,NULL,
                (SELECT count(*) FROM radial_fields AS f
                 WHERE f.case_id=c.case_id AND f.time_h=0 AND f.body='hub'),
                count(*)-1, 1, count(*), 'green' FROM cases AS c JOIN pressure_history AS p USING (case_id)
                GROUP BY c.case_id ORDER BY c.family,c.design""").fetchall()
            runs += work.execute("""SELECT NULL,'MAPDL','F'||family||'_D'||design,configuration,
                nodes_per_body,steps,substeps,steps+1,'implicit-creep'
                FROM mapdl_configurations ORDER BY configuration""").fetchall()
        expected = {("Green", c) for c, in ref.execute("SELECT case_id FROM cases")}
        expected.update(("MAPDL", c) for c, in ref.execute("SELECT configuration FROM mapdl_configurations"))
        if not runs or len(runs) != len(expected) or {(s, cfg or c) for _,s,c,cfg,*_ in runs} != expected:
            raise ValueError("The sweep needs one run per published Green case and MAPDL configuration.")
        methods = {row[-1] for row in runs if row[1] == "MAPDL"}
        # Early published catalogs predate the method column and used radial constraints.
        reference_methods = ({m for m, in ref.execute("SELECT DISTINCT method FROM mapdl_configurations")}
                             if "method" in _columns(ref, "mapdl_configurations") else {"implicit-creep"})
        if len(methods) > 1 or methods != reference_methods:
            raise ValueError(f"MAPDL sweep methods {sorted(methods)} and reference methods "
                             f"{sorted(reference_methods)} must specify the same single contact formulation.")
        report = []
        for run_id, solver, case, config, nodes, steps, substeps, samples, method in runs:
            key = config or case
            if not re.fullmatch(r"F[1-4]_D[0-4](?:_[A-Za-z0-9]+)*", key):
                raise ValueError(f"Unexpected paper case or configuration: {key!r}")
            relative = Path(f"{solver.lower()}_{key}_pressure.csv")
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            published_case = None if config else case
            columns, query, params = _export_query(work, "pressure",
                published_case if run_id is None else None, run_id, config if run_id is None else None, "hub", None)
            n = _write_verified_csv(work, columns, query, params, dest)
            _, query, params = _export_query(ref, "pressure", published_case, None, config, "hub", None)
            if n != samples or n != steps+1:
                raise ValueError(f"Unexpected sample count for {key}.")
            with dest.open(newline="", encoding="utf-8") as f:
                for i, (row, published) in enumerate(zip(csv.DictReader(f), ref.execute(query, params), strict=True), 1):
                    if any(float(row[col]).hex() != float(v).hex() for col, v in zip(columns, published)):
                        raise ValueError(f"Published results differ for {key} at row {i}.")
            report.append(dict(run_id=run_id, solver=solver, case_id=case, configuration=config,
                               nodes_per_body=nodes, steps=steps, substeps=substeps, csv=relative.as_posix(),
                               samples=n, exact_pairs=n, max_time_error_h=0.0, max_pressure_error_MPa=0.0))
            if CONTACT_METHODS.intersection(methods):
                report[-1]["method"] = method
        with (stage/"pressure_history_index.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=report[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(report)
        stage.rename(output_dir)
    return len(report)


def export_main(argv=None):
    parser = argparse.ArgumentParser(description="Export verified CSV or NPZ data from SQLite.")
    subcommands = parser.add_subparsers(dest="kind", required=True)
    for kind in ("pressure", "profile"):
        command = subcommands.add_parser(kind)
        command.add_argument("--database", type=Path, required=True, help="SQLite source (read-only)")
        selection = command.add_mutually_exclusive_group(required=True)
        selection.add_argument("--case", help="Published Green case, e.g. F4_D2")
        selection.add_argument("--run-id", type=int, help="Execution ID in the working database")
        selection.add_argument("--configuration", help="Published MAPDL pressure series, e.g. F4_D2_N80_M144")
        command.add_argument("--output", type=Path, required=True, help="New CSV file")
        if kind == "profile":
            command.add_argument("--body", choices=("hub", "shaft"), default="hub")
            command.add_argument("--time-h", type=float, help="Exact stored time in hours (default: final saved profile)")
    matrix = subcommands.add_parser("green-matrix", help="one published Green pressure column per case")
    matrix.add_argument("--database", required=True, type=Path)
    matrix.add_argument("--output", required=True, type=Path)
    archive = subcommands.add_parser("npz", help="export numerical arrays for a reference calculation or a saved run")
    archive.add_argument("--database", required=True, type=Path)
    select = archive.add_mutually_exclusive_group(required=True)
    select.add_argument("--name", help="reference calculation name from reference_arrays")
    select.add_argument("--run-id", type=int)
    archive.add_argument("--output", required=True, type=Path)
    sweep = subcommands.add_parser("sweep", help="export and verify all 42 working runs and write their CSV index")
    sweep.add_argument("--database", required=True, type=Path)
    sweep.add_argument("--reference", type=Path, help="published SQLite reference (default: tables in --database)")
    sweep.add_argument("--output-dir", required=True, type=Path, help="new output directory")
    args = vars(parser.parse_args(argv))
    kind = args.pop("kind")
    try:
        if kind == "npz":
            export_npz(**args)
            print(f"Verified NPZ: {args['output']}")
        elif kind == "sweep":
            count = export_sweep(**args)
            print(f"Verified {count} histories: {args['output_dir']}")
        else:
            count = export_csv(kind, **args)
            print(f"Verified {count} rows: {args['output']}")
    except (OSError, ValueError, sqlite3.Error, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(export_main())
