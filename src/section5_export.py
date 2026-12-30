"""Export the four main Section 5 figures, Figure S3 and their numerical data."""
from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops

import creep_solver as solver
from mapdl_refinement import SELECTED_CASES
from results_db import _reference_arrays, _run_arrays, _snapshot, check_working_database
import section5_studies
import section5_literature


# The D0--D4 symbols, dash patterns and marker phases follow the submitted PGFPlots styles.
DESIGN_STYLES = [("o", "-", 0), ("s", "--", 3), ("^", "-.", 6), ("D", ":", 9),
                 ("x", (0, (5, 2, 1, 2, 1, 2)), 12)]
S3_CE_GRIDS = ((20, 24), (40, 12), (80, 8))
S3_DIVISIONS = (2, 4, 8, 12, 16, 24)
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.prop_cycle": plt.cycler(color=["black"]), "axes.edgecolor": "black",
    "axes.linewidth": .4, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": ".85", "grid.linewidth": .25, "grid.linestyle": "-",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": .4, "ytick.major.width": .4,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": .85, "lines.markersize": 3.5, "lines.markeredgewidth": .6,
    "lines.markerfacecolor": "white", "lines.markeredgecolor": "black",
    "legend.frameon": False, "legend.handlelength": 3.0, "legend.fontsize": 8,
    "axes.labelsize": 9, "axes.titlesize": 10,
})


def panels(rows=1, cols=2, height=3):
    return plt.subplots(rows, cols, figsize=(7, height), layout="constrained")


def finish(fig, path):
    # Check the artwork itself before encoding the submission-resolution grayscale PNG.
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=600, bbox_inches="tight", facecolor="white")
        buffer.seek(0)
        with Image.open(buffer) as rendered:
            red, green, blue = rendered.convert("RGB").split()
            if ImageChops.difference(red, green).getbbox() or ImageChops.difference(red, blue).getbbox():
                raise ValueError(f"{path.name} contains a colored element")
            red.save(path, dpi=(600, 600))
    plt.close(fig)


def pressure_axis(ax):
    ax.set(xscale="symlog", xlim=(0, 1e6), xlabel="Elapsed time (h)", ylabel="Contact pressure (MPa)")
    ax.set_xticks([0, 1e2, 1e4, 1e6], ["0", r"$10^2$", r"$10^4$", r"$10^6$"])


def methods(base, studies, ce_db, ce_id, output):
    fig, (pressure, stress) = panels()
    green_id, = base.execute("SELECT run_id FROM cases WHERE case_id='F4_D2'").fetchone()
    green = _run_arrays(base, green_id)
    ce = _run_arrays(ce_db, ce_id)
    fd_time, fd_pressure = np.asarray(studies.execute(
        "SELECT time_h,pressure_MPa FROM section5_fd_pressure ORDER BY time_h").fetchall()).T
    np.testing.assert_allclose(ce["t"], green["t"], rtol=1e-12, atol=2e-8)
    np.testing.assert_array_equal(fd_time, green["t"])
    fd_hoop = []
    for i, body in enumerate(("shaft", "hub")):
        radius, hoop = np.asarray(studies.execute("SELECT radius_mm,hoop_MPa FROM section5_fd_hoop "
                                  "WHERE body=? ORDER BY radius_mm", (body,)).fetchall()).T
        np.testing.assert_allclose(radius, green["r"][i])
        np.testing.assert_allclose(ce["r"][i], radius)
        fd_hoop.append(hoop)
    np.testing.assert_allclose([green["p"][-1], fd_pressure[-1], ce["p"][-1]],
                               [16.8186,16.8007,16.9617], atol=.00005, rtol=0)
    for label, marker, style, offset, p, hoop in (
            ("Green", "o", "-", 1, green["p"], green["stress"][-1,:,1]),
            ("Direct FD", "^", "--", 5, fd_pressure, fd_hoop),
            ("MAPDL", "s", ":", 9, ce["p"], ce["stress"][-1,:,1])):
        pressure.plot(green["t"], p, ls=style, marker=marker, markevery=(offset, 14), label=label)
        for r, h in zip(green["r"], hoop, strict=True):
            stress.plot(r, h, ls=style, marker=marker, markevery=(offset, 14))
    pressure_axis(pressure)
    pressure.legend()
    stress.set(xlabel="Radius (mm)", ylabel="Hoop stress (MPa)", title="End of hold")
    stress.axvline(50, color=".65", lw=.6)
    finish(fig, output / "three-methods.png")


def idealized(base, output, write):
    fig, axes = panels(2, 2, 4.4)
    for family, ax in enumerate(axes.flat, 1):
        for design, (marker, style, offset) in enumerate(DESIGN_STYLES):
            rows = base.execute("SELECT time_h,pressure_MPa FROM pressure_history WHERE case_id=? "
                                "ORDER BY time_h", (f"F{family}_D{design}",)).fetchall()
            if len(rows) != 145:
                raise ValueError(f"Incomplete pressure history for F{family}/D{design}")
            t, p = np.asarray(rows).T
            positive = t > 0
            ax.semilogx(t[positive], p[positive], ls=style, marker=marker,
                        markevery=(offset, 16), label=f"D{design}")
        ax.set(title=f"F{family}", xlim=(1, 1e6), xticks=[1, 1e2, 1e4, 1e6], ylim=(0, 50))
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed time (h)")
    for ax in axes[:,0]:
        ax.set_ylabel("Contact pressure (MPa)")
    finish(fig, output / "principal-histories.png")
    q = base.execute("SELECT design,shaft_beta,hub_beta,initial_pressure_MPa FROM cases "
                     "WHERE family=1 ORDER BY design")
    write(output/"table1-designs.csv", [c[0] for c in q.description], q)


def pressure_figure(c, d, ct, cp, dt, dp, output):
    """Figure 4. Case C uses all 20 FE points. Case D uses the 11 FE means."""
    from matplotlib.ticker import StrMethodFormatter

    with plt.rc_context({
            "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
            "axes.linewidth": .6, "axes.labelpad": 3, "axes.labelsize": 10,
            "legend.fontsize": 9.35, "xtick.labelsize": 9, "ytick.labelsize": 9,
            "xtick.direction": "out", "ytick.direction": "out", "axes.grid": False,
            "axes.titlesize": 11.6}):
        fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.75))
        fig.subplots_adjust(left=.077, right=.97, bottom=.175, top=.885, wspace=.26)
        panels = (
            ("(a)  Case C", (c["time_h"], c["green_von_mises_MPa"], c["analytical_MPa"]),
             ct, cp, "o", ("Green, von Mises", "Published reduction", "Digitized FE")),
            ("(b)  Case D", d, dt, dp, "D", ("Free hub, interior", "Both restrained", "Digitized FE mean")),
        )
        for ax, (title, (t, p, p2), mt, mp, marker, names) in zip(axes, panels, strict=True):
            ax.set(xlim=(-180, 10250), ylim=(5, 66), xlabel="Elapsed time (h)", ylabel="Contact pressure (MPa)")
            ax.set_xticks([0, 2500, 5000, 7500, 10000])
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.set_yticks([10, 20, 30, 40, 50, 60])
            ax.set_title(title, pad=4.4)
            ax.tick_params(axis="both", length=2.4, width=.6)
            ax.grid(axis="y", lw=.4, color=".84")
            ax.plot(t, p, "-", color="black", lw=1.15, label=names[0])
            ax.plot(t, p2, linestyle=(0, (4.1, 2.6)), color=".25", lw=1.08, label=names[1])
            ax.plot(mt, mp, ls="none", marker=marker, mfc="white", mec="black", ms=4.05, mew=.74, label=names[2])
            ax.legend(loc="upper right", bbox_to_anchor=(1.01, 1), handlelength=2.6, labelspacing=.28,
                      handletextpad=.55, borderpad=.05)
        finish(fig, output / "esposito.png")


def literature(base, studies, output, write):
    c = _reference_arrays(base, "evidence/literature/esposito.npz")
    d = np.asarray(studies.execute("SELECT time_h,free_hub_MPa,both_fixed_MPa FROM section5_esposito_d "
                                   "ORDER BY time_h").fetchall()).T
    marker_sql = "SELECT time_h,pressure_MPa FROM section5_esposito_markers WHERE case_id=? ORDER BY time_h"
    ct, cp = np.asarray(studies.execute(marker_sql, ("C",)).fetchall()).T
    dt, dp = np.asarray(studies.execute(marker_sql, ("D",)).fetchall()).T
    pressure_figure(c, d, ct, cp, dt, dp, output)
    section5_literature.export(base, studies, c, d, ct, cp, dt, dp, output, write)


def graded_hub(base, output):
    graded = _reference_arrays(base,"evidence/graded-hub/graded.npz")
    uniform = _reference_arrays(base,"evidence/graded-hub/uniform.npz")
    np.testing.assert_array_equal(graded["t"], uniform["t"])
    np.testing.assert_allclose([*graded["p"][[0,-1]], *uniform["p"][[0,-1]]],
                               [14.934,14.040,13.909,13.145], atol=.0005, rtol=0)
    fig, (pressure, stress) = panels()
    for result, label, style, marker in ((graded,"Graded hub","-","^"),(uniform,"Uniform hub","--","s")):
        pressure.plot(result["t"], result["p"], ls=style, marker=marker, markevery=16, label=label)
    pressure_axis(pressure)
    pressure.legend(loc="center left")
    for t, label, style, fill, offset in ((0,"Assembly","--","white",0),(1e5,r"$10^5$ h",":","white",3),
                                          (1e6,r"$10^6$ h","-","black",6)):
        step, = np.flatnonzero(np.isclose(graded["t"], t, rtol=1e-10, atol=0))
        equivalent = solver.equivalent(graded["stress"][step])
        for body, marker in enumerate(("s","^")):
            stress.plot(graded["r"][body], equivalent[body], ls=style, marker=marker,
                        markevery=(offset,10), markerfacecolor=fill, label=label if body == 0 else "_nolegend_")
    stress.axvline(50, color=".65", lw=.6)
    stress.set(xlabel="Radius (mm)", ylabel="Equivalent stress (MPa)", xticks=[25,50,75,100])
    stress.legend()
    finish(fig, output/"graded-hub-comparison.png")


def export_study_tables(studies, output, write):
    names = {"creep_inputs":"table1-creep", "coupon":"table3-aa2124-sic", "opening":"table4-opening"}
    for name, (_, key) in section5_studies.TABLES.items():
        cursor = studies.execute(f"SELECT * FROM section5_{name} ORDER BY {key}")
        write(output/(names.get(name, name.replace("_","-"))+".csv"), [c[0] for c in cursor.description], cursor)


def selected_grid_errors(db, methods):
    data = _reference_arrays(db, "evidence/selected-grid-errors.npz")
    fields = ("case", "method", "nodes", "divisions", "max_pressure_diff_pct")
    errors = {}
    for case, method, nodes, divisions, value in zip(*(data[key] for key in fields), strict=True):
        if method in methods:
            key = (str(case), str(method), int(nodes), int(divisions))
            if key in errors or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid Figure S3 point: {key}")
            errors[key] = float(value)
    return errors


def archived_ce_errors(archive):
    """Recover the constraint-equation pressure errors from the archived histories."""
    if archive.execute("PRAGMA user_version").fetchone() != (4,):
        raise ValueError("Figure S3 requires the version 4 constraint-equation archive.")
    recorded = selected_grid_errors(archive, {"MAPDL"})
    rows = []
    for case in SELECTED_CASES:
        ref = _reference_arrays(archive, f"evidence/grid/{case}_N120_L96.npz")
        for nodes, divisions in S3_CE_GRIDS:
            if nodes == 80:
                history = archive.execute(
                    "SELECT time_h, pressure_MPa FROM mapdl_configurations "
                    "JOIN solver_pressure_history USING(run_id) WHERE configuration=? "
                    "AND method='implicit-creep' ORDER BY time_h", (case + "_N80_L8",)).fetchall()
                time, pressure = np.asarray(history).T
            else:
                fields = _reference_arrays(archive, f"selected/{case}/N{nodes}_L{divisions}.npz")
                time = fields["time_h"]
                pressure = -fields["stress_MPa"][:, 0, 0, -1]  # Shaft outer node, radial stress
            stride = 96 // divisions
            np.testing.assert_allclose(time, ref["t"][::stride], rtol=0, atol=2e-8)
            expected = ref["p"][::stride]
            error = float(100 * np.max(np.abs((pressure - expected) / expected)))
            key = (case, "MAPDL", nodes, divisions)
            np.testing.assert_allclose(error, recorded.pop(key), rtol=1e-12, atol=0, err_msg=str(key))
            rows.append((case, nodes, divisions, error))
    if recorded:
        raise ValueError("Unexpected MAPDL comparison in the Figure S3 archive.")
    return rows


def prepare_s3_ce(database, archive_path):
    """Add the twelve recalculated S3 markers to the compact Figure 2 replay."""
    target = check_working_database(database)
    with _snapshot(archive_path) as archive:
        rows = archived_ce_errors(archive)
    with closing(sqlite3.connect(target.resolve(strict=True).as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA user_version").fetchone() != (0,):
            raise ValueError("Choose the compact Figure 2 CE replay as the destination.")
        ce_figure2_run(db)
        db.execute("CREATE TABLE IF NOT EXISTS section5_ce_grid_errors ("
                   "case_id TEXT NOT NULL, nodes INTEGER NOT NULL, divisions INTEGER NOT NULL, "
                   "max_pressure_diff_pct REAL NOT NULL CHECK(max_pressure_diff_pct > 0), "
                   "PRIMARY KEY(case_id,nodes,divisions)) WITHOUT ROWID")
        db.execute("DELETE FROM section5_ce_grid_errors")
        db.executemany("INSERT INTO section5_ce_grid_errors VALUES (?,?,?,?)", rows)
    print(f"Verified and saved {len(rows)} constraint-equation markers in {target}")


def grid_effects(base, ce_db, output, write):
    errors = selected_grid_errors(base, {"green", "strong2"})
    if ce_db.execute("PRAGMA user_version").fetchone() == (4,):
        markers = archived_ce_errors(ce_db)
    else:
        if not ce_db.execute("SELECT 1 FROM sqlite_schema WHERE name='section5_ce_grid_errors'").fetchone():
            raise ValueError("Figure S3 CE markers are missing. Run prepare-s3-ce on this replay "
                             "or use paper-data.sqlite as --ce-reference.")
        markers = ce_db.execute("SELECT case_id,nodes,divisions,max_pressure_diff_pct "
                                "FROM section5_ce_grid_errors").fetchall()
    for case, nodes, divisions, value in markers:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid CE pressure difference for {case}, {nodes}/{divisions}")
        errors[case, "implicit-creep", nodes, divisions] = value

    rows = []
    fig, axes = panels(2, 2, 4.5)
    for case, ax in zip(SELECTED_CASES, axes.flat, strict=True):
        for method, name, marker in (("green", "Green", "o"), ("strong2", "FD", "^")):
            for nodes, style in zip((20, 40, 80, 120), ("-", "--", ":", "-."), strict=True):
                values = [errors.pop((case, method, nodes, d)) for d in S3_DIVISIONS]
                ax.semilogy(S3_DIVISIONS, values, marker=marker, ls=style, label=f"{name} {nodes}")
                rows.extend((case, method, nodes, d, v) for d, v in zip(S3_DIVISIONS, values, strict=True))
        for (nodes, d), marker, fill in zip(S3_CE_GRIDS, ("s", "s", "D"), ("white", "black", "white"), strict=True):
            value = errors.pop((case, "implicit-creep", nodes, d))
            ax.semilogy([d], [value], ls="none", marker=marker, markerfacecolor=fill, ms=4,
                        label=f"MAPDL (constraint equations), {nodes}")
            rows.append((case, "implicit-creep", nodes, d, value))
        ax.set(title=case.replace("_", "/"), xlabel="Divisions per decade",
               ylabel="Pressure difference (%)", xticks=S3_DIVISIONS)
    if errors:
        raise ValueError(f"Unexpected points in the Figure S3 data: {list(errors)}")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=7)
    finish(fig, output/"grid-effects.png")
    write(output/"grid-effects.csv", ("case_id", "method", "nodes_per_body", "divisions_per_decade",
                                       "max_pressure_diff_pct"), rows)


def ce_figure2_run(ce_db):
    version, = ce_db.execute("PRAGMA user_version").fetchone()
    catalog = "mapdl_configurations" if version == 4 else "solver_runs"
    if version not in (0, 4) or not ce_db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name=?", (catalog,)).fetchone():
        raise ValueError("Figure 2 requires the archived constraint-equation calculation.")
    runs = ce_db.execute(f"SELECT run_id,method FROM {catalog} WHERE solver='MAPDL' "
                         "AND configuration='F4_D2_N80_M144' AND nodes_per_body=80 "
                         "AND steps=144 AND substeps=1 AND saved_times=145").fetchall()
    if len(runs) != 1 or runs[0][1] != "implicit-creep":
        raise ValueError("Figure 2 requires one F4/D2 constraint-equation run on the manuscript grid.")
    return runs[0][0]


def export(database, ce_reference, output, write):
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new Section 5 export directory: {output}")
    with _snapshot(database) as studies, _snapshot(ce_reference) as ce_db:
        version, = ce_db.execute("PRAGMA user_version").fetchone()
        ce_id = ce_figure2_run(ce_db)
        if studies.execute("SELECT 1 FROM sqlite_schema WHERE name='cases'").fetchone():
            base = studies
        elif version == 4:
            base = ce_db
        else:
            raise ValueError("A focused Section 5 database needs paper-data.sqlite as --ce-reference.")
        section5_studies.verify(studies)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "section5"
            stage.mkdir()
            methods(base, studies, ce_db, ce_id, stage)
            idealized(base, stage, write)
            literature(base, studies, stage, write)
            graded_hub(base, stage)
            grid_effects(base, ce_db, stage, write)
            export_study_tables(studies, stage, write)
            stage.rename(output)
    print(f"Verified and exported the four main figures, Figure S3 (204 points) and the Section 5 tables to {output}")
