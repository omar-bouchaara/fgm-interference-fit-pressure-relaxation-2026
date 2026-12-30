"""Additional Section 5 calculations. Units are mm, MPa and hours unless stated."""
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
from unittest.mock import patch

import numpy as np

import creep_solver as solver
import esposito_case_d
from literature_markers import CHEN_AXIAL, CHEN_HOOP, CHEN_RADIAL, ESPOSITO_C, ESPOSITO_D
from results_db import check_working_database


# The ordering key is also the primary key and the CSV export order.
TABLES = {
    "creep_inputs": ("family body n_inner n_outer B_inner B_outer q50_inner_per_h q50_outer_per_h", "family,body"),
    "esposito_markers": ("case_id time_h pressure_MPa", "case_id,time_h"),
    "chen_markers": ("component radius_mm fe_stress_MPa", "component,radius_mm"),
    "jahed": ("time_h stress_MPa primary_strain", "time_h"),
    "coupon": ("sic_vol_pct depth_mm radius_mm points min_stress_MPa max_stress_MPa "
               "n B_per_h_MPa_minus_n q50_per_h alpha_micro_per_K", "sic_vol_pct"),
    "opening": ("assembly_um loss_fraction hot_start_um hot_end_um cooled_um gap_um "
                "critical_loss_fraction hub_alpha_micro_per_K", "assembly_um,loss_fraction"),
    "esposito_d": ("time_h free_hub_MPa both_fixed_MPa", "time_h"),
    "fd_pressure": ("time_h pressure_MPa", "time_h"),
    "fd_hoop": ("body radius_mm hoop_MPa", "body,radius_mm"),
    "alloy617": ("time_h secondary_MPa combined_MPa secondary_peak_J2_MPa combined_peak_J2_MPa", "time_h"),
    "primary_f1": ("time_h secondary_MPa shaft_primary_MPa hub_primary_MPa both_primary_MPa", "time_h"),
}


def expansion(sic):
    # BIKAR rolled AA2124 plate, 20–300 °C. We add the matrix increment
    # of 0.9 to the NPL composite means for 25–200 °C (see README).
    matrix, c17, c25 = 24.7, 17.1 + 0.9, 16.5 + 0.9
    return np.where(sic <= 17, matrix + (c17 - matrix) * sic / 17,
                    c17 + (c25 - c17) * (sic - 17) / 8)


def _material_data(path, columns, count):
    fields = columns.split()
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != fields:
                raise ValueError("empty file or unexpected columns")
            rows = [tuple(row) for row in reader]
        if len(rows) != count or any(len(row) != len(fields) for row in rows):
            raise ValueError(f"expected {count} complete data rows")
        data = np.array(rows, dtype=[(name, float) for name in fields])
        if not all(np.isfinite(data[name]).all() for name in fields):
            raise ValueError("nonfinite measurement")
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    return data


def material_tables():
    """Fit Table 3 from the reported material data and evaluate the Table 4 thresholds."""
    studies = Path(__file__).resolve().parents[1] / "data" / "studies"
    profile = _material_data(studies / "aa2124-rajan-figure7.csv", "depth_from_outer_edge_mm SiC_vol_pct", 12)
    tests = _material_data(studies / "aa2124-ryu-figure5.csv",
                           "SiC_vol_pct stress_MPa minimum_rate_per_s minimum_rate_per_h", 15)
    depth, vol = profile["depth_from_outer_edge_mm"], profile["SiC_vol_pct"]
    if not (np.all(np.diff(depth) > 0) and np.all(np.diff(vol) < 0)):
        raise ValueError("aa2124-rajan-figure7.csv needs increasing depths and decreasing SiC fractions")
    if np.any(tests["stress_MPa"] <= 0) or np.any(tests["minimum_rate_per_h"] <= 0):
        raise ValueError("aa2124-ryu-figure5.csv needs positive stresses and rates")
    coupons = []
    for sic in (10, 20, 30):
        group = tests[tests["SiC_vol_pct"] == sic]
        stress, rate = group["stress_MPa"], group["minimum_rate_per_h"]
        if len(np.unique(stress)) < 2:
            raise ValueError(f"aa2124-ryu-figure5.csv needs distinct stresses at {sic}% SiC")
        n, log_q = np.polyfit(np.log(stress / 50), np.log(rate), 1)
        radius = 50 + (sic - 10) * 2.5
        coupons.append((sic, np.interp(sic, vol[::-1], depth[::-1]), radius, len(stress),
                        min(stress), max(stress), n, np.exp(log_q) / 50**n,
                        np.exp(log_q), float(expansion(sic))))

    # SiC increases linearly from 10 to 30 vol%. Split at the 17% slope change;
    # Simpson integration is exact for r * alpha on each linear segment.
    integral = 0.0
    for a, b in ((50., 67.5), (67.5, 100.)):
        r = np.array([a, (a+b)/2, b])
        integral += (b-a) / 6 * np.dot([1, 4, 1], r * expansion(10 + (r-50) / 2.5))
    mean_alpha = 2 * integral / (100**2 - 50**2)
    opening = []
    for cold in (50., 100., 200.):
        shaft_radius = 50 + cold / 1000
        hot = cold + 1.3 * (300-20) * (shaft_radius * 24.7 - 50 * mean_alpha) / 1000
        for loss in (0.3, 0.5, 0.7):
            cooled = cold - loss * hot
            opening.append((cold, loss, hot, (1-loss)*hot, cooled, max(0., -cooled),
                            cold/hot, mean_alpha))
    return coupons, opening


def primary_history(fit, times, transitions):
    """Integrate the J2 law in sqrt(t); two RK4 substeps per saved interval."""
    root_tc = np.sqrt(transitions)[:, None, None]
    state = np.zeros((2, 3, fit.N))
    history = []

    def fields(trial):
        pressure, _, stress = fit.recover(trial)
        if not np.isfinite(pressure) or pressure <= 0 or not np.isfinite(stress).all():
            raise ArithmeticError("The closed-fit primary-creep calculation lost contact or finite stress.")
        return pressure, stress

    def derivative(clock, trial):
        _, stress = fields(trial)
        return 2 * (clock + root_tc) * fit.rate_from_stress(stress)

    previous = 0.
    for end in np.sqrt(times):
        step = (end - previous) / 2
        if step > 0:
            for start in (previous, previous + step):
                k1 = derivative(start, state)
                k2 = derivative(start + step/2, state + step*k1/2)
                k3 = derivative(start + step/2, state + step*k2/2)
                k4 = derivative(start + step, state + step*k3)
                state += step / 6 * (k1 + 2*k2 + 2*k3 + k4)
        pressure, stress = fields(state)
        history.append((pressure, np.max(solver.equivalent(stress))))
        previous = end
    return np.asarray(history).T


def primary_tables():
    early = [0, 1/3600, 10/3600, 1/60, 5/60, .25, .5, 1, 2, 4, 8, 12, 24]
    times = np.unique(np.r_[early, np.linspace(0, 8, 97), np.geomspace(1e-6, 1e6, 385),
                             solver.time_grid(144)])
    fit = solver.Fit(1, solver.DESIGNS[0], 160)
    curves = [primary_history(fit, times, tc)[0]
              for tc in ((0, 0), (.25, 0), (0, 1), (.25, 1))]
    f1 = np.column_stack((times, *curves))

    # ANL/NDMAS 900 °C Alloy 617 coupon fit at 45, 60 and 75 MPa (README).
    n, q60, tc = 4.991093036613796, .0035763432329748435, .012081981045445904
    times = np.unique(np.r_[early, np.geomspace(1/3600, 24, 110), np.linspace(0, 24, 97),
                             np.arange(1, 61)/60])
    with patch.multiple(solver, E0=149000., NU=.30, DELTA=.020, RADII=((25., 50.020), (50., 100.))):
        fit = solver.Fit(1, solver.DESIGNS[0], 160)
        for body in fit.bodies:
            body.n = n
            body.B.fill(q60 / 60**n)
        secondary, peak_secondary = primary_history(fit, times, (0., 0.))
        combined, peak_combined = primary_history(fit, times, (tc, tc))
    return f1, np.column_stack((times, secondary, combined, peak_secondary, peak_combined))


def calculate(database):
    """Commit all Section 5 tables as one transaction; never update the release file."""
    path = check_working_database(database)
    coupons, opening = material_tables()
    free, free_errors = esposito_case_d.integrate(80, 1)
    fixed, fixed_errors = esposito_case_d.integrate(80, 1, free_hub=False)
    np.testing.assert_array_equal(free[:, 0], fixed[:, 0])
    np.testing.assert_array_less(free_errors, [1e-10, 1e-4, 1e-13, 1e-10])
    np.testing.assert_array_less(fixed_errors[1:], [1e-4, 1e-13, 1e-10])
    fd = solver.run(4, solver.DESIGNS[2], N=80, steps=144, method="strong2")
    f1, alloy = primary_tables()
    laws = []
    for family, body in ((1,0), (1,1), (2,1), (3,1), (4,1)):
        material = solver.Body(body, 0., family, 80)
        n = np.broadcast_to(material.n, (80,))[[0, -1]]
        b = material.B[[0, -1]]
        laws.append(("All" if body == 0 else f"F{family}", ("shaft", "hub")[body],
                     float(n[0]), float(n[1]), *b, *(b * 50**n)))
    results = dict(coupon=coupons, opening=opening, esposito_d=zip(free[:, 0], free[:, 1], fixed[:, 1]),
                   creep_inputs=laws,
                   esposito_markers=((case, *point) for case, points in (("C", ESPOSITO_C), ("D", ESPOSITO_D))
                                     for point in points),
                   chen_markers=((component, *point) for component, points in (
                       ("radial", CHEN_RADIAL), ("hoop", CHEN_HOOP), ("axial", CHEN_AXIAL)) for point in points),
                   jahed=[(t, 50., 9.9e-56 * (50e6)**6.2 * np.sqrt(t)) for t in (1., 4.)],
                   fd_pressure=zip(fd["t"], fd["p"]),
                   fd_hoop=((body, r, s) for k, body in enumerate(("shaft", "hub"))
                            for r, s in zip(fd["r"][k], fd["stress"][-1, k, 1], strict=True)),
                   primary_f1=f1, alloy617=alloy)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for name, (fields, key) in TABLES.items():
            cols = fields.split()
            types = ["TEXT" if c in {"body","family","case_id","component"} else
                     "INTEGER" if c == "points" else "REAL" for c in cols]
            schema = ", ".join(f"{c} {t} NOT NULL" for c, t in zip(cols, types))
            db.execute(f"CREATE TABLE IF NOT EXISTS section5_{name} ({schema}, PRIMARY KEY ({key})) WITHOUT ROWID")
            db.execute(f"DELETE FROM section5_{name}")
            db.executemany(f"INSERT INTO section5_{name} VALUES ({','.join('?' for _ in cols)})", results[name])
        verify(db)


def verify(db):
    for name, inner, outer in db.execute("SELECT family,n_inner,n_outer FROM section5_creep_inputs ORDER BY family"):
        if not isinstance(inner, (int, float)) or not isinstance(outer, (int, float)):
            raise ValueError(f"Table 1 exponents for {name} must be numeric. Regenerate the Section 5 studies.")
        expected = {"All": (4,4), "F1": (4,4), "F2": (4,4), "F3": (5,5), "F4": (4,5)}[name]
        np.testing.assert_allclose((inner, outer), expected, rtol=1e-14, atol=0)
    for name, count in (("creep_inputs", 5), ("esposito_markers", 31), ("chen_markers", 87), ("jahed", 2),
                        ("coupon", 3), ("opening", 9), ("fd_pressure", 145), ("fd_hoop", 160), ("esposito_d", 5801)):
        if db.execute(f"SELECT count(*) FROM section5_{name}").fetchone()[0] != count:
            raise ValueError(f"Incomplete Section 5 table: {name}")
    for case, points in (("C", ESPOSITO_C), ("D", ESPOSITO_D)):
        stored = db.execute("SELECT time_h,pressure_MPa FROM section5_esposito_markers "
                            "WHERE case_id=? ORDER BY time_h", (case,)).fetchall()
        np.testing.assert_array_equal(stored, points, err_msg=f"Esposito case {case} markers")
    coupon = np.array(db.execute("SELECT depth_mm,n,q50_per_h,alpha_micro_per_K FROM section5_coupon "
                                 "ORDER BY sic_vol_pct").fetchall())
    for column, expected, tol in zip(coupon.T, ([4.3,2.7,1.4], [10.29,9.55,8.60],
                                      [.0197,.00528,.000285], [20.76,17.78,17.03]),
                                      (.05,.005,[.00005,.000005,.0000005],.00501)):
        if not np.all(np.abs(column - expected) <= tol):
            raise ValueError(f"Section 5 coupon fit differs from the printed values: {column}")
    opening = np.array(db.execute("SELECT hot_end_um,cooled_um FROM section5_opening "
                                  "ORDER BY assembly_um,loss_fraction").fetchall())
    np.testing.assert_allclose(opening, [[120.9,-1.8],[86.4,-36.4],[51.8,-70.9],
        [156.2,33.1],[111.6,-11.6],[66.9,-56.2],[226.8,102.8],[162,38],[97.2,-26.8]], atol=.05001, rtol=0)
    for table, cols, time, values, tol in (
            ("esposito_d", "free_hub_MPa,both_fixed_MPa", 10000, [9.73, 10.60], .005),
            ("alloy617", "secondary_MPa,combined_MPa", 1, [15.414, 15.028], .0005),
            ("fd_pressure", "pressure_MPa", 1e6, [16.8007], .00005)):
        row = db.execute(f"SELECT {cols} FROM section5_{table} WHERE time_h=?", (time,)).fetchone()
        np.testing.assert_allclose(row, values, atol=tol, rtol=0)
    base, *primary = db.execute("SELECT secondary_MPa,shaft_primary_MPa,hub_primary_MPa,both_primary_MPa "
                                "FROM section5_primary_f1 WHERE time_h=1").fetchone()
    np.testing.assert_allclose((base - np.array(primary))*1e6, [7.2,47.8,55.1], atol=.05, rtol=0)
