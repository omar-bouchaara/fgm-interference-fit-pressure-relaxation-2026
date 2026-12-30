"""Table 2 and its checks. All stress and pressure inputs use MPa."""
from unittest.mock import patch

import numpy as np

import benchmark_esposito as es
import benchmark_nejad as nejad
import benchmark_you as you
import esposito_case_d as case_d
from results_db import _reference_arrays


FIELDS = {
    "a": ("first_marker_MPa", "last_marker_MPa", "peak_absolute_gap_MPa"),
    "b": ("bore_hoop_MPa", "outer_hoop_MPa"),
    "c": ("radial_MPa", "hoop_MPa", "axial_MPa"),
    "d": ("strain_1h", "strain_4h"),
}
NUMERIC = sum(FIELDS.values(), ())


def table_row(panel, source, model, values, printed):
    """Keep full precision in the CSV, checking rounding at the table's resolution."""
    spec = {"a": ".2f", "b": ".3f", "c": ".2f", "d": ".4e"}[panel]
    entries = dict(zip(FIELDS[panel], values, strict=True))
    rendered = " ".join(format(v, spec) if v is not None else "-" for v in values)
    if rendered != printed:
        raise ValueError(f"{source}, {model}: got {rendered}, expected {printed}")
    return (panel, source, model, *(entries.get(field) for field in NUMERIC))


def interpolate(x, y, samples):
    if not np.all(np.diff(x) > 0) or np.min(samples) < x[0] or np.max(samples) > x[-1]:
        raise ValueError("Expected increasing coordinates spanning every comparison point")
    return np.interp(samples, x, y)


def check_stages(case, model, trials, history):
    """The final output state is a field recovery, with no subsequent step."""
    p = np.asarray(trials)
    if p.size != 4 * (len(history) - 1) or not np.isfinite(p).all() or p.min() <= 0:
        raise ValueError(f"Missing or invalid RK4 pressures for {case}, {model}")
    np.testing.assert_allclose(p[::4], history[:-1], atol=1e-9, rtol=0)
    i = int(p.argmin())
    return case, model, len(history) - 1, p.size, p[i], i // 4 + 1, i % 4 + 1


def pressure_rows(c, d, ct, cp, dt, dp, diagnostics):
    """Use marker times for the endpoint columns and every point for the peak."""
    rows, stages = [], []

    def sample(case, model, time, pressure, printed):
        t, p = (ct, cp) if case == "C" else (dt, dp)
        result = interpolate(time, pressure, t)
        gap = result - p
        if case == "D" and model == "Zero axial resultant" and np.any(gap <= 0):
            raise ValueError("Case D interior pressure must exceed every digitized FE mean")
        rows.append(table_row("a", "Esposito " + case, model,
                              (result[0], result[-1], np.max(abs(gap))), printed))

    time = c["time_h"]
    np.testing.assert_allclose(time, es.make_times(), rtol=0, atol=1e-9)
    rows.append(table_row("a", "Esposito C", "Published FE", (cp[0], cp[-1], None), "47.71 18.52 -"))
    for criterion, key, expected in (("von Mises", "green_von_mises_MPa", "48.09 18.79 0.38"),
                                     ("Tresca", "green_tresca_MPa", "46.37 17.38 2.27")):
        trials = []
        history = es.integrate_mixed_axial(40, time, criterion, trial_pressures=trials)
        np.testing.assert_allclose(history, c[key], rtol=0, atol=1e-9)
        stages.append(check_stages("C", criterion, trials, c[key]))
        sample("C", criterion, time, c[key], expected)
    sample("C", "Published reduction", time, c["analytical_MPa"], "47.20 17.79 1.36")
    diagnostics.extend([
        ("Esposito C", "Initial pressure, Lame compliance", c["green_von_mises_MPa"][0], "MPa"),
        ("Esposito C", "Initial pressure, published reduction", c["analytical_MPa"][0], "MPa"),
        ("Esposito C", "First resolved marker", ct[0], "h"),
        ("Esposito C", "Last resolved marker", ct[-1], "h")])

    time, free, fixed = d
    np.testing.assert_array_equal(time, case_d.time_grid(1))
    np.testing.assert_array_equal([es.B, es.C, es.E, es.NU, es.COEFFICIENT, es.DELTA],
                                  [case_d.B, case_d.C, case_d.YOUNG, case_d.NU, case_d.NORTON_A, case_d.DELTA])
    rows.append(table_row("a", "Esposito D", "Published FE mean", (dp[0], dp[-1], None), "56.58 9.27 -"))
    trials = []
    with patch.object(es, "EXPONENT", case_d.NORTON_N):
        plane = es.integrate_mixed_axial(80, time, "von Mises", trial_pressures=trials)
    stages.append(check_stages("D", "Plane stress", trials, plane))
    sample("D", "Plane stress", time, plane, "59.24 9.72 3.18")
    for is_free, ref, model, expected in ((True, free, "Zero axial resultant", "59.24 9.73 3.18"),
                                          (False, fixed, "Both restrained", "62.27 10.60 5.69")):
        trials = []
        data, _ = case_d.integrate(80, 1, free_hub=is_free, trial_pressures=trials)
        np.testing.assert_allclose(data[:, 1], ref, atol=1e-9, rtol=0)
        stages.append(check_stages("D", model, trials, ref))
        sample("D", model, time, ref, expected)
    if sum(row[3] for row in stages) != 82_000:
        raise ValueError("Unexpected number of RK4 trials across the five Green histories")
    reduction = 100 * (fixed - free) / fixed
    diagnostics.extend([
        ("Esposito D", "Plane stress vs zero resultant, maximum absolute difference", max(abs(plane-free)), "MPa"),
        ("Esposito D", "Pressure reduction on releasing hub, assembly", reduction[0], "%"),
        ("Esposito D", "Pressure reduction on releasing hub, 10000 h", reduction[-1], "%")])
    return rows, stages


def stationary_rows(base, diagnostics):
    rows = []

    def hoop(source, model, stress, expected):
        rows.append(table_row("b", source, model, stress[1, [0, -1]], expected))

    def graded(source, stationary, green, error, tolerance):
        a = _reference_arrays(base, f"evidence/literature/{source.lower()}.npz")
        hoop(source, "Stationary", a["analytical_MPa"], stationary)
        hoop(source, "Green graded", a["green_MPa"], green)
        peak = 1000 * np.max(abs(a["green_MPa"] - a["analytical_MPa"]))
        np.testing.assert_allclose(peak, error, atol=tolerance, rtol=0)
        diagnostics.append((source, "Maximum stationary stress difference at 40 nodes", peak, "kPa"))
        return a["green_MPa"]

    reference = graded("You", "162.289 422.289", "162.291 422.292", 2.53, .005)
    graded_run = you.calculate(40)
    np.testing.assert_allclose(graded_run["stress"], reference, atol=1e-8, rtol=0)
    # T_SCALE remains the graded calculation's scale. Both variants use the same duration.
    mean = you.B_INNER * (1 + (you.RO / you.RI)**you.B1) / 2
    with patch.multiple(you, B1=0., B_INNER=mean):
        uniform = you.calculate(40)
    np.testing.assert_equal(uniform["time_h"], graded_run["time_h"])
    hoop("You", "Uniform B, endpoint mean", uniform["stress"], "211.868 371.868")
    diagnostics.append(("You", "Duration", uniform["time_h"], "h"))
    for profile, result in (("graded", graded_run), ("uniform", uniform)):
        diagnostics.append(("You", f"Bore radial creep strain, {profile} B", result["bore_radial_creep_strain"], "1"))

    graded("Nejad", "96.904 88.112", "96.905 88.112", .306, .0005)
    for alpha, b1, model, expected in ((0., nejad.B1, "Uniform density", "102.916 93.021"),
                                       (nejad.ALPHA, 0., "Uniform B, bore value", "87.858 96.341")):
        with patch.multiple(nejad, ALPHA=alpha, B1=b1, BETA=-(b1+2)/nejad.NORTON_N):
            _, stress, _, _ = nejad.integrate(40)
        hoop("Nejad", model, stress, expected)
    return rows


def chen_rows(base, studies, diagnostics, output, write):
    """Use one radius for Table 2c, retaining each component's own grid for Table S5."""
    a = _reference_arrays(base, "evidence/literature/chen.npz")
    x = a["radius_mm"]
    markers = {}
    for component in ("radial", "hoop", "axial"):
        pairs = studies.execute("SELECT radius_mm,fe_stress_MPa FROM section5_chen_markers "
                                "WHERE component=? ORDER BY radius_mm", (component,)).fetchall()
        if len(pairs) != 29:
            raise ValueError(f"Incomplete Chen marker grid for {component}")
        markers[component] = np.asarray(pairs).T
    r, axial = markers["axial"]
    delta = interpolate(x, a["stress_E220000_MPa"][2], r) - axial
    radius = r[np.argmax(abs(delta))]
    diagnostics.extend([("Chen", "Peak axial discrepancy radius, millimetre convention", radius, "mm"),
                        ("Chen", "Maximum axial discrepancy, millimetre convention", max(abs(delta)), "MPa")])
    np.testing.assert_allclose(max(abs(delta)), 9.133, atol=.0005, rtol=0)
    fe = [interpolate(grid, stress, radius) for grid, stress in markers.values()]
    rows = [table_row("c", "Chen", "Published FE", fe, "-0.99 58.39 18.36")]
    errors = []
    for modulus, model, expected in ((220, "Metres, 0.22 GPa", "-0.83 47.88 14.13"),
                                      (22000, "Normalized radius, 22 GPa", "-0.92 53.04 17.10"),
                                      (220000, "Millimetres, 220 GPa", "-1.03 59.03 27.49")):
        profile = a[f"stress_E{modulus}_MPa"]
        result = [interpolate(x, curve, radius) for curve in profile]
        rows.append(table_row("c", "Chen", model, result, expected))
        for (component, (grid, stress)), curve in zip(markers.items(), profile, strict=True):
            errors.append((modulus, component, max(abs(interpolate(x, curve, grid) - stress))))
    write(output/"chen-comparison.csv", ("bore_modulus_MPa", "component", "max_difference_MPa"), errors)
    return rows


def jahed_rows(studies):
    t, stress, saved = np.asarray(studies.execute(
        "SELECT time_h,stress_MPa,primary_strain FROM section5_jahed ORDER BY time_h").fetchall()).T
    np.testing.assert_array_equal(t, [1., 4.])
    np.testing.assert_array_equal(stress, [50., 50.])
    q = .5
    a = 9.9e-56 * 1e6**6.2  # stress is in MPa
    accumulated = a * stress**6.2 * t**q
    np.testing.assert_allclose(accumulated, saved, rtol=0, atol=1e-21)
    integral = stress**6.2 * t**q / q  # Integrate sigma^6.2 * t^(q-1) from zero.
    expected = "5.3610e-08 1.0722e-07"
    return [
        table_row("d", "Jahed", "Eq. (3)", accumulated, expected),
        table_row("d", "Jahed", "Integrated derivative, q A_p", q * a * integral, expected),
        table_row("d", "Jahed", "Integral of printed Eq. (36), A_p / q", a / q * integral, "2.1444e-07 4.2888e-07"),
    ]


def export(base, studies, c, d, ct, cp, dt, dp, output, write):
    diagnostics = []
    rows, stages = pressure_rows(c, d, ct, cp, dt, dp, diagnostics)
    rows.extend(stationary_rows(base, diagnostics))
    rows.extend(chen_rows(base, studies, diagnostics, output, write))
    rows.extend(jahed_rows(studies))
    if len(rows) != 22:
        raise ValueError("Expected all 22 rows of Table 2")
    write(output/"table2-literature.csv", ("panel", "source", "model", *NUMERIC), rows)
    write(output/"table2-diagnostics.csv", ("source", "observable", "value", "unit"), diagnostics)
    write(output/"esposito-rk4.csv", ("case_id", "model", "steps", "trials", "minimum_MPa",
                                      "minimum_step", "minimum_stage"), stages)
