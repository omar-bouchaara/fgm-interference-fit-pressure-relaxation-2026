"""Recompute paired creep comparisons, Ritz verification and thermal checks."""

import argparse
import csv
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch
import warnings

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import ritz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
import creep_solver as cs
import graded_hub as gh

GRIDS = ((80, 24), (120, 48))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(dest, name, rows):
    with (dest / (name + ".csv")).open("x", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stored(f, j):
    file = ROOT / "histories" / f"F{f}_D{j}.csv"
    data = np.loadtxt(file, delimiter=",", skiprows=1)
    require(data.shape == (145, 2) and np.isfinite(data).all(), file.name)
    np.testing.assert_allclose(data[:, 0], np.r_[0., 10.**(np.arange(1, 145)/24)],
                               atol=0, rtol=1e-14)
    require(data[:, 1].min() > 0, "Nonpositive stored pressure")
    return data.T


def ritz_checks(dest):
    records, pressures = [], []
    for f in range(1, 5):
        for j in range(5):
            case = f"F{f}_D{j}"
            times, green = stored(f, j)
            result = ritz.solve(f, j, times)
            p = result.pop("p")
            require(np.all(p > 0), case)
            errors = abs(p-green)
            records.append(dict(case=case, max_abs_MPa=errors.max(),
                                peak_h=times[errors.argmax()],
                                max_rel_pct=100*(errors/green).max(), **result))
            pressures.extend(dict(case=case, time_h=t, green_MPa=g, ritz_MPa=v)
                             for t, g, v in zip(times, green, p))
            if (f, j) == (3, 3):
                fine = ritz.solve(f, j, times, 28, 60, 2e-11)["p"]
                shift = abs(p-fine).max()
                require(shift < 1.6e-7, "Ritz refinement")
                print(f"F3/D3 Ritz refinement shift {shift:.8g} MPa", flush=True)
    peak = max(records, key=lambda row: row["max_abs_MPa"])
    relative = max(row["max_rel_pct"] for row in records)
    energy = max(row["energy_residual"] for row in records)
    require(len(pressures) == 2900 and peak["case"] == "F3_D3", "Principal cases")
    np.testing.assert_allclose([peak["max_abs_MPa"], relative],
                               [0.00046296648, 0.0019632312], rtol=1e-5, atol=1e-10)
    require(energy < 1e-9 and max(row["jump_residual_mm"] for row in records) < 1e-12
            and max(row["loss_residual_MPa"] for row in records) < 1e-10,
            "Ritz balance residuals")
    print(f"Ritz over 2900 samples, maxima {peak['max_abs_MPa']:.8g} MPa"
          f" ({peak['case']} at {peak['peak_h']:.6g} h), {relative:.8g}%,"
          f" normalized energy residual {energy:.5g}", flush=True)
    write(dest, "ritz-diagnostics", records)
    write(dest, "ritz-pressures", pressures)


def thermal_checks(dest):
    # Uniform elastic properties within each wall. The hub CTE profile is
    # piecewise linear with SiC volume fraction, which varies linearly in r.
    nu, delta_t = .30, 280.
    shaft = 24.7  # microstrain/K

    def alpha(radius):
        v = 10 + (radius - 50) * .4
        if v <= 17:
            return shaft + (18.0 - shaft) * v / 17.
        return 18.0 + (17.4 - 18.0) * (v - 17.) / 8.

    def integral(lo, hi):
        # Exact Simpson rule on each quadratic piece of r*alpha(r).
        mid = (lo + hi) / 2
        return (hi - lo) * (lo*alpha(lo) + 4*mid*alpha(mid) + hi*alpha(hi)) / 6.

    hub = 2 * (integral(50, 67.5) + integral(67.5, 100)) / (100**2 - 50**2)
    rows = []
    for ends, gs, ghub in (("restrained", 1+nu, 1+nu), ("free_hub", 1+nu, 1.),
                           ("independently_free", 1., 1.)):
        for delta in (50, 100, 200):
            b = 50. + delta / 1000
            hot = delta + delta_t * 1e-3 * (gs*b*shaft - ghub*50*hub)
            rows.append(dict(ends=ends, cold_um=delta, mean_hub_CTE_micro_per_K=hub,
                             hot_um=hot, critical_pct=100*delta/hot,
                             cooled_30_um=delta-.30*hot, cooled_50_um=delta-.50*hot,
                             cooled_70_um=delta-.70*hot))
    np.testing.assert_allclose([r["critical_pct"] for r in rows[:3]],
                               [28.95, 44.81, 61.72], atol=.005, rtol=0)
    np.testing.assert_allclose([r["cooled_50_um"] for r in rows if r["cold_um"] == 100],
                               [-11.58, -49.34, 2.63], atol=.005, rtol=0)
    # Minimize equivalent stress / E over compressive hoop stress magnitudes.
    # Zero radial traction, full axial restraint, before the creep hold.
    h = 1e-6 * shaft * delta_t
    minimum = h * math.sqrt(3 / (4*(1-nu+nu**2)))
    p = h * (1-2*nu) / (2*(1-nu+nu**2))
    normal = np.array([0., -p, -nu*p-h])
    np.testing.assert_allclose(minimum, math.sqrt(1.5)*np.linalg.norm(normal-normal.mean()))
    require(abs(minimum - .00673864) < 5e-9, "Elastic bore condition")
    print(f"Thermal check, mean hub CTE {hub:.8f} microstrain/K,"
          f" necessary yield/modulus ratio {minimum:.9f}", flush=True)
    write(dest, "thermal", rows)


def run(f, j, n, div, endpoints=False):
    result = cs.run(f, cs.DESIGNS[j], N=n, steps=6*div, p_c_warn=1e-10,
                    samples=2 if endpoints else None)
    require(result["max_compat"] < 1e-9 and result["max_traction"] < 1e-7
            and result["min_pressure"] > 0, f"F{f} D{j} recovery")
    return result


def matched(f, j, n, div, pivot, shape):
    # Preserve the complete shaft and the exponent-four control's hub rate
    # profile at the specified matching stress. Only the hub law changes.
    class MatchedBody(cs.Body):
        def __post_init__(self):
            super().__post_init__()
            if self.k == 1:
                require(self.n == 4 and f in (1, 2), "Control exponent")
                common = self.B * pivot**self.n
                rho = np.log(self.r / self.ri) / np.log(self.ro / self.ri)
                self.n = 5.0 if shape == "constant_5" else 4.0*np.exp(np.log(1.25)*rho)
                self.B = common / pivot**self.n
                np.testing.assert_allclose(self.B * pivot**self.n, common, atol=0, rtol=1e-14)

    with patch.object(cs, "Body", MatchedBody):
        return run(f, j, n, div, endpoints=True)["p"][-1]


def losses(f, j, result):
    # Remove the elastic displacement driven by the current pressure. Also
    # recover each traction-free creep displacement directly at the endpoint.
    n = result["N"]
    fit = cs.Fit(f, cs.DESIGNS[j], n)
    p = result["p"]
    parts = []
    for k, body in enumerate(fit.bodies):
        edge, sign = (-1, -1) if k == 0 else (0, 1)
        free = result["u"][:, k, edge] - p * body.unit_u[edge]
        direct = body.auxiliary(result["creep"][-1, k])[0][edge]
        require(abs(direct-free[-1]) < 2e-14, "Free displacement mismatch")
        parts.append(sign * free / fit.Kel)
    residual = np.max(abs(p[0] - p - sum(parts)))
    require(residual < 1e-10, "Pressure-loss identity")
    return dict(family=f, design=j, nodes=n, div=result["steps"]//6, p0_MPa=p[0],
                shaft_loss_MPa=parts[0][-1], hub_loss_MPa=parts[1][-1],
                final_MPa=p[-1], loss_residual_MPa=residual)


def hub_controls(n, div):
    # Lamé compliances under total plane strain. Kh * Eh = factor.
    (a, b), (c, d) = cs.RADII
    nu = cs.NU
    ks = b*(1+nu)*((1-2*nu)*b*b+a*a)/(cs.E0*(b*b-a*a))
    factor = c*(1+nu)*(d*d+(1-2*nu)*c*c)/(d*d-c*c)
    graded = gh.run_case(gh.HUB_BETA, n, div)["p"]
    matched_e = factor / (cs.DELTA/graded[0] - ks)
    rows = []
    for name, modulus in (("graded", None), ("bore", gh.HUB_INNER_MPA),
                          ("equal_preload", matched_e)):
        p = graded
        if modulus:
            with patch.object(gh, "HUB_INNER_MPA", modulus):
                p = gh.run_case(0, n, div)["p"]
            require(abs(p[0]-cs.DELTA/(ks+factor/modulus)) < 1e-10, "Elastic pressure")
        rows.append(dict(nodes=n, div=div, control=name,
                         uniform_GPa=modulus/1000 if modulus else "",
                         p0_MPa=p[0], final_MPa=p[-1], retention_pct=100*p[-1]/p[0],
                         graded_minus_control_MPa=graded[-1]-p[-1]))
    require(abs(rows[-1]["p0_MPa"]-graded[0]) < 1e-10, "Matched preload")
    np.testing.assert_allclose([matched_e/1000, graded[0], graded[-1],
                                rows[1]["final_MPa"], rows[2]["final_MPa"]],
                               [89.012, 14.934, 14.040, 13.145, 13.911], atol=.0005, rtol=0)
    return rows


def green_checks(dest):
    parts, cross, hub, matched_rows, ranges = [], [], [], [], []
    for n, div in GRIDS:
        principal = {}
        for f in range(1, 5):
            for j in range(5):
                record = run(f, j, n, div)
                if n == 80:
                    times, reference = stored(f, j)
                    np.testing.assert_allclose(record["t"], times, rtol=1e-14, atol=0)
                    np.testing.assert_allclose(record["p"], reference, rtol=1e-12, atol=1e-11)
                parts.append(losses(f, j, record))
                principal[f, j] = record["p"]
        gap = principal[4, 4] - principal[4, 2]
        ids = np.flatnonzero(gap[1:]*gap[:-1] <= 0)
        require(ids.size == 1 and gap[0] > 0 and gap[-1] < 0, "F4 crossing")
        idx = ids[0]
        times = record["t"]
        cross.append(dict(nodes=n, div=div, left_h=times[idx], right_h=times[idx+1],
                          left_gap_MPa=gap[idx], right_gap_MPa=gap[idx+1],
                          final_gap_MPa=gap[-1]))
        if n == 80:
            np.testing.assert_allclose(times[idx:idx+2], [681292., 749894.], atol=.5, rtol=0)
        pair = [v for v in parts if v["nodes"] == n and v["family"] == 4
                and v["design"] in (2, 4)]
        diff = [pair[1][key]-pair[0][key] for key in
                ("p0_MPa", "shaft_loss_MPa", "hub_loss_MPa", "final_MPa")]
        np.testing.assert_allclose(diff, [18.646, -1.333, 20.409, -.431], atol=.0005, rtol=0)
        hub.extend(hub_controls(n, div))
        print(f"Green {n}/{div}, D4 minus D2 {gap[-1]:.8g} MPa,"
              f" graded minus preload control {hub[-1]['graded_minus_control_MPa']:.8g} MPa",
              flush=True)
        for pivot, positive, bounds in [(25., 0, (-1.6494, -.0114)),
                                        (35., 10, (-.2602, .2894)),
                                        (50., 20, (.0097, 1.3005))]:
            differences = []
            for f in (1, 2):
                for j in range(5):
                    control = principal[f, j][-1]
                    for shape in ("constant_5", "graded_4_to_5"):
                        final = matched(f, j, n, div, pivot, shape)
                        delta = final - control
                        differences.append(delta)
                        matched_rows.append(dict(family=f, design=j, alternative=shape,
                                                 nodes=n, div=div, match_MPa=pivot,
                                                 control_final_MPa=control,
                                                 alternative_final_MPa=final, delta_MPa=delta))
            count = sum(x > 0 for x in differences)
            limits = min(differences), max(differences)
            require(count == positive and min(abs(x) for x in differences) > .0005,
                    "Matching signs")
            np.testing.assert_allclose(limits, bounds, atol=.00005, rtol=0)
            ranges.append(dict(nodes=n, div=div, match_MPa=pivot, positive=count,
                               min_MPa=limits[0], max_MPa=limits[1]))
            print(f"{pivot:g} MPa, {count}/20 positive, range {limits[0]:+.6f}"
                  f" to {limits[1]:+.6f} MPa", flush=True)
    delta = np.array([v["delta_MPa"] for v in matched_rows]).reshape(2, 3, 20)
    require(np.all(delta[0]*delta[1] > 0) and np.max(abs(delta[0]-delta[1])) < .000048,
            "Refinement check")
    for name, rows in [("loss", parts), ("crossing", cross), ("hub", hub),
                       ("matching", matched_rows), ("ranges", ranges)]:
        write(dest, name, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new output directory")
    parser.add_argument("--group", choices=["all", "green", "ritz", "thermal"],
                        default="all", help="limit the calculation to one group")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    warnings.simplefilter("error", RuntimeWarning)
    for group, solve in (("thermal", thermal_checks), ("ritz", ritz_checks),
                         ("green", green_checks)):
        if args.group in (group, "all"):
            solve(dest)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
