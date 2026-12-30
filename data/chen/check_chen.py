"""Check the Chen et al. (2007) graded-cylinder discrepancy without a solver license.

The reference run enforces total plane strain throughout. A deliberately
inconsistent diagnostic sets only the modulus multiplying the local axial
creep strain rate to 22 GPa. This sensitivity test violates total plane
strain for the stated graded material. The original implementation is unknown.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSV = HERE / "markers.csv"
NU, B, N, E0 = 0.3, 1e-12, 3.75, 22_000.0  # MPa, mm, h
PANELS = (2, 3, 4, 7, 9)


def markers():
    """Read radius or time and the corresponding stress in MPa for each reference panel."""
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != "192da8fd32b50ecce360e4a67d2f766203be9cd99eff383a7355880e5852c849":
        raise ValueError("Marker checksum mismatch")
    with CSV.open(encoding="utf8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != 143:
        raise ValueError("Expected 87 source points and 56 additional checks")
    data = {}
    for fig, count in zip(PANELS, (29, 29, 29, 31, 25), strict=True):
        group = [row for row in rows if int(row["figure"]) == fig]
        unit = "h" if fig == 9 else "mm"
        values = np.array([(float(row["x"]), float(row["stress_MPa"])) for row in group])
        if (len(group) != count or any(row["x_unit"] != unit for row in group)
                or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0)):
            raise ValueError(f"Unexpected points on Fig. {fig}")
        data[fig] = values
    return data


def stresses(nodes, diagnostic, external, times, tol):
    """Solve Eqs. (17), (20), (24) at fixed tractions with phi = 1."""
    from scipy.integrate import solve_ivp
    from scipy.linalg import solve_banded
    r = np.linspace(10., 20., nodes)
    h = r[1] - r[0]
    modulus = E0 * r        # numerical r in mm, i.e. E0 * (r / 1 mm)
    axial_modulus = E0 if diagnostic else modulus
    # Exact initial elastic stresses, Eqs. (13)-(15).
    roots = np.roots([1., 1., -(1.-2.*NU)/(1.-NU)])
    basis = (r[None, :] / 10.) ** roots[:, None]
    boundaries = (0., -50.) if external else (-50., 0.)
    a = np.linalg.solve(basis[:, [0, -1]].T, boundaries)
    sr = a @ basis
    sh = (a*(1.+roots)) @ basis
    initial = np.stack((sr, sh, NU*(sr+sh)))
    # Interior equation for the radial stress rate, zero rate at both boundaries.
    ri = r[1:-1]
    ab = np.zeros((3, nodes - 2))
    ab[0, 1:] = 1./h**2 + 1./(h*ri[:-1])
    ab[1] = -2./h**2 - (1.-2.*NU)/((1.-NU)*ri**2)
    ab[2, :-1] = 1./h**2 - 1./(h*ri[1:])

    def rhs(t, flat):
        stress = flat.reshape(3, nodes)
        dev = stress - stress.mean(axis=0)
        vm = np.sqrt(1.5 * (dev**2).sum(axis=0))
        cr, ch, cz = 1.5 * B * vm**(N - 1.) * dev
        source = np.gradient(ch + NU*cz, h, edge_order=2) + (ch-cr)/r
        forcing = -modulus*source/((1.-NU**2)*r)
        drv = np.zeros(nodes)
        drv[1:-1] = solve_banded((1, 1), ab, forcing[1:-1], check_finite=False)
        hoop = drv + r * np.gradient(drv, h, edge_order=2)
        # This is the only place where the diagnostic differs.
        axial = NU*(drv+hoop) - axial_modulus*cz
        return np.stack((drv, hoop, axial)).ravel()

    response = solve_ivp(rhs, (0., 100.), initial.ravel(), t_eval=times,
                         method="DOP853", rtol=tol, atol=tol*.01)
    if not response.success:
        raise RuntimeError(response.message)
    fields = response.y.T.reshape(-1, 3, nodes)
    np.testing.assert_allclose(fields[-1, 0, [0,-1]], boundaries, atol=1.e-9, rtol=0)
    if not np.isfinite(fields).all():
        raise ArithmeticError("Nonfinite stresses")
    # Reconstruct total axial strain under the stated graded constitutive law.
    sr, sh, sz = fields[-1]
    strain = (sz - NU*(sr+sh)) * (1./modulus - 1./axial_modulus)
    return r, fields, np.max(np.abs(strain))


def run(nodes, diagnostic, data, tol):
    times = np.r_[data[9][:, 0], 100.]
    r, internal, ei = stresses(nodes, diagnostic, False, times, tol)
    _, external, eo = stresses(nodes, diagnostic, True, [100.], tol)
    estimates = {fig: np.interp(data[fig][:, 0], r, internal[-1, fig-2]) for fig in (2, 3, 4)}
    estimates[7] = np.interp(data[7][:, 0], r, external[-1, 2])
    estimates[9] = internal[:-1, 2, 0]
    return estimates, ei, eo


def metrics(estimated, data):
    diffs = [estimated[fig] - data[fig][:, 1] for fig in PANELS]
    return [np.max(np.abs(d)) for d in diffs], [np.sqrt(np.mean(d**2)) for d in diffs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markers-only", action="store_true", help="Check the stored stress values without SciPy")
    args = parser.parse_args()
    data = markers()
    if args.markers_only:
        print("All 143 reference values passed the checks.")
        return
    print("Maximum absolute discrepancies from digitized markers (MPa)")
    print("nodes   axial coefficient    Fig2      Fig3      Fig4      Fig7      Fig9")
    for nodes in (40, 80, 161, 321):
        for diag in (False, True):
            predicted, ei, eo = run(nodes, diag, data, 1.e-9)
            maxerr, rms = metrics(predicted, data)
            label = "E0 diagnostic" if diag else "E(r) original"
            print(f"{nodes:5d}   {label:17s}" + "".join(f"{u:10.5f}" for u in maxerr))
            if nodes == 321:
                expected = ([.14930, .11211, .02829, .04730, .22310] if diag else
                            [.12672, .67248, 9.13462, 25.38942, 2.12078])
                np.testing.assert_allclose(maxerr, expected, atol=1.e-5, rtol=0)
                peaks = [5.05980e-5, 2.27755e-4] if diag else [0., 0.]
                np.testing.assert_allclose([ei, eo], peaks, atol=1.e-12, rtol=1.e-5)
                print("  RMS (MPa)              " + "".join(f"{u:10.5f}" for u in rms))
                print(f"  max reconstructed |axial strain| at 100 h: {ei:.6e} internal, {eo:.6e} external")
                more, _, _ = run(nodes, diag, data, 1.e-11)
                delta = max(np.max(abs(more[f]-predicted[f])) for f in PANELS)
                print(f"  max shift on tightening time tolerance: {delta:.2e} MPa")
                if delta > 1.e-5:
                    raise ArithmeticError("Recheck time convergence")
                print(f"  Fig. 4 final interior point: {predicted[4][-1]:.5f} vs {data[4][-1,1]:.5f} MPa")
                print(f"  Fig. 7 endpoints: {predicted[7][0]:.5f}, {predicted[7][-1]:.5f} MPa")
    print("E0 diagnostic breaks graded plane strain. Its agreement cannot establish the authors' code.")


if __name__ == "__main__":
    main()
