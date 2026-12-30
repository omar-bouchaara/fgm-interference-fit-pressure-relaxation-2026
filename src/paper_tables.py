"""Calculate the elastic design map, selected-grid errors and cylinder benchmarks."""
import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.interpolate import CubicSpline
import creep_solver as solver
import cylinder_mechanics
import benchmark_esposito
from creep_studies import columns
from results_db import MAPDL_CONTACT_METHOD, _reference_arrays, _run_arrays, _snapshot, save_reference
from mapdl_refinement import check_reference_contact


def relative_norm(delta, reference):
    return 100*np.linalg.norm(delta)/np.linalg.norm(reference)


def weighted_norm(delta, reference, times):
    axes = tuple(range(1, delta.ndim))
    return 100*np.sqrt(np.trapezoid(np.sum(delta**2,axis=axes),times) /
                       np.trapezoid(np.sum(reference**2,axis=axes),times))


def numerical_checks(database):
    rows = []
    for n in (80,160,320):
        peak = 0.
        for family, design in ((1,0),(4,4)):
            run = solver.run(family, solver.DESIGNS[design], N=n)
            for b, r in enumerate(run["r"]):
                radial, hoop, _ = run["stress"][:,b].transpose(1,0,2)
                residual = CubicSpline(r,radial,axis=-1)(r,1) + (radial-hoop)/r
                peak = max(peak,np.max(np.abs(residual[:,1:-1])))
        rows.append(dict(nodes=n, max_interior_residual_MPa_per_mm=peak))
    save_reference(database,"evidence/spatial-residuals.npz",columns(rows))
    rows = []
    for family in range(1,5):
        hub = solver.Fit(family,solver.DESIGNS[0],80).bodies[1]
        values = hub.B * 50.**hub.n
        rows.append(dict(family=family, hub_inner_rate_per_h=values[0], hub_outer_rate_per_h=values[-1]))
    save_reference(database,"evidence/material-rates.npz",columns(rows))
    rows = []
    with _snapshot(database) as db:
        configurations = set()
        for run_id, family, design, name, nodes, steps, sub in db.execute("""SELECT run_id,family,design,
                configuration,nodes_per_body,steps,substeps FROM solver_runs
                WHERE solver='MAPDL' AND method=? ORDER BY run_id""", (MAPDL_CONTACT_METHOD,)):
            if name in configurations:
                raise ValueError(f"Multiple normal-Lagrange MAPDL runs for {name} in the report database.")
            configurations.add(name)
            fe = _run_arrays(db,run_id)
            green = solver.run(family,solver.DESIGNS[design],N=nodes,steps=steps)
            fd = solver.run(family,solver.DESIGNS[design],N=nodes,steps=steps,method="strong2")
            for method, result in (("MAPDL",fe),("FD",fd)):
                dp, ds = result["p"]-green["p"], result["stress"]-green["stress"]
                rows.append(dict(configuration=name,nodes=nodes,steps=steps,substeps=sub,solver=method,
                    final_pressure_MPa=result["p"][-1],pressure_max_pct=100*np.max(np.abs(dp)/np.abs(green["p"])),
                    pressure_sample_norm_pct=relative_norm(dp,green["p"]),
                    pressure_time_norm_pct=weighted_norm(dp,green["p"],green["t"]),
                    stress_sample_norm_pct=relative_norm(ds,green["stress"]),
                    stress_time_norm_pct=weighted_norm(ds,green["stress"],green["t"]),
                    stress_max_abs_MPa=np.max(np.abs(ds))))
    if not rows:
        raise ValueError("The baseline comparison requires normal-Lagrange MAPDL runs in the working database.")
    save_reference(database,"evidence/baseline-comparison.npz",columns(rows))


def generate(database):
    numerical_checks(database)
    betas = np.arange(-3, 3.01, .25)
    p0 = solver.DELTA / solver.Fit(1, (0, 0)).Kel
    records = []
    for shaft in betas:
        for hub in betas:
            pressure = solver.DELTA / solver.Fit(1, (shaft, hub)).Kel
            records.append(dict(hub_beta=hub, shaft_beta=shaft, pressure_MPa=pressure,
                                change_pct=100*(pressure/p0-1)))
    save_reference(database, "evidence/design-map.npz", columns(records))

    initial, factor = benchmark_esposito.paper_equation()
    t = benchmark_esposito.make_times()
    n = benchmark_esposito.EXPONENT
    calc = benchmark_esposito.integrate_mixed_axial
    save_reference(database, "evidence/literature/esposito.npz", dict(
        time_h=t, analytical_MPa=initial*(1+(n-1)*factor*initial**(n-1)*t)**(-1/(n-1)),
        green_von_mises_MPa=calc(40,t,"von Mises"), green_tresca_MPa=calc(40,t,"Tresca")))
    profiles = {}
    for modulus in (220,22000,220000):
        body = cylinder_mechanics.make_body(10.,20.,modulus,0.3,1.,40)
        body.n, body.B = 3.75, np.full(40,1e-12)
        fields, _ = cylinder_mechanics.integrate(body,50.,0.,np.linspace(0,100,401),{0})
        profiles[f"stress_E{modulus}_MPa"] = fields[400]
    save_reference(database,"evidence/literature/chen.npz",dict(radius_mm=body.r, **profiles))

    rows, comparisons, components, final_profiles = [], [], [], []
    for family, design_id in ((1,0),(1,2),(1,3),(2,1)):
        case = f"F{family}_D{design_id}"
        with _snapshot(database) as db:
            ref = _reference_arrays(db,f"evidence/grid/{case}_N120_L96.npz")
            selected = {(n,d): _reference_arrays(db,f"selected/{case}/N{n}_L{d}.npz")
                        for n,d in ((20,24),(40,12),(80,4))}
            fe_pressure = db.execute("""SELECT pressure_MPa FROM solver_runs JOIN solver_pressure_history USING(run_id)
                 WHERE solver='MAPDL' AND method=? AND configuration=? ORDER BY time_h""",
                 (MAPDL_CONTACT_METHOD,case+"_N80_L8")).fetchall()
            for (nodes, div), result in selected.items():
                check_reference_contact(result, MAPDL_CONTACT_METHOD, f"{case}, N{nodes}, L{div}")
        def add_curve(method, nodes, div, pressure):
            expected = ref["p"][::96//div]
            if len(pressure) != len(expected):
                raise ValueError(f"Incomplete comparison for {case}, {method}, N{nodes}, L{div}")
            error = 100*np.max(np.abs(pressure-expected)/np.abs(expected))
            rows.append(dict(case=case, method=method, nodes=nodes, divisions=div, max_pressure_diff_pct=error))

        for nodes in (20,40,80,120):
            for div in (2,4,8,12,16,24):
                stresses = {}
                for method in ("green","strong2"):
                    run = solver.run(family, solver.DESIGNS[design_id], N=nodes, steps=6*div, method=method)
                    add_curve(method,nodes,div,run["p"])
                    stresses[method] = run["stress"]
                if (nodes,div) in selected:
                    fe = selected[nodes,div]["stress_MPa"]
                    for label, test, reference in (("MAPDL_vs_Green",fe,stresses["green"]),
                            ("FD_vs_Green",stresses["strong2"],stresses["green"]),
                            ("MAPDL_vs_FD",fe,stresses["strong2"])):
                        delta = test-reference
                        comparisons.append(dict(case=case, nodes=nodes, divisions=div, comparison=label,
                            relative_norm_pct=relative_norm(delta,reference),
                            time_weighted_pct=weighted_norm(delta,reference,run["t"]),
                            interior_norm_pct=relative_norm(delta[...,1:-1],reference[...,1:-1]),
                            max_abs_MPa=np.max(np.abs(delta)),
                            final_relative_norm_pct=relative_norm(delta[-1],reference[-1])))
                        for b, body in enumerate(("shaft","hub")):
                            for j, component in enumerate(("radial","hoop","axial")):
                                dx, base = delta[:,b,j], reference[:,b,j]
                                ti, ri = np.unravel_index(np.argmax(abs(dx)),dx.shape)
                                components.append(dict(case=case,nodes=nodes,divisions=div,comparison=label,
                                    body=body,component=component,relative_norm_pct=relative_norm(dx,base),
                                    time_weighted_pct=weighted_norm(dx,base,run["t"]),
                                    max_abs_MPa=abs(dx[ti,ri]),max_at_h=run["t"][ti],max_at_mm=run["r"][b,ri],
                                    final_relative_norm_pct=relative_norm(dx[-1],base[-1])))
                    for b, body in enumerate(("shaft","hub")):
                        for j, component in enumerate(("radial","hoop","axial")):
                            for i,radius in enumerate(run["r"][b]):
                                final_profiles.append(dict(case=case,nodes=nodes,divisions=div,body=body,
                                    component=component,radius_mm=radius,green_MPa=stresses["green"][-1,b,j,i],
                                    fd_MPa=stresses["strong2"][-1,b,j,i],mapdl_MPa=fe[-1,b,j,i]))
        for n,div in ((20,24),(40,12)):
            add_curve("MAPDL",n,div,selected[n,div]["contact_pressure_MPa"])
        add_curve("MAPDL",80,8,np.asarray(fe_pressure).ravel())
    save_reference(database, "evidence/selected-grid-errors.npz", columns(rows))
    save_reference(database, "evidence/radial-comparison.npz", columns(comparisons))
    save_reference(database, "evidence/radial-components.npz", columns(components))
    save_reference(database, "evidence/radial-final-profiles.npz", columns(final_profiles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    generate(parser.parse_args().database)
