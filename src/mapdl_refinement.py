"""Run the six refinement levels for nine cases with unilateral contact."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from mapdl_solver import Configuration, calculate, time_grid
from results_db import MAPDL_CONTACT_METHOD, PENALTY_METHOD, _check_contact_history, check_working_database, save_reference

CASES = ("F4_D2", "F1_D0", "F4_D4", "F1_D2", "F4_D0", "F1_D3", "F4_D1", "F2_D1", "F4_D3")
LEVELS = ((80, 1), (129, 1), (257, 1), (129, 2), (129, 4), (257, 4))
SELECTED_CASES = ("F1_D0", "F1_D2", "F1_D3", "F2_D1")
SELECTED_GRIDS = ((20, 24), (40, 12), (80, 4))


def reference_name(case, nodes, substeps):
    return f"refinement/{case}/N{nodes}_s{substeps}.npz"


def solve_level(mapdl, case, nodes, substeps, steps=144, single=True):
    config = Configuration(int(case[1]), int(case[4]), nodes, steps, substeps)
    result = calculate(mapdl, config, principal=False)
    stress = result["stress"]
    return dict(time_h=time_grid(steps), stress_MPa=stress.astype(np.float32) if single else stress,
                contact_method=np.asarray(MAPDL_CONTACT_METHOD),
                contact_pressure_MPa=result["p"], contact_status=result["contact_status"],
                contact_penetration_mm=result["contact_penetration_mm"])


def check_reference_contact(fields, method, name):
    if "contact_pressure_MPa" not in fields:
        raise ValueError(f"Missing contact-element pressure for {name}.")
    # Version 5 stored endpoint diagnostics before the method tag was added.
    stored = fields.get("contact_method", PENALTY_METHOD)
    if np.asarray(stored).item() != method:
        raise ValueError(f"Unexpected contact formulation for {name}: {stored}.")
    _check_contact_history(fields["contact_pressure_MPa"], fields, method)


# Each comparison changes exactly one refinement variable.
PAIRS = (
    ("mesh_s1", (80, 1), (129, 1)), ("mesh_s1", (129, 1), (257, 1)),
    ("time_N129", (129, 1), (129, 2)), ("time_N129", (129, 2), (129, 4)),
    ("mesh_s4", (129, 4), (257, 4)), ("time_N257", (257, 1), (257, 4)),
)


def compare(p, p_ref, stress, stress_ref):
    """e_p is a maximum over times; e_sigma is one equally weighted field norm."""
    # An open reference interface has zero pressure. Identical zeros contribute
    # zero error; a nonzero difference against zero has no finite percentage.
    closed = p_ref != 0
    error_p = None
    if np.all(p[~closed] == 0):
        relative = np.divide(p-p_ref, p_ref, out=np.zeros_like(p_ref), where=closed)
        error_p = float(100*np.max(np.abs(relative)))
    return error_p, float(100*np.linalg.norm(stress-stress_ref)/np.linalg.norm(stress_ref))


def summarize_case(case, solve, read_fields):
    from creep_solver import DESIGNS, time_grid
    family, design = int(case[1]), int(case[4])
    levels, pairs = [], []
    arrays, refs = {}, {}
    for nodes, substeps in LEVELS:
        result = read_fields(case, nodes, substeps)
        np.testing.assert_array_equal(result["time_h"], time_grid(144))
        if "contact_pressure_MPa" not in result:
            raise ValueError(f"Missing contact-element pressure for {case}, N{nodes}, s{substeps}.")
        p = result["contact_pressure_MPa"]
        field = result["stress_MPa"].astype("float64")
        if (field.shape != (145, 2, 3, nodes) or not np.isfinite(field).all()
                or p.shape != (145,) or not np.isfinite(p).all() or np.any(p < 0)):
            raise ValueError(f"Invalid refinement arrays for {case}, N{nodes}, s{substeps}.")
        arrays[nodes,substeps] = p, field
        if nodes not in refs:
            refs[nodes] = solve(family, DESIGNS[design], N=nodes, steps=144)
        reference = refs[nodes]
        error_p, error_s = compare(p, reference["p"], field, reference["stress"])
        levels.append(dict(case=case, nodes=nodes, substeps=substeps, outputs=len(p),
                           green_pressure_max_diff_pct=error_p, green_stress_norm_diff_pct=error_s,
                           assembly_MPa=float(p[0]), final_MPa=float(p[-1])))
    for label, coarse, fine in PAIRS:
        p_coarse, a = arrays[coarse]
        p_fine, b = arrays[fine]
        p_final_shift = float(p_fine[-1]-p_coarse[-1])
        if coarse[0] != fine[0]:
            # Same physical body endpoints. Place the fine field on the actual
            # coarse nodes by linear interpolation in normalized wall position.
            xc, xf = np.linspace(0,1,coarse[0]), np.linspace(0,1,fine[0])
            b = np.stack([np.interp(xc,xf,v) for v in b.reshape(-1,fine[0])]).reshape(a.shape)
        ep, es = compare(p_coarse, p_fine, a, b)
        pairs.append(dict(case=case, comparison=label, coarse_nodes=coarse[0],
                          coarse_substeps=coarse[1], fine_nodes=fine[0], fine_substeps=fine[1],
                          max_pressure_change_pct=ep, stress_norm_change_pct=es,
                          final_pressure_change_MPa=p_final_shift))
    return levels, pairs


def main():
    from ansys.mapdl.core import launch_mapdl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--exec-file", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--selected-grids", action="store_true", help="run the 12 additional radial comparison grids")
    args = parser.parse_args()
    database = check_working_database(args.database)
    with tempfile.TemporaryDirectory(dir=database.parent) as scratch:
        mapdl = launch_mapdl(exec_file=str(args.exec_file) if args.exec_file else None, run_location=scratch,
                             start_instance=True, nproc=2, additional_switches="-smp")
        try:
            for case in args.case or (SELECTED_CASES if args.selected_grids else CASES):
                for nodes, resolution in (SELECTED_GRIDS if args.selected_grids else LEVELS):
                    if args.selected_grids:
                        name = f"selected/{case}/N{nodes}_L{resolution}.npz"
                        fields = solve_level(mapdl, case, nodes, 1, 6*resolution, single=False)
                    else:
                        name = reference_name(case, nodes, resolution)
                        fields = solve_level(mapdl, case, nodes, resolution)
                    save_reference(database, name, fields)
                    print(f"Computed {name}", flush=True)
        finally:
            mapdl.exit()



if __name__ == "__main__":
    main()
