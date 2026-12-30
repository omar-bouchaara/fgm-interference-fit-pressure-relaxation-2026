"""Run or export the paper's 22 graded shaft–hub MAPDL configurations (mm, MPa, h)."""
import argparse
from pathlib import Path
import tempfile
from time import perf_counter
from typing import NamedTuple

import numpy as np

from creep_solver import DESIGNS, RADII, _thermal_profiles, time_grid, validate_creep_law
from results_db import CLOSURE_CHECK_MM, MAPDL_CONTACT_METHOD, _check_contact_history


class Configuration(NamedTuple):
    family: int
    design: int
    nodes: int       # radial nodes per body on each axial row
    steps: int       # creep load steps; the elastic assembly is an additional state
    substeps: int    # substeps per creep load step


REPRESENTATIVE = "F4_D2_N80_M144"
# L denotes divisions per decade across six decades; M denotes total creep steps.
CONFIGURATIONS = {
    f"F{f}_D{d}_N80_L{divisions}": Configuration(f, d, 80, 6 * divisions, 1)
    for f, d in ((1, 0), (1, 2), (1, 3), (2, 1)) for divisions in (8, 24)
}
CONFIGURATIONS.update({
    f"F4_D{d}_N80_M{steps}": Configuration(4, d, 80, steps, 1)
    for d in range(5) for steps in (48, 144)
})
CONFIGURATIONS.update({
    f"F4_D4_N{nodes}_sub{sub}": Configuration(4, 4, nodes, 144, sub)
    for nodes, sub in ((80, 2), (80, 4), (80, 8), (160, 8))
})


ASSEMBLY_H = 1e-8


def start_model(mapdl):
    mapdl.clear()
    mapdl.prep7()
    mapdl.et(1, "PLANE182")
    mapdl.keyopt(1, 3, 1)  # Axisymmetric solid, radial X and axial Y.
    mapdl.keyopt(1, 1, 0)


def radial_mesh(mapdl, nodes, *, layer_materials=True):
    """Build both axial rows and attach each solid element to its material."""
    if not 2 <= nodes <= 5000:
        raise ValueError("Use 2–5000 radial nodes per body.")
    for body, (inner, outer) in enumerate(RADII):
        base = body * 10000
        for j, radius in enumerate(np.linspace(inner, outer, nodes)):
            r = float(f"{radius:.15g}")
            mapdl.n(base+j+1, r, 0)
            mapdl.n(base+nodes+j+1, r, 1)
        for j in range(nodes-1):
            first = base+j+1
            mapdl.mat(body*(nodes-1)+j+1 if layer_materials else 1)
            mapdl.e(first, first+1, first+nodes+1, first+nodes)
    mapdl.allsel()
    mapdl.d("ALL", "UY", 0)


def graded_materials(mapdl, c, *, principal, thermal=False, creep_option=10,
                     crossover_hours=(0., 0.)):
    creep_option, crossover_hours = validate_creep_law(creep_option, crossover_hours)
    for body, (inner, outer) in enumerate(RADII):
        radii = np.linspace(inner, outer, c.nodes)
        b_outer = 1e-17 if body == 0 or c.family in (1, 4) else 1e-21
        gamma = np.log(b_outer/1e-16) / np.log(outer/inner)
        slope = np.log(5/4) / np.log(outer/inner)
        for j, r in enumerate((radii[:-1] + radii[1:]) / 2):
            mat = body*(c.nodes-1)+j+1
            modulus = 210000*(r/inner)**DESIGNS[c.design][body]
            coefficient = 1e-16*(r/inner)**gamma
            exponent = 5 if body == 1 and c.family == 3 else 4
            if body == 1 and c.family == 4:
                # Preserve the material card precision of each reference grid.
                center = inner + (j+0.5)*(outer-inner)/(c.nodes-1) if principal else r
                exponent = 4*(center/inner)**slope
            mapdl.mp("EX", mat, float(f"{modulus:.15g}"))
            mapdl.mp("PRXY", mat, 0.3)
            if thermal:
                mapdl.mp("ALPX", mat, 1)
            n = float(f"{exponent:.15g}") if principal else exponent
            b = float(f"{coefficient:.15g}")
            if creep_option == 11 and crossover_hours[body] > 0:
                # C1..C7 give B*sigma^n*(1+sqrt(tc/t)) at fixed temperature.
                mapdl.tb("CREEP", mat, tbopt=11)
                mapdl.tbdata(1, float(f"{coefficient*np.sqrt(crossover_hours[body]):.15g}"),
                             n, -0.5, 0, b, n)
                mapdl.tbdata(7, 0)
            else:
                # A zero crossover is exactly Norton; option 11 requires C1 > 0.
                mapdl.tb("CREEP", mat, tbopt=10)
                mapdl.tbdata(1, b, n, 0)


def hold_loading(mapdl, nodes, profiles, creep_option):
    """Use a unit expansion coefficient and nodal TEMPs to impose the integrated strain."""
    if profiles is not None or creep_option == 11:
        # All other material properties are temperature independent. Keep the
        # absolute temperature positive for the native creep material routines.
        mapdl.toffst(273.15)
    if profiles is not None:
        mapdl.tref(0)
        for body, profile in enumerate(profiles):
            first = 10000*body + 1
            for j, value in enumerate(profile):
                for node in (first + j, first + nodes + j):
                    mapdl.bf(node, "TEMP", float(value))


def contact_pair(mapdl, nodes, material_id):
    """Overlay the target on the hub bore and the contact element on the shaft OD."""
    mapdl.et(2, "TARGE169")
    mapdl.et(3, "CONTA172")
    mapdl.keyopt(3, 2, 3)   # Lagrange multiplier normal to the interface
    mapdl.keyopt(3, 4, 2)   # Nodal contact detection, normal to the target
    mapdl.keyopt(3, 5, 0)   # Keep the interference from the undeformed geometry
    mapdl.keyopt(3, 9, 0)
    mapdl.keyopt(3, 12, 0)  # Unilateral contact with opening and reclosure
    mapdl.r(2)
    mapdl.real(2)
    mapdl.mp("MU", material_id, 0)
    mapdl.mat(material_id)
    for surface_type, first, second in ((2, 10001, 10001+nodes), (3, nodes, 2*nodes)):
        mapdl.esel("S", "TYPE", vmin=1)
        mapdl.nsel("S", "NODE", vmin=first)
        mapdl.nsel("A", "NODE", vmin=second)
        mapdl.type(surface_type)
        mapdl.esurf()
        mapdl.allsel()


def solve_steps(mapdl, c):
    mapdl.finish()
    mapdl.slashsolu()
    mapdl.antype("STATIC")
    mapdl.nlgeom("OFF")
    mapdl.eqslv("SPARSE")
    mapdl.nropt("FULL")
    mapdl.autots("OFF")
    mapdl.neqit(100)
    mapdl.outres("ALL", "LAST")
    mapdl.rate("OFF")
    mapdl.time(ASSEMBLY_H)
    mapdl.nsubst(1)
    mapdl.solve()
    mapdl.rate("ON")
    for elapsed in time_grid(c.steps)[1:]:
        mapdl.time(float(f"{elapsed+ASSEMBLY_H:.15g}"))
        mapdl.nsubst(c.substeps)
        mapdl.solve()
    mapdl.finish()


def interface_id(mapdl, nodes):
    """Check the two physical edges and return the native contact element ID."""
    for surface_type, endpoints in ((2, {10001, 10001+nodes}), (3, {nodes, 2*nodes})):
        mapdl.esel("S", "TYPE", vmin=surface_type)
        ids = mapdl.mesh.enum
        if len(ids) != 1:
            raise ValueError(f"Expected one surface of type {surface_type}, got {ids}.")
        element = int(ids[0])
        attached = {int(mapdl.get_value("ELEM", element, "NODE", end)) for end in (1, 2)}
        if attached != endpoints:
            raise ValueError(f"Element {element} spans {attached}, expected {endpoints}.")
    mapdl.allsel()
    return element


def read_vector(mapdl, parameter, size):
    """Read one MAPDL vector at the numerical precision of the paper database."""
    # PyMAPDL's default parameter reader formats 12 digits. MWRITE accepts a
    # separate Fortran format record for the reference output's 14 digits.
    # Include the E for three-digit exponents as well (e.g. roundoff on an open body).
    fmt = "(1E23.14E3)"
    with mapdl.non_interactive:
        mapdl.mwrite(parameter, label="kji")
        mapdl.run(fmt)
    tokens = mapdl.last_response.rsplit(fmt, 1)[1].split()
    values = np.asarray(tokens[:size], dtype=float)
    if values.size != size or not np.isfinite(values).all():
        raise ValueError(f"Incomplete MAPDL parameter {parameter}.")
    return values


def calculate(mapdl, c, *, principal, initial_thermal_strain=None, creep_option=10,
              crossover_hours=(0., 0.)):
    """Solve one configuration and read contact and solid results on their native entities."""
    profiles = _thermal_profiles(initial_thermal_strain, c.nodes)
    creep_option, crossover_hours = validate_creep_law(creep_option, crossover_hours)
    start_model(mapdl)
    with mapdl.non_interactive:
        graded_materials(mapdl, c, principal=principal, thermal=profiles is not None,
                         creep_option=creep_option, crossover_hours=crossover_hours)
        radial_mesh(mapdl, c.nodes)
        contact_pair(mapdl, c.nodes, 2*(c.nodes-1)+1)
        hold_loading(mapdl, c.nodes, profiles, creep_option)
    element = interface_id(mapdl, c.nodes)
    if mapdl.get_value("ETYP", 3, "ATTR", "KOP2") != 3:
        raise ValueError("The contact element must use the normal Lagrange formulation.")
    solve_steps(mapdl, c)
    mapdl.post1()

    # Only PLANE182 connectivity defines the physical radial mesh. MAPDL also
    # creates multiplier nodes for normal Lagrange contact during the solve.
    mapdl.esel("S", "TYPE", vmin=1)
    mapdl.nsle("S")
    node_ids = np.concatenate([base + np.arange(1, 2*c.nodes+1) for base in (0, 10000)])
    np.testing.assert_array_equal(mapdl.mesh.nnum, node_ids)
    xyz = mapdl.mesh.nodes.reshape(2, 2, c.nodes, 3)
    radii = xyz[:, 0, :, 0].copy()
    expected_radii = [np.linspace(inner, outer, c.nodes) for inner, outer in RADII]
    np.testing.assert_allclose(radii, expected_radii, rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(xyz[:, 1, :, 0], radii)
    if not (np.all(xyz[:, 0, :, 1] == 0) and np.all(xyz[:, 1, :, 1] == 1)):
        raise ValueError("Unexpected axial rows in the paper mesh.")
    mapdl.allsel()

    states = c.steps+1
    # Read contiguous node ranges on each solid. A domain-wide VGET would
    # traverse the unused ID range between the shaft and the hub.
    samples = [("frad", "S", "X"), ("fhoop", "S", "Z"), ("faxial", "S", "Y")]
    if principal:
        samples.extend([("fdisp", "U", "X"), ("feqv", "S", "EQV")])
    contact_items = [("fpres", "SMISC", 5), ("fsti", "NMISC", 1), ("fstj", "NMISC", 2),
                     ("fpeni", "NMISC", 5), ("fpenj", "NMISC", 6)]
    count = states*4*c.nodes
    with mapdl.non_interactive:
        mapdl.dim("fradius", "ARRAY", 2*c.nodes)
        mapdl.dim("fclock", "ARRAY", states)
        for name, _, _ in contact_items:
            mapdl.dim(name, "ARRAY", states)
        for name, _, _ in samples:
            mapdl.dim(name, "ARRAY", count)
        for b, first in enumerate((1, 10001)):
            mapdl.vlen(c.nodes)
            mapdl.starvget(f"fradius({1+b*c.nodes})", "NODE", first, "LOC", "X")
        for step in range(states):
            mapdl.set(step+1, "LAST")
            mapdl.get(f"fclock({step+1})", "ACTIVE", 0, "SET", "TIME")
            mapdl.esel("S", "TYPE", vmin=3)
            for name, item, seq in contact_items:
                mapdl.get(f"{name}({step+1})", "ELEM", element, item, seq)
            mapdl.esel("S", "TYPE", vmin=1)
            for body, first in enumerate((1, 10001)):
                offset = (2*step+body)*2*c.nodes+1
                for name, item, component in samples:
                    mapdl.vlen(2*c.nodes)
                    mapdl.starvget(f"{name}({offset})", "NODE", first, item, component)

    radii = read_vector(mapdl, "fradius", c.nodes*2).reshape(2, c.nodes)
    native_time = read_vector(mapdl, "fclock", states)
    pressure, si, sj, pi, pj = (read_vector(mapdl, name, states) for name, _, _ in contact_items)
    status = np.column_stack((si, sj))
    penetration = np.column_stack((pi, pj))
    fields = {name: read_vector(mapdl, name, count).reshape(states, 2, 2, c.nodes)
              for name, _, _ in samples}
    stress = np.stack((fields["frad"], fields["fhoop"], fields["faxial"]), axis=3)

    np.testing.assert_allclose(native_time[0], ASSEMBLY_H, rtol=1e-12, atol=0)
    times = native_time - native_time[0]
    np.testing.assert_allclose(times, time_grid(c.steps), rtol=2e-12, atol=2e-8)
    if not np.isfinite(stress).all():
        raise ValueError("MAPDL returned a nonfinite solid stress.")
    contact = dict(contact_status=status, contact_penetration_mm=penetration)
    _check_contact_history(pressure, contact, MAPDL_CONTACT_METHOD)
    if profiles is None and (pressure[0] <= 0 or np.any(status[0] < 2)):
        raise ValueError("The interference-fit endpoints must be closed at elastic assembly.")
    contact["contact_status"] = status.astype(np.int8)
    result = dict(t=times, p=pressure, r=radii, stress=stress[:, :, 0], **contact)
    if principal:
        displacement, equivalent = fields["fdisp"], fields["feqv"]
        if not np.isfinite(displacement).all() or not np.isfinite(equivalent).all():
            raise ValueError("MAPDL returned a nonfinite displacement or equivalent stress.")
        overlap = RADII[0][1]-RADII[1][0] + displacement[:, 0, :, -1] - displacement[:, 1, :, 0]
        closed = status >= 2
        if (np.any(np.abs(overlap[closed]) > CLOSURE_CHECK_MM)
                or not np.allclose(penetration[closed], overlap[closed], rtol=0, atol=CLOSURE_CHECK_MM)
                or np.any(overlap[~closed] > CLOSURE_CHECK_MM)):
            raise ValueError("Contact penetration disagrees with the shaft/bore displacements.")
        result.update(u=displacement[:, :, 0], native_time_h=native_time,
                      u_axial_row_1_mm=displacement[:, :, 1], stress_axial_row_1_MPa=stress[:, :, 1],
                      equivalent_stress_MPa=equivalent)
    return result


def input_deck(name=REPRESENTATIVE, **hold):
    """Export the same solver commands for standalone MAPDL, without a license."""
    from mapdl_export import native_input
    return native_input(CONFIGURATIONS[name], **hold)


def export_input(name, path, **hold):
    content = input_deck(name, **hold)
    with path.open("x", encoding="ascii", newline="\r\n") as stream:
        stream.write(content)
    print(path.resolve())


def run_case(name, output, executable, database, *, initial_thermal_strain=None,
             creep_option=10, crossover_hours=(0., 0.)):
    from ansys.mapdl.core import launch_mapdl
    from results_db import (insert_run, save_axial_fields, save_creep_law,
                            save_initial_thermal_strain, write_run)

    c = CONFIGURATIONS[name]
    profiles = _thermal_profiles(initial_thermal_strain, c.nodes)
    creep_option, crossover_hours = validate_creep_law(creep_option, crossover_hours)
    start = perf_counter()
    mapdl = launch_mapdl(exec_file=str(executable) if executable else None,
                         run_location=str(output), start_instance=True, nproc=2, additional_switches="-smp")
    try:
        result = calculate(mapdl, c, principal=True, initial_thermal_strain=profiles,
                           creep_option=creep_option, crossover_hours=crossover_hours)
    finally:
        mapdl.exit()
    times = result.pop("t")
    pressures = result.pop("p")
    radial = result.pop("r")
    displacement = result.pop("u")
    stress = result.pop("stress")
    shaft_beta, hub_beta = DESIGNS[c.design]
    with write_run(database) as db:
        run_id = insert_run(db, dict(
            case_id=f"F{c.family}_D{c.design}", family=c.family, design=c.design,
            shaft_beta=shaft_beta, hub_beta=hub_beta, solver="MAPDL", method=MAPDL_CONTACT_METHOD,
            configuration=name, nodes_per_body=c.nodes, steps=c.steps, substeps=c.substeps,
            time_grid="logarithmic", modulus_anchor="inner", saved_times=len(times),
            initial_pressure_MPa=pressures[0], final_pressure_MPa=pressures[-1],
            min_pressure_MPa=pressures.min(), elapsed_seconds=perf_counter()-start,
            retention_pct=100 * pressures[-1] / pressures[0] if pressures[0] else None,
        ))
        db.executemany("INSERT INTO solver_pressure_history VALUES (?,?,?)",
                       ((run_id,t,p) for t,p in zip(times,pressures,strict=True)))
        for i, t in enumerate(times):
            for b, body in enumerate(("shaft", "hub")):
                db.executemany("INSERT INTO solver_radial_fields VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                               ((run_id, t, body, j+1, radial[b,j], displacement[i,b,j],
                                 *stress[i,b,:,j], None, None, None) for j in range(c.nodes)))
        save_axial_fields(db, run_id, result)
        save_creep_law(db, run_id, creep_option, crossover_hours)
        if profiles is not None:
            save_initial_thermal_strain(db, run_id, radial, profiles)
    print(f"{name} saved as run_id={run_id}", flush=True)
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list", action="store_true", help="show the published configurations")
    selection.add_argument("--config", choices=sorted(CONFIGURATIONS), help=f"case to run (default: {REPRESENTATIVE})")
    selection.add_argument("--all", action="store_true", help="run all configurations in individual directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output-dir", type=Path, help="empty run directory (default: a new system temporary directory)")
    mode.add_argument("--write-input", type=Path, help="export one standalone native input and exit")
    mode.add_argument("--write-inputs", type=Path, help="export all 22 native inputs to an empty directory and exit")
    parser.add_argument("--exec-file", type=Path, help="path to the local MAPDL executable")
    parser.add_argument("--database", type=Path, help="save completed runs in a working SQLite database")
    parser.add_argument("--thermal-strain", type=float, nargs=2, metavar=("SHAFT", "HUB"),
                        help="fixed dimensionless isotropic thermal strain in each body")
    parser.add_argument("--creep-option", type=int, choices=(10, 11), default=10,
                        help="10 for Norton, 11 for combined time hardening")
    parser.add_argument("--crossover-hours", type=float, nargs=2, metavar=("SHAFT", "HUB"),
                        default=(0., 0.), help="shaft and hub primary/secondary crossover times in hours")
    args = parser.parse_args()
    if args.list:
        if any((args.output_dir, args.write_input, args.write_inputs, args.exec_file, args.database)):
            parser.error("--list takes no output or executable options")
        print("configuration        nodes/body  creep steps  substeps")
        for name, c in CONFIGURATIONS.items():
            print(f"{name:<20} {c.nodes:>10} {c.steps:>12} {c.substeps:>9}")
        return
    try:
        option, hours = validate_creep_law(args.creep_option, args.crossover_hours)
        _thermal_profiles(args.thermal_strain, 2)
    except ValueError as error:
        parser.error(str(error))
    hold = dict(initial_thermal_strain=args.thermal_strain, creep_option=option, crossover_hours=hours)
    if args.exec_file and (args.write_input or args.write_inputs):
        parser.error("--exec-file is for a live solve")
    if args.database and (args.write_input or args.write_inputs):
        parser.error("--database is for a live solve")
    if not (args.database or args.write_input or args.write_inputs):
        parser.error("a live solve requires --database")
    if args.database:
        from results_db import check_working_database
        args.database = check_working_database(args.database)
    name = args.config or REPRESENTATIVE
    if args.write_input is not None:
        if args.all:
            parser.error("use --write-inputs DIRECTORY to export all configurations")
        export_input(name, args.write_input, **hold)
        return
    if args.config and args.write_inputs:
        parser.error("use --write-input FILE to export one configuration")
    output = args.write_inputs or args.output_dir
    if output is None:
        prefix = "mapdl-all" if args.all else name
        output = Path(tempfile.mkdtemp(prefix=prefix + "_"))
        print(f"MAPDL run directory: {output}", flush=True)
    else:
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error(f"choose an empty output directory: {output}")
    if args.write_inputs:
        for case in CONFIGURATIONS:
            export_input(case, output / f"{case}.inp", **hold)
    elif args.all:
        for case in CONFIGURATIONS:
            directory = output / case
            directory.mkdir()
            run_case(case, directory, args.exec_file, args.database, **hold)
    else:
        run_case(name, output, args.exec_file, args.database, **hold)


if __name__ == "__main__":
    main()
