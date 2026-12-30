"""Write the public PyMAPDL model to a standalone input without starting MAPDL."""
from io import StringIO
from pathlib import Path

from ansys.mapdl.core.commands import Commands

from creep_solver import _thermal_profiles, validate_creep_law
from mapdl_solver import (contact_pair, graded_materials, hold_loading, radial_mesh,
                          solve_steps, start_model)


class InputWriter(Commands):
    """Send each command formatted by PyMAPDL to the native input stream."""

    def __init__(self, stream):
        self.stream = stream

    def run(self, command, **kwargs):
        self.stream.write(command.rstrip(",") + "\n")
        return ""


def native_input(config, *, initial_thermal_strain=None, creep_option=10,
                 crossover_hours=(0., 0.)):
    profiles = _thermal_profiles(initial_thermal_strain, config.nodes)
    creep_option, crossover_hours = validate_creep_law(creep_option, crossover_hours)
    stream = StringIO()
    stream.write("/BATCH\n")
    mapdl = InputWriter(stream)
    start_model(mapdl)
    graded_materials(mapdl, config, principal=True, thermal=profiles is not None,
                     creep_option=creep_option, crossover_hours=crossover_hours)
    radial_mesh(mapdl, config.nodes)
    contact_pair(mapdl, config.nodes, 2*(config.nodes-1)+1)
    hold_loading(mapdl, config.nodes, profiles, creep_option)
    solve_steps(mapdl, config)
    mapdl.starset("nn", config.nodes)
    mapdl.starset("nstates", config.steps+1)
    mapdl.starset("dispcols", int(config.family == 4))
    stream.write(Path(__file__).with_name("native_csv.mac").read_text(encoding="ascii"))
    return stream.getvalue()
