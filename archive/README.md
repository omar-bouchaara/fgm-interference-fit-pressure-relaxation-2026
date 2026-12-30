# Archived MAPDL inputs

These 42 standalone APDL files reproduce the constraint-equation (CE) models. Their node coordinates, material definitions and load steps are written out explicitly. Use the [PyMAPDL driver](../src/mapdl_solver.py) for the separate unilateral contact study.

| Study | Input files | Corresponding results |
| --- | --- | --- |
| Original contact comparisons | [22 CE inputs](mapdl-ce/) including [Figure 2](mapdl-ce/F4_D2_N80_M144.inp) | [22 pressure histories](../data/mapdl-ce/) |
| Completion at 129 radial nodes per wall | [20 inputs](mapdl-129/) | [Completion records](../data/mapdl-129/completion.csv) |

Run each input in a separate empty directory with licensed Ansys Mechanical APDL. The files share output names. To inspect the published pressures, open the CSVs directly.

For Figure 2, the CE pressure at the final step is 16.9617 MPa. The corresponding unilateral model gives 16.9434 MPa. The [reproduction guide](../docs/REPRODUCING.md#keep-the-contact-models-separate) explains how to generate the unilateral inputs.
