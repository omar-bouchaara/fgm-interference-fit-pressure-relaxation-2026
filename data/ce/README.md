# Constrained-interface refinement data

This directory holds nine provenance files and the code to re-evaluate scalar metrics from 54 historical stress histories. The 54 NPZ files are optional data listed in [OPTIONAL.tsv](../../manifests/OPTIONAL.tsv). See the [companion archive instructions](../../README.md#optional-field-data) to place them under `data/ce/` before running this replay. The [saved metrics](../ce-export/metrics.csv) are available without those fields. The separate normal-Lagrange contact sweep is outside the scope of this replay.

## Reproduction

From the repository root, run `python -B data/ce/replay.py new-ce`. Choose a new output directory. The script reads the archived fields and does not launch MAPDL.

Tested with Python 3.13, NumPy 2.5.4 and SciPy 1.18.1. Input paths resolve relative to the script. No database, network access, FE executable or original project tree is required. Compare recomputed values to floating-point tolerance. The script verifies the supplied file hashes and checks the CE rows of the two reference CSV files automatically to 10⁻⁸ percentage points or MPa. Those files also contain unrelated normal-Lagrange rows that the script ignores. The reference Green solver is the unmodified creep_solver.py from the article implementation.

Every CASE-N{nodes}_s{substeps}.npz stores time_h as 145 double-precision hours and stress_MPa as a single-precision array indexed by time, member (shaft, hub), component (radial, hoop, axial) and radius (increasing). The two radii intervals in mm are [25, 50.02] and [50, 100]. Each wall uses a uniform nodal grid. The stresses are recovered at the nodes on the first axial row. Assembly is time zero. Positive outputs occur at 10^(i/24) h for i = 1,…,144. A substep count applies within each positive-time output interval. Parent paths in historical provenance files identify upstream sources and are never dereferenced by this script.

The replay reads [FE-versus-Green.csv](FE-versus-Green.csv) and [successive-FE.csv](successive-FE.csv) from this directory. Identical copies in [records](../records) preserve the original comparison tables. Count each table once.

## Outputs

- metrics.csv contains the pressure, stress and local diagnostics for all 54 configurations. Each comparison uses the Green solution at the same radial node count on the 145 output grid. The FE substeps are internal to MAPDL.
- successive.csv contains 54 direct FE comparisons. Finer stresses are linearly interpolated to coarser nodes within each wall. Nine fits, two refinement directions and two metrics give 36 tests that the second change is smaller than the first. Two additional contrasts per case compare 129 to 257 at four substeps and one to four substeps at 257 nodes.
- pressures.csv contains individual pressure histories at every saved time. F4_D4_minus_D2.csv brackets the crossover for each estimator. Green is repeated for entries sharing a mesh.
- Positive pressure is compression. The article uses the negative recovered shaft-side interface radial stress. The pressure discrepancy is the maximum absolute relative difference over times. Pooled stress discrepancy is the Euclidean norm of the field difference divided by the reference field norm. Every time, wall, node and normal component contributes equally. Percentages multiply these ratios by 100.

## Additional diagnostics

Radial equilibrium under the axisymmetric idealization gives d(r σᵣ)/dr = σθ. Use the traction-free shaft bore and hub rim as boundary conditions. With trapezoidal integration, the shaft estimate is −∫shaft σθ dr / 50.02. The hub estimate on the same shaft scale is +∫hub σθ dr / 50.02. The hub’s own pressure divides by 50 instead. Distinct reference radii give equal resultants for the constraint-equation model and equal pressures for Green. No conversion is subtracted from the article comparison. Quadrature sensitivity compares trapezoidal estimates to Simpson integration. Wall mismatch uses the hub integral on the shaft scale as denominator. Both integrals use recovered nodal stresses and idealized traction-free endpoints. Neither is a direct interface-force export.

The local rate diagnostic computes the von Mises stress from the three normal components and applies the same continuous B(r) and n(r) to each recovered field. Bore entries refer to the shaft bore at the first positive time. The normalized peak metric divides the largest absolute nodal rate difference by the largest Green rate over both bodies, all radii and all times. These estimates do not measure integration-point creep rates.

The original campaign used nine existing nodal histories, re-exported 28 binary results and solved 17 configurations at that time. The files do not include original binary results, full convergence logs or a constraint-force history. This replay carries out no MAPDL solves. Historical input digests in the provenance describe upstream files. The present SHA256.json covers the distributed files except itself.
