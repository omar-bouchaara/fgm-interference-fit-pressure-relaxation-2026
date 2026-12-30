# Results by figure and table

Find the [main paper](#main-paper), [supplement](#supplement), [finite-element evidence](#finite-element-evidence) and [source credits](#published-comparison-data) below. Run commands from the repository root. Paths in the tables start there.

| Looking for | Start here |
| --- | --- |
| Figures and tables | [Section 5](section5/) and [supplement](supplement/) |
| Green/RK4 results | [20 histories](histories/) and [five references](references/) |
| MAPDL comparisons | [CE pressures](mapdl-ce/), [field replay](ce/README.md), [unilateral records](unilateral/) and [archived inputs](../archive/README.md) |
| Independent checks | [Design studies](revision/README.md), [Chen comparison](chen/README.md), [Alloy 617](slope/README.md) and [timings](timing/README.md) |

See the [installation options](../README.md#choose-an-installation) and [reproduction commands](../docs/REPRODUCING.md) before running calculations.

## Main paper

| Result | Files and interpretation |
| --- | --- |
| Figure 1 and Table 1 | Figure 1 is the workflow schematic available only in the article. The Green/RK4 calculation is implemented in `src/creep_solver.py`. The cases, designs and creep laws are recorded in `data/exports/cases.csv`, `data/section5/table1-designs.csv` and `data/section5/table1-creep.csv`. |
| Figure 2 | `data/section5/three-methods.png`, `data/section5/fd-pressure.csv` and `data/section5/fd-hoop.csv`. The constrained-interface F4/D2 run at 80 nodes and 144 steps ends at 16.9617 MPa. Use `data/mapdl-ce/mapdl_F4_D2_N80_M144_pressure.csv` for this curve. The final CE hoop stresses for the shaft and hub are in `stress_MPa[-1, :, 1, :]` in the companion file `data/ce/F4_D2-N80_s1.npz`. The separate unilateral run in `data/exports/` ends at 16.9434 MPa. |
| Figure 3 and Table S1 | `data/section5/principal-histories.png` and `data/exports/green-pressure-matrix.csv` give the 20 Green histories. Each has 145 saved times. `data/histories/` holds individual records. |
| Figure 4 and Table 2 | `data/section5/esposito.png` and `data/section5/esposito-markers.csv` contain both panels and all 20 case C markers and 11 case D means. `data/section5/table2-literature.csv` contains the four comparison groups. `data/section5/table2-diagnostics.csv` and `data/section5/esposito-rk4.csv` give the diagnostics and stage minima. |
| Figure 5 | `data/section5/graded-hub-comparison.png`, `data/studies/graded-pressure-history.csv` and `data/studies/graded-verification.json` cover the graded hub and uniform 81.5 GPa control. The equal-preload control is in `data/revision-export/hub.csv`. |
| Table 3 (§5.3.3) and thermal estimates (§5.4.1) | `data/section5/table3-aa2124-sic.csv` contains the Norton fits and estimated thermal expansion coefficients. `data/calibration/norton-fits.csv` and the two digitized series in `data/studies/aa2124-*.csv` document the fits and composition mapping. See the qualification below on depth attribution. |
| Table 4 | `data/section5/table4-opening.csv` gives all nine combinations of assembly interference and prescribed pressure loss. Zero cooled interference gives unloaded contact. A negative value gives a radial gap. No fitted creep rate or elapsed hold time enters the threshold. |

## Supplement

| Result | Evidence |
| --- | --- |
| Figures S1 and S2 | `data/supplement/stress-fields.png` and `data/supplement/assembly-map.png`. The elastic sweep is in `data/exports/design-map.csv`. |
| Figure S3 | `data/section5/grid-effects.png` and `data/section5/grid-effects.csv` contain all 204 coordinates, including 12 constrained-interface markers. `data/exports/selected-grid-errors.csv` uses unilateral contact for its MAPDL entries. |
| Figure S4 | `data/supplement/stationary.png` and the 40-node comparison arrays `data/literature/you.npz` and `data/literature/nejad.npz`. |
| Figure S5 | [Figure S5](supplement/alloy617-primary.png) shows the nominal [first hour](primary/Alloy617-first-hour.csv) at 900 °C. The [24-hour series](section5/alloy617.csv) contains 263 samples, of which the first 141 match the figure data. The 24-hour sensitivity panel is additional evidence. |
| Tables S2 and S3 | `data/evidence/green-comparison.csv` and `data/ce-export/metrics.csv` cover nine fits at six mesh and time settings each. See the field replay below. |
| Table S4 | `data/supplement/Table-S4-original-timings.csv` reports seven warm measurements per configuration, medians, ranges and selected targets. The 56 configurations comprise 24 Green and 32 factorized FD runs. `data/checks/timing-historical.csv` records the same observations with shorter column names. The serial replication in `data/timing/` is separate. |
| Table S5 | `data/section5/chen-comparison.csv` and `data/section5/chen-markers.csv` give the Green discrepancies and 87 component-specific FE markers. The 143 rows of `data/chen/markers.csv` include those same points and 56 additional digitizations. |
| Table S6 | See `data/revision-export/matching.csv` for individual comparisons and `data/revision-export/ranges.csv` for counts and ranges on both grids. Run `python -B data/revision/verify.py new-design` from the repository root. |
| Table S7 | Compare the nominal pair in `data/primary/Alloy617-24h.csv` with `data/slope/consistent.csv`. The corrected pair's RK4 checks are in `data/slope/stages.csv`. Run `python -B data/slope/verify_slope.py`. Figure S5 shows the nominal first hour. |
| RK4 stage pressures | `data/supplement/rk4-trial-pressure-summary.csv` covers 757 coupled-fit replays and 409,424 trial pressures. Three detailed files in `data/supplement/` give counts and minima by run. The 82,000 trials in the five Esposito benchmarks are separate. See [the numerical guide](../docs/CHECKS.md#trial-pressures) for the additional checks. |

## Finite-element evidence

* **Original constraint equations (CE).** `data/mapdl-ce/` holds 22 pressure histories. The [22 original inputs](../archive/mapdl-ce/) include [the Figure 2 model](../archive/mapdl-ce/F4_D2_N80_M144.inp). The identically named MAPDL pressure files under `data/exports/` use the unilateral model. Keep the two directories separate.
* **Full-field refinement.** `data/ce/` contains provenance for nine fits. With the 54 optional NPZ files, run `python -B data/ce/replay.py new-ce` to recover the pressure histories and recompute the comparisons. The compact summaries are in `data/ce-export/`. [The CE guide](ce/README.md) specifies the arrays and recovered stress components.
* **Completion of all 20 fits at 129 nodes per wall.** `data/mapdl-129/` contains [completion records](mapdl-129/completion.csv) for the [20 archived inputs](../archive/mapdl-129/). The optional `selected-node-histories.csv` contains 2,900 selected nodal states. Full-field refinement covers the nine fits above.
* **Unilateral contact.** `data/exports/pressure_history_index.csv` identifies 20 Green and 22 frictionless normal-Lagrange histories. `data/unilateral/` includes contact pressure, endpoint status, penetration and summary flags for 2,326 saved states. `data/unilateral/green-comparison.csv` and `data/unilateral/log-flags.csv` summarize these runs. The 22 runs reported possible overconstraint, and 18 reported a matrix-ratio warning.

Run each MAPDL input in a separate empty directory because the decks use common output names. A new finite-element solve requires licensed Ansys Mechanical APDL. Reviewing the stored records requires no such installation.

## Numerical references

The five F3/D4 pressure histories in `data/references/` contain 6,917 time and pressure pairs. To regenerate the five full reference arrays locally with NumPy 2.5.4 and SciPy 1.18.1, run

    python -B scripts/regenerate_references.py new-references

Allow about 300 MB for the outputs. The script checks the saved pressures and times before writing the NPZ files. Each includes time, radius, pressure and normal stresses. The 513-node baseline and 1,025-node spatial refinement also contain displacement and creep arrays. The FD comparisons use Richardson extrapolation on the 513-node grid. The accuracy check at 49 times can read the optional `data/timing/reference-49.csv` or regenerate the baseline stresses in memory. The repository stores the pressures for those five solutions. The three small benchmark profiles are included in `data/literature/`.

## Published comparison data

The literature checks use the reported values in physical units. The numerical records include the [Esposito pressures](section5/esposito-markers.csv), [Chen stresses](chen/markers.csv), [Ryu creep rates](studies/aa2124-ryu-figure5.csv) and [Rajan composition profile](studies/aa2124-rajan-figure7.csv). Source attribution and the limitations of these comparisons are described below and in [CHECKS.md](../docs/CHECKS.md).

## Material evidence and limits

The four principal families are prescribed scenarios. The coupon tests inform material properties. Joint pressure is a model prediction.

The depths 4.3, 2.7 and 1.4 mm in Table 3 are interpolations at 10, 20 and 30 vol% SiC from the digitized profile associated with Fig. 7 of Rajan, Pillai and Pai (2010, DOI 10.1016/j.matchar.2010.06.002). The available image lacks a complete caption, so the alloy attribution of that particular panel remains uncertain. The model independently prescribes radii of 50, 75 and 100 mm. The depths affect neither the Norton fits nor the thermal calculation. The 15 coupon minima at 300 °C come from Fig. 5 of Ryu, Sohn and Hong (1999, DOI 10.2472/jsms.48.12Appendix_280). Transfer from hot-extruded material to a casting is an assumption.

For Tables 3 and 4, [BIKAR L23.021](https://my.bikar.com/en_US/products/l23_021-l23-021-2) gives mean expansion coefficients of 23.8 and 24.7 µm/(m·K) for rolled AA2124 plate over 20–200 °C and 20–300 °C. [NPL CMMT_MN11](https://eprintspublications.npl.co.uk/804/1/CMMT_MN11.pdf) reports 17.1 and 16.5 µm/(m·K) over 25–200 °C for the 17% and 25% SiC composites. We used the matrix increment of 0.9 µm/(m·K) to estimate the two values for 20–300 °C, neglecting the 5 K difference in starting temperature.

The Alloy 617 parameters come from 900 °C tensile tests at 45, 60 and 75 MPa. ANL/NDMAS provided the records distributed by yutseny in [Zenodo release v1.0.0 (2026)](https://doi.org/10.5281/zenodo.23867896). The [upstream software license](evidence/LICENSE-source.txt) applies to that software.

The [fitted parameters and source digests](calibration/calibration.json), [coupon slopes](primary/Coupon-slopes.csv) and [holdout errors](slope/holdouts.csv) are archived results. The [offline checks for Table S7](slope/README.md) start from these published results and verify the pressure predictions. The original tensile histories remain with the data provider.

## Independent checks

In `data/revision-export/`, the files `ritz-pressures.csv` and `ritz-diagnostics.csv` contain the pressure comparisons. See `loss.csv`, `crossing.csv` and `hub.csv` for pressure losses, the F4 pressure crossing and the two uniform controls. The file `thermal.csv` gives the three axial restraint cases.

[CHECKS.md](../docs/CHECKS.md) gives the replay commands and relates the numerical checks to the manuscript and supplement.
