# Numerical checks for graded interference fits

Run commands from the repository root. Use standard Python settings with assertions enabled. Some numerical checks rely on them, so avoid `-O` and `PYTHONOPTIMIZE`. The [results guide](../data/README.md) maps files to paper results and documents the scope of each finite-element study. Use an unused output directory for each command that writes results.

The standard-library check uses Python 3.13 or 3.14. The numerical replays use NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2 and Pillow 13.0.0. Fresh timing runs additionally use psutil 7.2.2 and threadpoolctl 3.6.0. [requirements.txt](../requirements.txt) installs all six packages and PyMAPDL 0.74.1. PyMAPDL writes standalone unilateral-contact input decks. Running new finite-element solves requires a licensed MAPDL installation.

## Published comparisons in §5.2

    python -B data/literature/replay.py new-literature

The replay reads the numerical histories in `data/exports/literature__esposito.csv` and `data/section5/esposito-d.csv`. It loads both the revised comparison routines and the common solver from `src/`. NumPy, Matplotlib and Pillow are needed. It writes Figure 4, the Table 2 results and diagnostics, the five benchmark stage summaries, and the component maxima in Table S5. A pixel difference can arise from local rendering versions. The checks on numerical values are independent of the plot.

| Comparison | Method |
| --- | --- |
| Table 2a and Figure 4 | Interpolate the pressure histories to each FE marker time. The first and last columns correspond to the endpoint markers, and the peak gap uses every marker. Case C has 20 FE points from approximately 362 to 9,808 h. Case D has 11 FE means from 0 to 10,000 h. In D the computed pressure is an interior value. |
| Table 2b and Figure S4 | Compare the 40-node graded Green solutions with the stationary solutions for [You et al.](https://doi.org/10.1016/j.compstruct.2005.10.002) and [Nejad et al.](https://doi.org/10.1017/jmech.2014.70). The uniform-property variants change the indicated material input while retaining the time scale. `data/literature/you.npz` and `data/literature/nejad.npz` hold the graded comparisons. |
| Table 2c and Table S5 | Interpolate all three components at the common radius of the peak axial gap, approximately 19.659 mm, for Table 2c. For Table S5 use each component’s own 29 marker radii. `data/literature/chen.npz` contains the Green profiles. `data/section5/chen-markers.csv` contains 87 FE points. |
| Table 2d | Evaluate the accumulated strain, integrate its derivative, and integrate the rate as printed by [Jahed and Bidabadi](https://doi.org/10.1016/S0308-0161%2803%2900136-4). With the same coefficient and exponent 1/2, the last integral is four times the first value. |

The five Green histories in `data/section5/esposito-rk4.csv` give 82,000 finite positive stage pressures. The minimum, 9.72027 MPa, occurs at stage four of step 5,800 for the case D plane-stress hub. `data/checks/benchmark-trials.csv` is an earlier four-model subset that omits this history. The `source_sha256` values refer to the R5 programs that produced those four results. Rows 2–3 (case C) identify the original `src/benchmark_esposito.py` and rows 4–5 (case D) identify the original `src/esposito_case_d.py`. The distributed modules have since been revised. [SHA256.json](../manifests/SHA256.json) lists their current hashes. The four earlier cases are already included in the five-model total.

### Esposito case C pressure comparison

    python -B data/checks/check_esposito.py

The [20 case C results](../data/checks/esposito-markers.csv) pair the FE pressures from Esposito, Bruno and Bertocco (2020, Fig. 3, DOI 10.1016/j.ijpvp.2020.104126) with the Green prediction and signed difference at each time. The script validates all 31 rows of [the Figure 4 data](../data/section5/esposito-markers.csv), then compares the 20 case C markers with the [Green history](../data/checks/esposito-green.csv) by interpolation. At 361.663 h the Green prediction exceeds the FE pressure by 0.381 MPa. The Esposito sensitivity analysis in the article supplement reports a time uncertainty of ±11.32 h for the first comparison. Keeping the FE pressure fixed and shifting the comparison time by that amount gives differences between about 0.15 and 0.62 MPa. The largest absolute difference at the other 19 times is 0.278 MPa.

### Adapted Chen comparison

    python -B src/cylinder_mechanics.py --chen

For §5.1.5, this check prescribes the Green pressure history at the hub bore and compares three normal stress components across 40 hub nodes at all 145 saved times. The maximum absolute differences are 0.131 MPa for F1/D0 and 0.310 MPa for F1/D3. The following diagnostics use the published cylinder benchmarks.

### Additional Chen diagnostics

    python -B data/chen/check_chen.py
    python -B data/chen/independent.py

The two checks use NumPy and SciPy. The 143 rows of `data/chen/markers.csv` contain the 87 points in `data/section5/chen-markers.csv` and 56 additional markers from the external-pressure and bore-history panels. The [method and results](../data/chen/README.md) distinguish the 321-node finite-difference discrepancy of 9.135 MPa from the Table S5 Green value of 9.133 MPa. Using a constant modulus only in the axial creep term violates total plane strain in the graded material. This diagnostic cannot identify the original finite-element implementation.

## Pressure and stress verification

    python -B scripts/verify_histories.py --hashes-only
    python -B scripts/verify_histories.py --case F1_D0
    python -B scripts/verify_histories.py

The following field replay requires the 54 optional NPZ files listed in [OPTIONAL.tsv](../manifests/OPTIONAL.tsv).

    python -B data/ce/replay.py new-ce

The first check uses the Python standard library. The next two use NumPy and recompute one or all 20 principal Green histories against `data/histories/` with absolute and relative tolerances of 10⁻¹⁰. The CE replay uses NumPy and SciPy with the 54 archived stress fields. For Tables S2 and S3, compare with `data/evidence/green-comparison.csv`. The six columns are 80/1, 129/1, 257/1, 129/2, 129/4 and 257/4 in nodes per wall and substeps per output interval. The pressure difference is a sampled maximum. The stress difference is the norm of the pooled differences divided by the corresponding Green norm.

The optional `data/mapdl-129/selected-node-histories.csv` gives the raw and elapsed times and selected nodal histories in a separate 20-fit run. `data/mapdl-129/completion.csv` lists the saved counts and warning and error totals. For the representative Figure 2 input `archive/mapdl-ce/F4_D2_N80_M144.inp`, subtract 10⁻⁸ h from the first column of the generated `history.csv` and negate the second column to obtain compression-positive pressure. The second stress block is at the hub rim. Read the 50 mm hub row in `fields.csv` for the bore.

The original CE pressure series in `data/mapdl-ce/` and the unilateral series in `data/exports/` have matching filenames. The unilateral contact files under `data/unilateral/` already report elapsed time and compression-positive pressure. Each run includes both endpoint statuses and signed penetration measurements. `data/unilateral/log-flags.csv` contains summary indicators, with one indicating that the warning or error was recorded.

### Trial pressures

**Stage checks.** The original summary covers 757 coupled-fit replays. Additional checks are recorded in `data/checks/fd-stages.csv`, `data/checks/primary-trials.csv`, `data/primary/Alloy617-trials-24h.csv` and `data/slope/stages.csv`. The separate study counts overlap. For the Table S6 and graded-hub replays, see `data/checks/extra-trials.csv` and run `python -B data/checks/stage_replay.py new-trials.csv`.

The three files `data/supplement/auxiliary-stage-results.csv`, `data/supplement/control-stages.csv` and `data/supplement/verification-grid-stages.csv` cover 757 coupled-fit replays. The minimum across 409,424 stages was 8.75639070 MPa. The 20 principal histories contribute 11,520 of those stages. The four F1/D0 comparisons in `data/checks/primary-trials.csv` add 18,592 stages. Its nominal Alloy 617 pair already belongs to the original summary. Separate FD verification is available with NumPy and SciPy.

    python -B data/checks/fd_stages.py new-fd-stages.csv

Compare with `data/checks/fd-stages.csv`. Nine of the 20 direct FD histories also occur in the 757-replay summary. Only 6,336 FD stages are additional.

The independent trial replay in `data/checks/extra-trials.csv` covers 103,680 stages for the 120 matched-rate histories in Table S6 and 5,184 stages for the six graded-hub and control histories across both grids. All pressures were finite and positive. Some of these configurations were also checked in the original 757 replays.

### Timing records

**Table S4.** The November campaign used Python 3.14.6. The three later serial replications used Python 3.13.18 with single-threaded OpenBLAS. The November observations are in `data/supplement/Table-S4-original-timings.csv`. The three serial replications are in `data/timing/`. Run `python -B scripts/check_eligibility.py` to verify the tightest target at 13 and 49 common output times.

Table S4 covers 32 distinct node-count and time-resolution pairs. Green uses 24 pairs and factorized FD uses all 32, yielding 56 configurations. The three serial sessions in `data/timing/` are additional replications with 1,344 measured runs. Keep these, the original measurements, and the separate timing records in `data/exports/timing.csv` distinct.

    python -B scripts/verify_timing.py
    python -B scripts/check_eligibility.py

The first command uses the Python standard library to verify recorded hashes and schedules and regenerate three summary files in temporary storage. [The timing guide](../data/timing/README.md) describes the protocol and fresh measurements. The second command uses NumPy and SciPy to recheck the tightest F3/D4 target at the original 13 and all 49 common times without benchmarking.

### Standalone thermal expansion example

    python -B src/thermal_expansion.py --output new-thermal.csv

This independent example writes 480 thermal strain values for an Alloy 617 shaft and a graded Alloy 617–800H hub. Each member has 80 radial nodes at 400, 600 and 800 °C, relative to 20 °C. The [utility](../src/thermal_expansion.py) cites the coefficient table. Tables 3 and 4 use the separate AA2124 and SiC material inputs.

## Independent verification, controls and Tables S6 and S7

**Independent checks.** In `data/revision-export/`, the files `ritz-pressures.csv` and `ritz-diagnostics.csv` contain the pressure comparisons. See `loss.csv`, `crossing.csv` and `hub.csv` for pressure losses, the F4 pressure crossing and the two uniform controls. The file `thermal.csv` gives the three axial restraint cases.

**Table S6.** See `data/revision-export/matching.csv` for individual comparisons and `data/revision-export/ranges.csv` for counts and ranges on both grids. Run `python -B data/revision/verify.py new-design` from the repository root.

**Table S7.** Compare the nominal pair in `data/primary/Alloy617-24h.csv` with `data/slope/consistent.csv`. The corrected pair's RK4 checks are in `data/slope/stages.csv`. Run `python -B data/slope/verify_slope.py`. Figure S5 shows the nominal first hour.

    python -B data/checks/check_zrinej.py
    python -B data/checks/check_axial.py

These two checks use the Python standard library. The elastic stress-mode calculation uses the radial powers in Zrinej et al. (2023), DOI 10.4028/p-R5wvlY. The axial check gives sign-change brackets for nine F1/D0 histories at the hub bore. Recovered FE nodal stresses are proxies for the creep-rate sign. The [independent displacement and design calculations](../data/revision/README.md) and [alternative slope check](../data/slope/README.md) use NumPy and SciPy. `data/revision-export/thermal.csv` checks the thermal comparison, including the restrained cases of Table 4.

### Alloy 617 histories for Figure S5 and Table S7

    python -B data/primary/reproduce_24h.py new-primary
    python -B data/primary/plot_alloy24.py data/primary/Alloy617-24h.csv new-panel.png

The first command reads [the published parameters](../data/calibration/calibration.json) and checks four paired histories of 263 times each through 24 h. [The Table S7 guide](../data/slope/README.md) describes the separate slope correction and the archived error summaries. The second plots the additional sensitivity panel, `data/supplement/alloy617-range.png`, with Matplotlib and Pillow. Figure S5 in the paper uses only the nominal first-hour comparison in `data/supplement/alloy617-primary.png`.

`data/primary/Comparison.csv` gives ten common times. `data/primary/F1-D0-full.csv` follows the F1/D0 calculations through one million hours. `data/primary/Alloy617-trials-24h.csv` retains the controls paired with each fit. The two nominal histories already belong to the 757 coupled-fit replays. The remaining six contribute 12,576 additional stages. The alternative slope calculation adds 4,192 more. These sensitivities quantify modeling choices. They do not measure the time to loss of contact in a joint.
