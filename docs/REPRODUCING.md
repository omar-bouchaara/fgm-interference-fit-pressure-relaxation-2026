# Reproducing the study

Run commands from the repository root. The principal R5 pressure histories, input decks, comparison summaries and numerical checks are included. [OPTIONAL.tsv](../manifests/OPTIONAL.tsv) lists the large data files kept outside Git. Use a fresh output directory for each replay. The examples use names beginning with `new-` in the repository root. Git ignores these outputs. Paths you supply on the command line are relative to your current directory unless absolute. Lengths are in mm, pressures in MPa and times in hours unless the column header specifies another unit. Compression gives positive contact pressure.

## Environment

For the offline audit, skip installation and run `python -B verify_data.py`. For the Green solver and field replay, install [NumPy and SciPy](../requirements/solver.txt). [The plotting environment](../requirements/replay.txt) also includes Matplotlib and Pillow. No PDF extraction software is required. The full installation below adds PyMAPDL for model generation and the packages used to collect timings.

Use Python 3.13.18 for the numerical replays. Create a virtual environment with `python -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `. .venv/bin/activate` in a POSIX shell.

~~~console
python -m pip install -r requirements.txt
python -m pip check
python -B reproduce.py check
python -B -m unittest discover -v
~~~

For a quick offline audit without installing packages, use `python -B verify_data.py`. Both check commands validate the same saved data. [FILES.tsv](../manifests/FILES.tsv) covers the payload. [SHA256.json](../manifests/SHA256.json) also covers the index. Preserve line endings when transferring files.

## Choose a calculation

| Goal | Command | Saved result to compare |
| --- | --- | --- |
| Integrate the 20 principal fits | `python -B scripts/verify_histories.py` | [Pressure matrix](../data/exports/green-pressure-matrix.csv) and individual CSVs in `data/histories/` |
| Recompute the literature comparisons | `python -B data/literature/replay.py new-literature` | [Figure 4](../data/section5/esposito.png), [Table 2](../data/section5/table2-literature.csv) and [Table S5](../data/section5/chen-comparison.csv) |
| Recover pressures and stresses with the 54 optional NPZ files | `python -B data/ce/replay.py new-ce` | [CE metrics](../data/ce-export/metrics.csv) and Tables S2–S3 |
| Verify the independent displacement formulation and controls | `python -B data/revision/verify.py new-design` | [Design studies](../data/revision/README.md), including Table S6 |
| Compare the two adapted Chen hub histories | `python -B src/cylinder_mechanics.py --chen` | [Section 5.1.5 stress differences](CHECKS.md#adapted-chen-comparison) |
| Check the 24-hour Alloy 617 comparison | `python -B data/slope/verify_slope.py` | [Table S7 inputs](../data/slope/README.md) |
| Verify Table S4 against the three Python 3.13.18 session logs | `python -B scripts/verify_timing.py` | [Table S4 and calculation steps](../data/timing/README.md), [selected grids](../data/timing/selected.csv) and [all candidates](../data/timing/candidates.csv) |

See [CHECKS.md](CHECKS.md) for the trial-pressure audits, individual benchmark commands, warm timings and source qualifications. The literature comparisons use the supplied numerical values. The material calculations use the [Ryu coupon results](../data/studies/aa2124-ryu-figure5.csv) and [Rajan composition profile](../data/studies/aa2124-rajan-figure7.csv). All four series are in physical units and can be checked offline.

The Alloy 617 replays use the supplied fitted parameters. The standard audit checks all four parameter sets, the 15 reported slope records and the three holdout rows. It compares the six shared slopes and the six nominal holdout errors with their corresponding calibration entries. The corrected holdout errors have one source in the package. The audit checks their file digest and requires finite, nonnegative values.

## Optional records

The [v1.0.0 database](../README.md#optional-field-data) contains the original R5 numerical archive. To keep the download outside your checkout, pass its path to the extractor.

~~~console
python -B scripts/extract_r5.py /path/to/fgm-interference-fit-creep-results-v1.0.0.sqlite
python -B verify_data.py --full
~~~

The extractor reads SQLite in read-only mode and checks both SHA-256 digests before restoring the files under `data/`. It keeps identical files and stops if any existing file differs.

| File | SHA-256 |
| --- | --- |
| `fgm-interference-fit-creep-results-v1.0.0.sqlite` | `5df83c31e3836c60aa19f62512d33c838ce6329fa07629e650aed1d95815b585` |
| Embedded `r5-numerical-data.zip` | `f424b7421859a2ab649c03f619076b8082d65a3992440abe58614717ce835600` |

If you already have the matching ZIP, extract it into `data/` and run the full check. A standard checkout supports the checks above except for the raw CE field replay. To replay those fields, supply the 54 listed NPZ files in `data/ce/`. The remaining three optional CSVs are the full CE pressure export, the selected 129-node histories and the timing reference. The timing code can regenerate the latter in memory. With all 57 files in their listed locations, `python -B verify_data.py --full` checks their digests and validates the additional records.

## Keep the contact models separate

| Model | F4/D2 at 80 nodes and 144 steps | Use |
| --- | --- | --- |
| Constraint equations (CE) | [16.9617 MPa](../data/mapdl-ce/mapdl_F4_D2_N80_M144_pressure.csv) | Figure 2 uses [this input deck](../archive/mapdl-ce/F4_D2_N80_M144.inp). [All 22 CE inputs](../archive/mapdl-ce/) are archived together. |
| Unilateral contact | 16.9434 MPa | [Indexed histories](../data/exports/pressure_history_index.csv) and [solver warnings](../data/unilateral/log-flags.csv) document the separate contact study. |

Use this command to write the 22 **unilateral** input decks with PyMAPDL. It runs without launching MAPDL.

~~~console
python -B src/mapdl_solver.py --write-inputs new-decks
~~~

Run each input deck in its own empty directory with licensed Ansys Mechanical APDL. Each writes common output filenames. For the published CE comparisons, use the supplied CE files. The [field replay](../data/ce/README.md) explains the recovered components and output times.

## Source versions and archived programs

Use [src/creep_solver.py](../src/creep_solver.py) for new calculations. The R5 methods are `green`, `strong2` and `strong2_factorized`. The two finite-difference methods use second-order spatial differences. Earlier shooting methods are unsupported.

* **Field replay.** Run [data/ce/replay.py](../data/ce/replay.py). Its local copy of the solver is byte-identical to the one in `src/` and preserves the archived field checksums. Use the copy in `src/` for SQLite output.
* **Timings.** Run [data/timing/run_flat.py](../data/timing/run_flat.py) for new measurements. The original `data/timing/serial_timing.py` requires a separate database and directory layout. The three recorded sessions use its checksum to identify the program that collected them.
* **Literature comparisons.** [data/literature/replay.py](../data/literature/replay.py) uses the revised modules in `src/`. The [benchmark guide](CHECKS.md) explains how the earlier source hashes relate to the supplied results.

## Optional research driver

For a new, computationally intensive unilateral study with a licensed solver, use `python -B reproduce.py build --database new-study.sqlite`. Check that database with `python -B reproduce.py check --database new-study.sqlite`. The older `prepare-s3-ce` and `export-section5` paths require a separately supplied CE database. They are outside the R5 replay workflow. The default offline checks work without a database.
