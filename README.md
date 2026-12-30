# Contact-pressure relaxation in functionally graded interference fits

Computational companion to **A Semi-Analytical Green/RK4 Method for Contact-Pressure Relaxation in Functionally Graded Interference Fits**, accepted by *Applied Mechanics*.

The [results guide](data/README.md) maps the [main paper](data/README.md#main-paper) and [supplement](data/README.md#supplement) to their figures, input data and checks. Version 1.0.0 documents creep-induced pressure relaxation in revision R5 and includes 20 Green/RK4 pressure histories, five reference histories and 54 constrained-interface comparisons.

[Table S4](data/timing/README.md) reports the three Python 3.13.18 timing sessions for F3/D4. The guide lists all eight results and shows how to reproduce them from the archived runs.

## Quick check

Run this command from the repository root with Python 3.13 or 3.14. It uses only the standard library and the included code.

~~~console
python -B verify_data.py
~~~

The check verifies [file sizes and descriptions](manifests/FILES.tsv), [SHA-256 digests](manifests/SHA256.json), study counts, selected supplementary tables and serial timing summaries. You can run it offline without a database or Ansys installation.

## Choose an installation

Use a Python 3.13 virtual environment for numerical work. Each row includes the packages from the preceding row. Choose one command.

| Goal | Install | First run |
| --- | --- | --- |
| Integrate all 20 Green histories | `python -m pip install -r requirements/solver.txt` | `python -B scripts/verify_histories.py` |
| Reproduce plots and literature comparisons | `python -m pip install -r requirements/replay.txt` | `python -B data/literature/replay.py new-literature` |
| Run the full tests, export MAPDL inputs or measure timings | `python -m pip install -r requirements.txt` | `python -B -m unittest discover -v` |

The repository supplies the extracted literature values. The plotting tools render figures and compare them with saved results. See [Reproducing the study](docs/REPRODUCING.md) for environment details and [Numerical checks](docs/CHECKS.md) for individual comparisons.

## MAPDL models

[The PyMAPDL driver](src/mapdl_solver.py) builds the unilateral contact model in Python. To export a standalone input with the full installation, run

~~~console
python -B src/mapdl_solver.py --config F1_D0_N80_L24 --write-input new-unilateral.inp
~~~

PyMAPDL is a third-party package. Exporting an input requires no solver license. Solving a new finite-element model requires licensed Ansys Mechanical APDL.

The [archived inputs](archive/README.md) use constraint equations (CE). Figure 2 uses the [archived F4/D2 input](archive/mapdl-ce/F4_D2_N80_M144.inp). The two models can share a case name while producing different pressures. See [the model comparison](docs/REPRODUCING.md#keep-the-contact-models-separate).

## Optional field data

Download [`fgm-interference-fit-creep-results-v1.0.0.sqlite` from the v1.0.0 release](https://github.com/omar-bouchaara/fgm-interference-fit-pressure-relaxation-2026/releases/tag/v1.0.0) and place it beside `verify_data.py`. The database includes the Table 1 creep parameters, solver histories and [57 optional files](manifests/OPTIONAL.tsv).

Run these commands with Python 3.13 or 3.14. The [extraction script](scripts/extract_r5.py) checks the database checksum and restores 54 field arrays and three CSVs under `data/`. Both commands use only the standard library and the included code.

~~~console
python -B scripts/extract_r5.py
python -B verify_data.py --full
~~~

To replay the constrained-interface comparisons, install the solver packages and run `python -B data/ce/replay.py new-ce`. See the [data instructions](docs/REPRODUCING.md#optional-records) for checksums and other download locations.

## Citation and reuse

Please cite the accepted article using [CITATION.cff](CITATION.cff). The original code uses the [MIT License](LICENSE) and the authors’ original numerical data use [CC BY 4.0](DATA-LICENSE.md). Third-party material retains its own terms.
