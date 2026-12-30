# Serial F3/D4 replication

The three sessions test the sensitivity of the matched-error cost comparison to repeated measurements on one machine. The original measurements in Table S4 are in [the timing file](../supplement/Table-S4-original-timings.csv). The [December rebuild](../exports/timing.csv) and these three serial sessions are independent records.

## Reproducing the numbers

From the repository root, run `python -B data/timing/summarize.py new-summary`. This standard-library script verifies the registered schedule, raw hashes and runtime thread counts, then regenerates `blocks.csv`, `candidates.csv` and `selected.csv`. Each candidate has a cache-cleared time, a seven-run warm median and its observed range per session. Columns ending in `fixed_s` use the same selected grid across sessions. Columns containing `best` allow the grid to vary by session. Selection requires both errors to be at or below the target. Take the median of the three session medians for each eligible candidate before selecting the fastest grid for each method.

For fresh measurements, the driver checks that a single-threaded BLAS pool is visible. On Windows it also reads the active power scheme with `powercfg`. Install psutil 7.2.2 and threadpoolctl 3.6.0 in addition to NumPy 2.5.4 and SciPy 1.18.1. The recorded runtime used Python 3.13.18. From the repository root, run

    python -B data/timing/run_flat.py data/timing/order.csv new-timing

The driver reads the timing targets from `data/exports/timing.csv` and the baseline pressure from `data/references/reference.csv`. The optional `data/timing/reference-49.csv` supplies normal stresses at every 24th baseline output, including assembly. When absent, the loader regenerates those states from the 513-node Green baseline in memory. Member 1 is the shaft and member 2 is the hub. The timing comparison takes every fourth state for its 13 common outputs. The separate `scripts/check_eligibility.py` tests both the 13 and the 49 common outputs.

Choose a new output folder. To check a fresh run, copy summarize.py and order.csv there beside the six session logs. Save a copy of run_flat.py as serial_timing.py there so the checker can verify the new program hash. Leave the original serial_timing.py unchanged in data/timing/. It records the measurement program used with the original research data. The session JSON files identify the libraries and hardware detected. Exact times will vary.

## Reading the observations

- One process ran at a time, with a new Python process for each session and 20 s between processes. Before timing, the driver imported the libraries, primed both solver paths, checked BLAS thread counts and sampled whole-machine load. Each session sought three consecutive two-second samples at or below 15% CPU. The [archived program](serial_timing.py) specifies the sampling interval. The logs preserve the readings, power status and operating system data without individual sample durations. There was no concurrent solver, document build, data packaging or other computation launched for this project.
- Each session measured 56 configurations in one randomized cache-cleared pass and seven shuffled warm blocks. The order was fixed in advance. The numerical test compared the two error measures with the recorded values at all 56 configurations in each first pass using absolute and relative tolerances of 1e-9. The recorded error columns repeat those first-pass values for identical warm configurations. No observations were removed.
- The primary elapsed time (`wall_s`) comes from the solver. It covers setup, integration and in-memory histories. Outer elapsed and process CPU times bracket the function call and are diagnostic. Error calculations and disk writes are outside those intervals. Green spline operators were cleared before each first-pass call and precomputed for all six Green grids before the warm blocks. FD factorization was repeated for each call and reused within it.
- The estimate of other work is the positive part of the difference between system busy CPU time and measured process CPU time, divided by total logical CPU time in the call intervals. The block calculation sums the counters before applying this formula. Short calls are sensitive to timer resolution. This estimate does not identify the source of background activity. Reported clock frequency is an operating system reading. Temperature and core placement were uncontrolled.

## Interpreting the CPU readings

Use `wall_s` for the timing comparisons. For background CPU estimates use the 21 warm blocks in [blocks.csv](blocks.csv) (blocks 1–7 of each session). Their estimates range from 6.93% to 10.65%.

The historical session CSVs preserve the original per-call diagnostics. CPU counter differences over short calls produced 25 `system_busy_pct` values and 17 `other_cpu_est_pct` values outside 0–100%. One call lacks both readings. Treat out-of-range or empty values as unavailable. These diagnostic columns play no part in ranking configurations or computing wall-time medians. For fresh measurements [run_flat.py](run_flat.py) leaves both per-call fields empty when the CPU counters give an invalid interval. Block estimates use accumulated counters.
