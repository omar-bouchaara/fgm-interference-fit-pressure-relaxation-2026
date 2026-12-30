# Table S4. F3/D4 run times

Table S4 uses three consecutive sessions on one machine with Python 3.13.18, NumPy 2.5.4, SciPy 1.18.1 and single-threaded OpenBLAS. Each session measured 24 Green/RK4 and 32 factorized finite-difference (FD) configurations. One first pass and seven warm runs per configuration gave 448 measurements per session and 1,344 in total.

## Times in seconds

`N` is the number of radial nodes per wall. `Md` is the number of time divisions per decade. Each session column gives the median of seven warm runs on the indicated grid. The last two columns give the median of the three session medians and the median of the three first-pass times, respectively.

| Target (%) | Method | N/Md | Session 1 | Session 2 | Session 3 | Warm median | First-pass median |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Green/RK4 | 20/2 | 0.0514 | 0.0511 | 0.0531 | 0.0514 | 0.0547 |
| 1 | Factorized FD | 40/2 | 0.0305 | 0.0270 | 0.0252 | 0.0270 | 0.0299 |
| 0.1 | Green/RK4 | 20/4 | 0.0993 | 0.0987 | 0.1001 | 0.0993 | 0.1037 |
| 0.1 | Factorized FD | 120/4 | 0.0669 | 0.0602 | 0.0664 | 0.0664 | 0.0667 |
| 0.01 | Green/RK4 | 40/8 | 0.2119 | 0.2080 | 0.1947 | 0.2080 | 0.2049 |
| 0.01 | Factorized FD | 300/8 | 0.1577 | 0.1534 | 0.1549 | 0.1549 | 0.1533 |
| 0.001 | Green/RK4 | 80/8 | 0.2209 | 0.2249 | 0.2248 | 0.2248 | 0.2291 |
| 0.001 | Factorized FD | 900/8 | 0.3091 | 0.3126 | 0.3265 | 0.3126 | 0.3091 |

Factorized FD was faster in all three sessions at 1%, 0.1% and 0.01%. Green/RK4 was faster in all three sessions at 0.001%. These comparisons apply to the tested grids and hardware.

## Reproduce Table S4

From the repository root, run `python -B scripts/verify_timing.py`. The script checks the archived logs and regenerates the three summary files in temporary storage. To keep a copy of the regenerated files, run `python -B data/timing/summarize.py new-summary`.

1. Start with [session 1](session-1.csv), [session 2](session-2.csv) and [session 3](session-3.csv). For each configuration in each session, keep the first-pass `wall_s` separately and take the median of the seven warm `wall_s` values. [candidates.csv](candidates.csv) records these as `cleared_s` and `warm_median_s`.
2. For each method and target, keep grids whose `pressure_pct` and `stress_pct` both meet the target. Select the grid with the lowest median of its three `warm_median_s` values. The error comparison uses 13 common output times.
3. Read `N`, `Md`, `S1_fixed_s`, `S2_fixed_s`, `S3_fixed_s` and `median_s` from [selected.csv](selected.csv). The `best` columns allow a different grid in each session and serve a separate comparison.
4. Match `method`, `N` and `Md` in [candidates.csv](candidates.csv) and take the median of the three `cleared_s` values for the first-pass column. Round all times to four decimal places after computing the medians.

The [numerical checks](../../docs/CHECKS.md#timing-records) also test the two grids selected at 0.001% against 49 common output times.

## Earlier measurements

The [November measurements](../supplement/Table-S4-original-timings.csv) and their [copy with shorter column names](../checks/timing-historical.csv) document the earlier version of Table S4. The [December rebuild](../exports/timing.csv) is a separate run. The revised table uses only the three sessions above.

## Collect new timings

For fresh measurements, the driver checks that a single-threaded BLAS pool is visible. On Windows it also reads the active power scheme with `powercfg`. Install psutil 7.2.2 and threadpoolctl 3.6.0 in addition to NumPy 2.5.4 and SciPy 1.18.1. From the repository root, run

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
