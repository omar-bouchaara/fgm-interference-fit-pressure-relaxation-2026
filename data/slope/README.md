# Table S7. Alloy 617 pressure sensitivity

The two model pairs quantify how the slope correction changes the predicted pressure over 24 hours. Figure S5 shows the nominal first hour. The tensile tests provide material properties. The contact pressures are model predictions.

## Verify the results offline

Run the following command from the repository root after installing the [numerical environment](../../requirements.txt).

~~~console
python -B data/slope/verify_slope.py
~~~

The script reads the nominal parameters from [Fitting-sensitivity.csv](../primary/Fitting-sensitivity.csv), applies the published slope correction and runs the Green/RK4 solver. It checks both pairs at 263 saved times against the [nominal results](../primary/Alloy617-24h.csv) and [corrected results](consistent.csv). It also checks the corrected [trial minima](stages.csv). Relative and absolute tolerances are 2 × 10⁻¹¹.

The default command writes no files. Add `--output new-slope` to save the recomputed `consistent.csv` and `stages.csv` in a new folder. For the four nominal and sensitivity protocols, run `python -B data/primary/reproduce_24h.py new-primary`.

## Pressure results

| Identification | 1 h secondary → combined (MPa) | Reduction | 24 h secondary → combined (MPa) | Reduction |
|---|---|---:|---|---:|
| Nominal | 15.414 → 15.028 | 2.50% | 8.840 → 8.756 | 0.95% |
| Slope-corrected | 15.762 → 14.993 | 4.87% | 9.199 → 9.012 | 2.04% |

Each percentage uses the paired secondary pressure as denominator, with unrounded pressures. At 1 h the alternative combined pressure changes by −0.034 MPa while its secondary control changes by +0.348 MPa. From the 0.1 h fitting anchor onward, peak stresses in the two nominal histories remain below the lowest coupon stress of 45 MPa at every saved time. The maximum is 38.53 MPa. The final output at 24 h is later than the shortest coupon record of 17.247 h.

## Archived material results and attribution

The original 900 °C Alloy 617 tensile records are credited to ANL/NDMAS and distributed by yutseny in [Zenodo v1.0.0 (2026), DOI 10.5281/zenodo.23867896](https://doi.org/10.5281/zenodo.23867896). The associated study is by Yi, Zhang, Messner, Chen and Rollett. The [calibration summary](../calibration/calibration.json) records the fitted values, source revision and source digests.

The stress exponent is 4.991093 for both laws. The nominal and corrected rates at 60 MPa are 0.00357634 and 0.00297169 h⁻¹, respectively. The corresponding crossover times are 43.50 and 219.55 seconds.

The [coupon slopes](../primary/Coupon-slopes.csv) and [holdout errors](holdouts.csv) are stored results. Each holdout row gives the root mean square error in microstrain when the specified stress is omitted. At 75 MPa the nominal error rises from 302 to 1,534 microstrain with the primary term. The corrected error rises from 818 to 1,528. Only the 60 MPa omission tests interpolation in stress.

Run `python -B verify_data.py` to check file digests and values shared between the stored summaries. Independently estimating the original fit or holdout errors would require the underlying measurements. The pressure replay uses only the published parameters.

## Trial accounting

The model uses total plane strain, 160 nodes per member, radii 25 and 50.020 mm for the shaft and 50 and 100 mm for the hub, E = 149 GPa, ν = 0.30 and the same 900 °C law in both members. The dynamic modulus at 900 °C comes from [Special Metals, INCONEL alloy 617, Table 4](https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-617.pdf). Secondary controls set t_c to zero. The solver uses two RK4 substeps in √t per interval between 263 saved times. For each history the program separates the initial and saved states from 262 × 2 × 4 = 2,096 stage pressures and verifies positivity. In stages.csv, combined = 0 denotes secondary and 1 denotes combined. Substeps and stages are numbered from one. The slope-corrected pair adds 4,192 positive stage pressures with a minimum of 9.01208214 MPa. The nominal replay repeats existing histories and adds no trials to the published counts.
