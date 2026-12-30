# Axial stress in a graded cylinder

This check examines the difference between the plane-strain solution and the finite-element markers of Chen, Tu, Xuan and Wang (2007), *The Journal of Strain Analysis for Engineering Design*, 42(2), 69–77, DOI 10.1243/03093247JSA237. Page 71 gives the governing equations. The plotted data are on pp. 73–74.

## Reproduce the comparison

Run the two scripts in this folder with Python, NumPy and SciPy. The recorded results used Python 3.13, NumPy 2.5.4 and SciPy 1.18.1. The calculations run offline from [markers.csv](markers.csv).

    python -B check_chen.py
    python -B independent.py

The scripts check the maximum absolute differences on all five panels against the recorded values. The optional flag `--plot` for the second script uses Matplotlib to write `axial-comparison.png` beside the script.

## Physical interpretation

For the radii 10–20 mm, the numerical millimetre convention gives E(r) = 22,000 (r / 1 mm) MPa. The two cases apply 50 MPa at the bore or rim and zero pressure at the other surface. Both use ν = 0.3, n = 3.75 and B = 10⁻¹² MPa⁻³·⁷⁵ h⁻¹. The axial stress rate follows from Eq. (17) at zero total axial strain rate.

    dσz/dt = ν (dσr/dt + dσθ/dt) − M dεzᶜ/dt

All paper predictions use the local modulus M = E(r). In the diagnostic only, M = 22,000 MPa in this axial equation. The elastic initial field and radial equations retain the graded modulus. With constant M the implied axial strain rate is (1 − M/E(r)) dεzᶜ/dt under the stated graded law. This substitution violates total plane strain. At 100 h, the maximum absolute residual strains are 5.06 × 10⁻⁵ under internal pressure and 2.28 × 10⁻⁴ under external pressure. Closer agreement with the plotted axial stresses cannot identify the original authors’ implementation.

## Maximum absolute differences from digitized FE markers in MPa

| Source panel | Points | Graded E(r) | Constant M diagnostic |
|---|---:|---:|---:|
| Fig. 2, radial stress, internal pressure | 29 | 0.127 | 0.149 |
| Fig. 3, hoop stress, internal pressure | 29 | 0.672 | 0.112 |
| Fig. 4, axial stress, internal pressure | 29 | 9.135 | 0.028 |
| Fig. 7, axial stress, external pressure | 31 | 25.389 | 0.047 |
| Fig. 9, axial stress at the bore over time, internal pressure | 25 | 2.121 | 0.223 |

The first four profiles are at 100 h. Table S5 reports a 9.133 MPa axial difference for the Green calculation. The 9.135 MPa value above is from the separate 321-node finite-difference integration in [check_chen.py](check_chen.py). It uses Eqs. (17), (20) and (24), second-order spatial differences and DOP853 time stepping. The [log](results.txt) includes the grid and time-tolerance tests.

[independent.py](independent.py) solves a radial traction and displacement system by Chebyshev collocation in log radius and RK45 time integration. Its [65-node results](independent-results.txt) agree with the 321-node finite-difference maxima within 0.00014 MPa for both modulus choices. Both methods use the same measurements.

## Reference values

[markers.csv](markers.csv) contains 143 stress values from Chen et al. (2007). Figures 2–4 supply the 87 component-specific points in [Table S5’s input data](../section5/chen-markers.csv). Figures 7 and 9 supply 56 additional points for the external-pressure profile and the bore history. The `x` column gives radius in mm for profiles and time in hours for the history. Stress is in MPa.

Run `python -B check_chen.py --markers-only` to check the reference records without running the stress solver.
