# Pressure verification and design controls

From the repository root, run

~~~text
python -B data/revision/verify.py new-output
~~~

Supply a fresh output directory. For a shorter calculation, append `--group ritz`, `--group green` or `--group thermal`. Each invocation uses a new directory. The tested environment used Python 3.13.18, NumPy 2.5.4 and SciPy 1.18.1. No database, network connection or finite-element installation is required. Lengths are in mm, stress and pressure in MPa and time in h unless a column specifies another unit. Pressure is positive in compression.

## Inputs and provenance

The [verification driver](verify.py) uses the 20 Green pressure histories under `data/histories/` and the archived [Green/RK4 solver](../../src/creep_solver.py) and [graded-hub model](../../src/graded_hub.py). The [Ritz calculation](ritz.py) implements a separate displacement formulation developed as a numerical cross-check for this study. Its only numerical inputs from the comparison histories are the output times. It reconstructs the geometry, elastic profiles, creep coefficients and exponent laws directly from the principal cases. This tests numerical consistency under common assumptions. No measured joint pressure history is used.

## Output files and definitions

**Ritz group.** Each wall uses 22 Legendre displacement modes in log radius and 48 Gauss points. A Lagrange multiplier enforces the radial displacement jump. Dividing the radial work weights by the respective reference interface radii gives a common pressure. The creep strains and weighted dissipation are integrated by DOP853 in log(1 + √t), with relative tolerance 5 × 10⁻¹¹ and absolute tolerance 5 × 10⁻¹⁶. The driver also tests 28 modes and 60 points per member in F3/D3 with relative tolerance 2 × 10⁻¹¹.

- `ritz-pressures.csv` pairs all 2,900 Green and Ritz pressures. `ritz-diagnostics.csv` reports each fit’s maximum absolute difference, its time, the maximum relative difference using Green in the denominator, and three Ritz residuals.
- The energy residual is the maximum absolute imbalance of elastic energy plus accumulated dissipation, normalized by the initial elastic energy. Both integrals use the same reference-radius weighting as the weak equations. The jump residual checks compatibility. The loss residual compares pressure loss with the reciprocal work of the unit-pressure stresses on the creep strains divided by total compliance. These are diagnostics of the Ritz integration.

**Green group.** The two grids use 80 nodes per wall and 24 divisions per decade, then 120 and 48. The driver checks all principal pressures on the first grid against the archived files. It modifies only the paired material inputs for the following controls in memory.

- **Table S6.** `matching.csv` gives alternative minus control pressures at 10⁶ h. For either exponent-four control, each alternative matches the pointwise hub rate at the specified stress. Only the hub exponent and its compensating coefficient change. `ranges.csv` summarizes the 20 contrasts at each stress and resolution.
- `loss.csv` separates the free shaft and hub displacement contributions to the pressure loss. The calculation subtracts elastic response along each coupled history and checks the final free motion with the auxiliary solution. `crossing.csv` brackets the sign change of F4/D4 minus F4/D2 on each Green output grid.
- `hub.csv` compares the graded hub with uniform controls matching its bore modulus or initial pressure. The uniform modulus for equal preload is obtained from the plane-strain annular compliance with the same interference, shaft and creep law.

**Thermal group.** `thermal.csv` gives hot and cooled free interference in µm for three axial conditions. The area integral splits at 67.5 mm. Each force-free member has its own zero axial resultant. The pressure-loss fraction is prescribed. The reported minimum yield-strength to modulus ratio is a necessary condition at the restrained shaft bore before creep. Passing this test alone cannot establish elastic admissibility throughout the cycle.

The checks use numerical tolerances because floating-point results can vary across libraries and platforms. The paired history files and reference data remain unchanged.
