"""Compare a force-free hub and a restrained hub on a fixed shaft."""
from unittest.mock import patch

import numpy as np
import creep_solver as solver


class FreeHubFit(solver.Fit):
    """One uniform hub axial strain, chosen from zero hub axial resultant."""

    def __init__(self, design, nodes, family=1):
        super().__init__(family=family, design=design, N=nodes)
        shaft, hub = self.bodies
        self.area = np.pi * (hub.ro**2 - hub.ri**2)
        self.hub_E = 2 * (1 + solver.NU) * hub.mu

        # The unit axial strain mode at fixed radial tractions has displacement
        # -nu*r in the hub and adds E to sigma_z only. The following extra
        # pressure per unit strain restores radial interface compatibility.
        dp = solver.NU * hub.ri / self.Kel
        self.dp = dp
        self.du = dp * np.stack((shaft.unit_u, hub.unit_u))
        self.du[1] -= solver.NU * hub.r
        self.ds = dp * np.stack((shaft.unit_s, hub.unit_s))
        self.ds[1, 2] += self.hub_E

        # Integrate stresses over the undeformed annular cross-section using
        # the production solver's not-a-knot spline quadrature on r*sigma_z.
        basis = np.eye(nodes) * hub.r
        self.force_weights = 2 * np.pi * solver.Spline(hub.r, basis).integral_nodes()[:, -1]
        self.force_per_strain = self.force_weights @ self.ds[1, 2]
        self.max_axial_force = 0.0
        self.min_pressure = np.inf

    def recover(self, eps):
        self.calls += 1
        p, u, stress = self.green(eps)
        eta = -(self.force_weights @ stress[1, 2]) / self.force_per_strain
        p += self.dp * eta
        u += self.du * eta
        stress += self.ds * eta
        self.min_pressure = min(self.min_pressure, p)
        self.max_axial_force = max(self.max_axial_force, abs(self.force_weights @ stress[1, 2]))
        return p, u, stress


def elastic_pressures():
    """Closed-form Lame compliances at the two distinct interface radii."""
    (a, b), (c, d) = solver.RADII
    nu, young = solver.NU, solver.E0
    shaft = b * (1 + nu) * ((1 - 2 * nu) * b**2 + a**2) / (young * (b**2 - a**2))
    hub_fixed = c * (1 + nu) * (d**2 + (1 - 2 * nu) * c**2) / (young * (d**2 - c**2))
    hub_free = c * ((1 + nu) * d**2 + (1 - nu) * c**2) / (young * (d**2 - c**2))
    return solver.DELTA / (shaft + hub_fixed), solver.DELTA / (shaft + hub_free)


def compare(design, nodes, divisions, family=1):
    settings = dict(family=family, design=design, N=nodes, steps=divisions * solver.DECADES)
    fixed = solver.run(**settings)
    fit = FreeHubFit(design, nodes, family)
    # Reuse the production integrator with the free-hub stress recovery at
    # every RK4 trial and committed state.
    with patch.object(solver, "Fit", return_value=fit):
        free = solver.run(**settings)
    radial, hoop, axial = np.moveaxis(free["stress"][:, 1], 1, 0)
    eta = (axial - solver.NU * (radial + hoop)) / fit.hub_E + free["creep"][:, 1, 2]
    # Independent force check: radial equilibrium gives the cross-sectional
    # integral of sigma_r + sigma_theta as 2*pi*a_h^2*p for a free exterior.
    # Combining this with axial Hooke's law avoids using recovered sigma_z.
    area_E_weights = fit.hub_E * fit.force_weights
    h_bore = fit.bodies[1].ri
    force_from_boundary = (area_E_weights.sum() * eta[:, 0]
                           - free["creep"][:, 1, 2] @ area_E_weights
                           + 2 * np.pi * solver.NU * h_bore**2 * free["p"])
    checks = {
        "max_hub_axial_force_all_recoveries_N": fit.max_axial_force,
        "max_hub_mean_axial_stress_all_recoveries_MPa": fit.max_axial_force / fit.area,
        "max_hub_axial_strain_spread_committed": np.ptp(eta, axis=1).max(),
        "max_mean_axial_stress_from_boundary_identity_MPa": np.max(abs(force_from_boundary)) / fit.area,
        "final_free_hub_axial_stress_bore_MPa": axial[-1, 0],
        "final_free_hub_axial_stress_exterior_MPa": axial[-1, -1],
        "max_free_compatibility_error_mm": free["max_compat"],
        "max_free_radial_traction_error_MPa": free["max_traction"],
        "min_free_pressure_all_recoveries_MPa": fit.min_pressure,
    }
    assert checks["min_free_pressure_all_recoveries_MPa"] > 0
    assert checks["max_hub_mean_axial_stress_all_recoveries_MPa"] < 1e-11
    assert checks["max_hub_axial_strain_spread_committed"] < 1e-14
    assert checks["max_free_compatibility_error_mm"] < 1e-13
    assert checks["max_free_radial_traction_error_MPa"] < 1e-10
    return fixed["t"], fixed["p"], free["p"], eta[:, 0], checks
