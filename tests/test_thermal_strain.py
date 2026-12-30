import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from src import creep_solver as solver
from src import results_db


def lame_unit_field(body):
    """Plane-strain Lamé solution for unit interface pressure, with homogeneous E."""
    ri, ro = body.ri, body.ro
    pi, po = (0, 1) if body.k == 0 else (1, 0)
    a = (pi*ri**2 - po*ro**2) / (ro**2 - ri**2)
    b = (pi-po)*ri**2*ro**2 / (ro**2 - ri**2)
    r = body.r
    displacement = (1+solver.NU)/solver.E0 * ((1-2*solver.NU)*a*r + b/r)
    stress = np.array([a-b/r**2, a+b/r**2, np.full_like(r, 2*solver.NU*a)])
    return displacement, stress


class InitialThermalStrainTests(unittest.TestCase):
    def test_uniform_strain_against_plane_strain_lame_solution(self):
        for shaft, hub in [(0, 0), (1e-4, 0), (0, 1e-4), (1e-4, 1e-4)]:
            with self.subTest(shaft=shaft, hub=hub):
                fit = solver.Fit(1, solver.DESIGNS[0], 32, initial_thermal_strain=(shaft, hub))
                fields = [lame_unit_field(b) for b in fit.bodies]
                compliance = fields[1][0][0] - fields[0][0][-1]
                delta_hot = solver.DELTA + (1+solver.NU)*(shaft*fit.bodies[0].ro - hub*fit.bodies[1].ri)
                pressure = delta_hot / compliance
                p, u, stress = fit.recover(np.zeros((2, 3, 32)))
                self.assertAlmostEqual(fit.hot_interference_mm, delta_hot, places=14)
                self.assertAlmostEqual(p, pressure, places=11)
                for k, strain in enumerate((shaft, hub)):
                    expected_u = pressure*fields[k][0] + (1+solver.NU)*strain*fit.bodies[k].r
                    expected_stress = pressure*fields[k][1]
                    expected_stress[2] -= solver.E0*strain
                    np.testing.assert_allclose(u[k], expected_u, rtol=0, atol=2e-14)
                    np.testing.assert_allclose(stress[k], expected_stress, rtol=0, atol=2e-11)

    def test_graded_profiles_converge_against_independent_displacement_solver(self):
        errors = []
        for n in (96, 192):
            x = np.linspace(0, 1, n)
            profile = (8e-5*(1+x+x*x), 4e-5*(1+0.25*x*x))
            case = dict(family=4, design=solver.DESIGNS[2], N=n, initial_thermal_strain=profile)
            green = solver.run(**case)
            fd = solver.run(**case, method="strong2_factorized")
            errors.append(np.array([np.max(abs(green[key]-fd[key])) for key in ("p", "u", "stress")]))
            self.assertEqual(len(green["p"]), 145)
            self.assertLess(green["max_traction"], 1e-10)
            self.assertLess(green["max_compat"], 1e-13)
            np.testing.assert_array_equal(green["creep"][0], 0)
        # Second-order FD should approach the Green fields throughout the hold.
        self.assertTrue(np.all(errors[1] < errors[0]/3), errors)
        self.assertTrue(np.all(errors[1] < [0.02, 1e-5, 0.05]), errors)

    def test_zero_profile_reproduces_default_history(self):
        case = dict(family=4, design=solver.DESIGNS[2], N=32)
        baseline = solver.run(**case)
        explicit = solver.run(**case, initial_thermal_strain=(np.zeros(32), 0.0))
        for key in ("p", "u", "stress", "creep", "hot_interference_mm"):
            np.testing.assert_array_equal(explicit[key], baseline[key])

    def test_input_profiles_and_negative_initial_pressure(self):
        for bad in [(np.nan, 0), (0, np.inf), (0, np.zeros(15)), (True, 0), (0,), np.array(1)]:
            with self.subTest(profile=bad), self.assertRaises(ValueError):
                solver.Fit(1, solver.DESIGNS[0], 16, initial_thermal_strain=bad)
        with self.assertRaisesRegex(RuntimeError, "Invalid committed state"):
            solver.run(1, solver.DESIGNS[0], N=16, initial_thermal_strain=(0, 1e-3))

    def test_working_database_and_npz_preserve_the_input_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "working.sqlite"
            out = Path(folder) / "run.npz"
            case = dict(N=16, samples=2, database=db)
            baseline = solver.run(**case)
            profile = (8e-5, np.linspace(0, 6e-5, 16))
            hot = solver.run(**case, initial_thermal_strain=profile,
                             creep_option=11, crossover_hours=(0.25, 1))
            with closing(sqlite3.connect(db)) as conn:
                rows = conn.execute("SELECT run_id,count(*) FROM solver_initial_thermal_strain GROUP BY run_id")
                self.assertEqual(rows.fetchall(), [(hot["run_id"], 32)])
            self.assertNotEqual(hot["run_id"], baseline["run_id"])
            results_db.export_npz(db, out, run_id=hot["run_id"])
            with np.load(out) as archive:
                for key in ("r", "p", "initial_thermal_strain", "creep_option", "crossover_hours",
                            "u", "stress", "creep"):
                    np.testing.assert_array_equal(archive[key], hot[key])
