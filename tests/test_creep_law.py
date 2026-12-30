"""Check the Section 2 creep law on the analytical, FD and native MAPDL paths."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import creep_solver as solver

# The standalone MAPDL driver also runs directly from src/.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "src"), *sys.path]):
    from src import mapdl_solver


class CreepLawTests(unittest.TestCase):
    def test_option11_integrates_constant_uniaxial_stress_from_zero(self):
        nodes = 12
        crossover = (4.0, 0.25)
        fit = solver.Fit(4, solver.DESIGNS[2], nodes, creep_option=11, crossover_hours=crossover)
        axial = np.linspace(-45.0, 45.0, nodes)
        axial[0] = 0.0
        stress = np.zeros((2, 3, nodes))
        stress[:, 2] = axial
        displacement = np.zeros((2, nodes))
        displacement[1, 0] = solver.DELTA

        # Holding the stress fixed isolates the full time integrator. The
        # exact integral of 1 + sqrt(tc/t) from assembly is t + 2 sqrt(tc*t).
        with patch.object(solver.Fit, "recover", return_value=(1.0, displacement, stress)):
            result = solver.run(4, solver.DESIGNS[2], nodes, steps=12,
                                creep_option=11, crossover_hours=crossover)
        direction = np.array([-0.5, -0.5, 1.0])[:, None]
        t = result["t"]
        rate = fit.rate_from_stress(stress, elapsed_hours=1.0)
        for k, body in enumerate(fit.bodies):
            norton = direction * np.sign(axial) * body.B * abs(axial)**body.n
            expected = (t + 2*np.sqrt(crossover[k]*t))[:, None, None] * norton
            np.testing.assert_allclose(result["creep"][:, k], expected, rtol=2e-13, atol=0)
            np.testing.assert_allclose(rate[k], (1 + np.sqrt(crossover[k]))*norton, rtol=2e-13)

    def test_zero_crossover_reproduces_norton(self):
        for method in ("green", "strong2"):
            with self.subTest(method=method):
                case = dict(family=1, N=16, steps=72, method=method,
                            initial_thermal_strain=(5e-5, 1e-5))
                secondary = solver.run(**case)
                combined = solver.run(**case, creep_option=11, crossover_hours=(0, 0))
                for key in ("t", "creep", "stress", "u", "p"):
                    np.testing.assert_array_equal(combined[key], secondary[key])

    def test_graded_hot_hold_converges_between_solvers(self):
        errors = []
        for n in (24, 48):
            x = np.linspace(0, 1, n)
            case = dict(family=4, design=solver.DESIGNS[2], N=n, steps=72,
                        initial_thermal_strain=(8e-5*(1+x*x), 3e-5*(1+x)),
                        creep_option=11, crossover_hours=(0.25, 9))
            green = solver.run(**case)
            direct = solver.run(**case, method="strong2")
            sparse = solver.run(**case, method="strong2_factorized")
            np.testing.assert_array_equal(direct["t"], green["t"])
            for key in ("p", "stress", "creep", "u"):
                np.testing.assert_allclose(sparse[key], direct[key], rtol=2e-11, atol=1e-9)
            errors.append(np.array([abs(green[key] - direct[key]).max() for key in ("p", "stress")]))
        self.assertTrue(np.all(errors[1] < errors[0]/3), errors)
        self.assertTrue(np.all(errors[1] < [0.12, 0.45]), errors)

    def test_mapdl_layer_cards_and_nodal_thermal_load(self):
        c = mapdl_solver.Configuration(family=4, design=2, nodes=4, steps=12, substeps=2)
        crossover = (0.0, 9.0)
        mapdl = Mock()
        mapdl_solver.graded_materials(mapdl, c, principal=True, thermal=True,
                                     creep_option=11, crossover_hours=crossover)
        tables = iter(mapdl.tb.call_args_list)
        constants = iter(mapdl.tbdata.call_args_list)
        for body, (ri, ro) in enumerate(solver.RADII):
            edges = np.linspace(ri, ro, c.nodes)
            for j, r in enumerate((edges[1:]+edges[:-1])/2):
                mat = 1 + j + body*(c.nodes-1)
                b = 1e-16 * 0.1**(np.log(r/ri)/np.log(ro/ri))
                n = 4.0 if body == 0 else 4.0*(5/4)**(np.log(r/ri)/np.log(ro/ri))
                table = next(tables)
                self.assertEqual(table.args, ("CREEP", mat))
                self.assertEqual(table.kwargs["tbopt"], 10 if body == 0 else 11)
                card = next(constants).args
                expected = (1, b, n, 0) if body == 0 else (1, 3*b, n, -0.5, 0, b, n)
                np.testing.assert_allclose(card, expected, rtol=2e-14, atol=0)
                if body == 1:
                    self.assertEqual(next(constants).args, (7, 0))
                mapdl.mp.assert_any_call("ALPX", mat, 1)
        self.assertEqual(list(tables), [])
        self.assertEqual(list(constants), [])
        profiles = np.linspace(-2e-5, 4e-5, 2*c.nodes).reshape(2, c.nodes)
        mapdl_solver.hold_loading(mapdl, c.nodes, profiles, 11)
        mapdl.tref.assert_called_once_with(0)
        self.assertEqual(mapdl.bf.call_count, 4*c.nodes)
        for body, strain in enumerate(profiles):
            for j, value in enumerate(strain):
                for row in range(2):
                    node = 10000*body + 1 + row*c.nodes + j
                    mapdl.bf.assert_any_call(node, "TEMP", value)

    def test_mapdl_assembly_and_hold_clocks(self):
        c = mapdl_solver.Configuration(family=4, design=2, nodes=4, steps=12, substeps=2)
        model = Mock()
        mapdl_solver.solve_steps(model, c)
        elapsed = []
        for name, args, _ in model.method_calls:
            if name == "rate":
                mode, = args
            elif name == "time":
                time, = args
            elif name == "solve":
                if not elapsed:
                    self.assertEqual(mode, "OFF")
                    origin = time
                    self.assertGreater(origin, 0)
                else:
                    self.assertEqual(mode, "ON")
                elapsed.append(time - origin)
        np.testing.assert_allclose(elapsed, solver.time_grid(c.steps), rtol=1e-14, atol=0)


if __name__ == "__main__":
    unittest.main()
