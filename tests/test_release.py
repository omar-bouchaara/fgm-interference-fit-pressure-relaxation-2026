"""Offline checks for the release safeguards and printed-value comparisons."""
import csv
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src import r5_checks, results_db, supplement_checks


class ReleaseTests(unittest.TestCase):
    def test_alloy_summary_consistency(self):
        r5_checks.check_alloy_summaries()

    def test_inconsistent_alloy_results_are_rejected(self):
        original = r5_checks._rows
        for path, field in (("primary/Fitting-sensitivity.csv", "crossover_s"),
                            ("primary/Coupon-slopes.csv", "slope_microstrain_per_h"),
                            ("slope/holdouts.csv", "nominal_combined_ue"),
                            ("slope/holdouts.csv", "consistent_secondary_ue")):
            def altered(name):
                rows = original(name)
                if name == path:
                    rows[-1][field] = "nan" if field.startswith("consistent") else "99999"
                return rows

            with self.subTest(field=field), patch.object(r5_checks, "_rows", altered):
                with self.assertRaises(ValueError):
                    r5_checks.check_alloy_summaries()

    def test_literature_data_columns_and_counts(self):
        root = Path(__file__).resolve().parents[1]
        datasets = {
            "checks/esposito-markers.csv": (20, "time_h FE_MPa Green_MPa Green_minus_FE_MPa"),
            "chen/markers.csv": (143, "figure loading component x_unit x stress_MPa"),
            "studies/aa2124-ryu-figure5.csv": (
                15, "SiC_vol_pct stress_MPa minimum_rate_per_s minimum_rate_per_h"),
            "studies/aa2124-rajan-figure7.csv": (12, "depth_from_outer_edge_mm SiC_vol_pct"),
        }
        for name, (count, fields) in datasets.items():
            with self.subTest(name=name), (root / "data" / name).open(encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                self.assertEqual(next(reader), fields.split())
                rows = list(reader)
                self.assertEqual(len(rows), count)
                self.assertTrue(all(len(row) == len(fields.split()) for row in rows))

    def test_material_tables_match_the_reported_results(self):
        import numpy as np

        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root / "src"), *sys.path]):
            from section5_studies import material_tables
            coupons, opening = material_tables()
        for name, values in (("table3-aa2124-sic.csv", coupons), ("table4-opening.csv", opening)):
            with self.subTest(name=name):
                expected = np.loadtxt(root / "data" / "section5" / name, delimiter=",", skiprows=1)
                np.testing.assert_allclose(values, expected, rtol=1e-11, atol=0, equal_nan=False)

    def test_pymapdl_is_installed_by_default_and_exports_contact_deck(self):
        root = Path(__file__).resolve().parents[1]
        requirements = (root / "requirements.txt").read_text(encoding="utf-8")
        active = [line.partition("#")[0].strip() for line in requirements.splitlines()]
        self.assertEqual(active.count("ansys-mapdl-core==0.74.1"), 1)
        with patch.object(sys, "path", [str(root / "src"), *sys.path]):
            import mapdl_solver
            deck = mapdl_solver.input_deck()
        self.assertIn("ET,2,TARGE169", deck)
        self.assertIn("ET,3,CONTA172", deck)

    def test_release_file_names_are_reserved(self):
        for name in ("paper-data.sqlite", "SECTION5.SQLITE"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                results_db.check_working_database(Path(name))

    def test_supplement_rejects_other_contact_models(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA user_version=6")
            with self.assertRaisesRegex(ValueError, "constraint-equation"):
                supplement_checks.check_supplement(db)

    def test_table_checks_detect_changed_missing_and_duplicate_values(self):
        examples = [("A", 1.2341, 72.1905), ("B", 1.234, 72.19)]
        with tempfile.TemporaryDirectory() as directory, patch.object(
            supplement_checks, "REFERENCE", Path(directory)
        ):
            (Path(directory) / "table.csv").write_text(
                "id,pressure,retention\nA,1.234,72.19\nB,1.234,72.19\n", encoding="utf-8"
            )
            supplement_checks._compare("table.csv", 2, examples)
            for bad in (examples[:1], examples * 2, [examples[0], ("B", 1.236, 72.19)]):
                with self.subTest(rows=bad), self.assertRaises(ValueError):
                    supplement_checks._compare("table.csv", 2, bad)
