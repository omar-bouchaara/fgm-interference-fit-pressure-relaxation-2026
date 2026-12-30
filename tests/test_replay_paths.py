"""Check timing inputs and diagnostic counters without running a benchmark."""
from contextlib import chdir
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class TimingDriverTests(unittest.TestCase):
    def test_schedule_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), patch.dict(os.environ):
            driver = runpy.run_path(str(ROOT / "data/timing/run_flat.py"))
            self.assertEqual(driver["root"], ROOT)
            schedule = driver["resolve_schedule"](Path("data/timing/order.csv"))
            self.assertEqual(schedule, ROOT / "data/timing/order.csv")
            for session in (1, 2, 3):
                rows, cases = driver["read_schedule"](schedule, session)
                self.assertEqual((len(rows), len(cases)), (448, 56))
            self.assertEqual(driver["resolve_schedule"](Path("custom.csv")),
                             Path.cwd() / "custom.csv")

    def test_per_call_cpu_diagnostics(self):
        with patch.dict(os.environ):
            percentages = runpy.run_path(str(ROOT / "data/timing/run_flat.py"))["cpu_percentages"]
        self.assertEqual(percentages(3, 1, 2), (75, 25))
        self.assertEqual(percentages(0, 1, 0), (0, 0))
        self.assertEqual(percentages(1, 0, 1), (100, 0))
        for deltas in ((0, 0, 0), (-1, 2, 0), (7, -6, 3), (14, -15, 8),
                       (1, 2, -1), (float("inf"), 1, 0), (1, 0, float("nan"))):
            with self.subTest(deltas=deltas):
                self.assertEqual(percentages(*deltas), ("", ""))


if __name__ == "__main__":
    unittest.main()
