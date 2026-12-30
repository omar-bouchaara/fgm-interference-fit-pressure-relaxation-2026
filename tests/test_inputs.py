"""Exercise input errors on disposable files without touching the release data."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class InputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def copy(self, *names):
        for name in names:
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)

    def rejected(self, expected, *args):
        result = subprocess.run([sys.executable, "-B", *args], cwd=self.work,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(expected, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_truncated_figure4_rows(self):
        shared = "data/section5/esposito-markers.csv"
        self.copy("data/checks/check_esposito.py", "data/checks/esposito-markers.csv",
                  "data/checks/esposito-green.csv", shared)
        rows = (self.work / shared).read_bytes().splitlines()
        for case in (b"C", b"D"):
            with self.subTest(case=case):
                damaged = rows.copy()
                index = next(i for i, row in enumerate(rows) if row.startswith(case + b","))
                damaged[index] = rows[index].rsplit(b",", 1)[0]
                (self.work / shared).write_bytes(b"\n".join(damaged))
                self.rejected("section5/esposito-markers.csv", "data/checks/check_esposito.py")

    def test_empty_axial_files(self):
        self.copy("data/checks/check_axial.py")
        for name in ("data/checks/F1-D0-hub-bore.csv", "data/checks/axial-crossings.csv"):
            with self.subTest(file=name):
                (self.work / name).write_bytes(b"")
                self.rejected(Path(name).name, "data/checks/check_axial.py")
                self.copy(name)

    def test_empty_material_files(self):
        self.copy("reproduce.py")
        shutil.copytree(ROOT / "src", self.work / "src", ignore=shutil.ignore_patterns("__pycache__"))
        (self.work / "data/studies").mkdir(parents=True)
        for name in ("data/studies/aa2124-rajan-figure7.csv", "data/studies/aa2124-ryu-figure5.csv"):
            with self.subTest(file=name):
                (self.work / name).write_bytes(b"")
                self.rejected(Path(name).name, "reproduce.py", "build-section5",
                              "--database", "temporary.sqlite")
                self.assertFalse((self.work / "temporary.sqlite").exists())
                self.copy(name)

    def test_invalid_manifest_and_payload(self):
        self.copy("verify_data.py", "src/r5_checks.py", "src/supplement_checks.py")
        manifest = self.work / "manifests/SHA256.json"
        manifest.parent.mkdir()
        manifest.write_bytes(b"")
        self.rejected("SHA256.json", "verify_data.py")
        manifest.write_text(json.dumps({"manifests/FILES.tsv": "0" * 64}), encoding="utf-8")
        self.rejected("Missing file: manifests/FILES.tsv", "verify_data.py")
        (self.work / "manifests/FILES.tsv").write_bytes(b"")
        self.rejected("Checksum mismatch for manifests/FILES.tsv", "verify_data.py")

    def test_missing_and_corrupt_fields(self):
        self.copy("data/ce/replay.py", "data/ce/SHA256.json")
        self.rejected("OPTIONAL.tsv", "data/ce/replay.py", "output")
        for name in json.loads((self.work / "data/ce/SHA256.json").read_bytes()):
            if name.endswith(".npz"):
                (self.work / "data/ce" / name).touch()
            else:
                self.copy("data/ce/" + name)
        self.rejected("Checksum mismatch for data/ce/", "data/ce/replay.py", "output")
        self.assertFalse((self.work / "output").exists())
