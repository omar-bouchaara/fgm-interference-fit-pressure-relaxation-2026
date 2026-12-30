"""Rebuild timing summaries from the logs in a temporary directory."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
src = root / "data/timing"
if not __debug__:
    raise SystemExit("Run without optimization so that schedule checks are enabled.")
subprocess.run([sys.executable, "-B", str(root/"scripts/verify_histories.py"), "--hashes-only"], check=True)
solver = hashlib.sha256((root/"src/creep_solver.py").read_bytes()).hexdigest()
for i in (1, 2, 3):
    if json.loads((src/f"session-{i}.json").read_bytes())["solver_sha256"] != solver:
        raise SystemExit("Solver checksum mismatch")
with tempfile.TemporaryDirectory() as directory:
    subprocess.run([sys.executable, "-B", str(src/"summarize.py"), directory], check=True)
    for name in ("selected.csv", "candidates.csv", "blocks.csv"):
        if (Path(directory)/name).read_bytes() != (src/name).read_bytes():
            raise SystemExit("Summary mismatch for "+name)
        print("Regenerated", name, "byte for byte")
