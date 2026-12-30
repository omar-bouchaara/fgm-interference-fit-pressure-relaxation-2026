"""Compare saved histories with fresh Green/RK4 integrations."""
import argparse, hashlib, json, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cases=[f"F{f}_D{d}" for f in range(1,5) for d in range(5)]
parser=argparse.ArgumentParser()
group=parser.add_mutually_exclusive_group()
group.add_argument("--hashes-only",action="store_true")
group.add_argument("--case",choices=cases)
args=parser.parse_args()
entries=json.loads((root/"manifests/SHA256.json").read_text("utf-8"))
for name,digest in entries.items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
        raise SystemExit("Checksum mismatch for "+name)
print("Verified",len(entries),"file hashes")
if args.hashes_only:
    raise SystemExit(0)
sys.path.insert(0,str(root/"src"))
import numpy as np
import creep_solver as cs
for case in ([args.case] if args.case else cases):
    expected=np.loadtxt(root/"data/histories"/(case+".csv"),delimiter=",",skiprows=1)
    if expected.shape!=(145,2) or not np.isfinite(expected).all():
        raise ValueError(case)
    result=cs.run(int(case[1]),cs.DESIGNS[int(case[4])],N=80,steps=144,method="green")
    actual=np.column_stack((result["t"],result["p"]))
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10,equal_nan=False)
    print(case,"max absolute pressure difference (MPa)",np.max(np.abs(actual[:,1]-expected[:,1])),flush=True)
print("All requested histories passed.")
