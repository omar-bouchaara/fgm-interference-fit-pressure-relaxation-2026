"""Check the tightest accuracy target for both timed configurations without benchmarking."""
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import creep_solver as cs
sys.path.insert(0, str(ROOT / "data" / "timing"))
from load_reference import load_reference
ref = load_reference()
rows=[]
for method,n in [('green',80),('strong2_factorized',900)]:
    sol=cs.run(3,cs.DESIGNS[4],N=n,steps=48,method=method)
    assert len(ref["p"])==49
    if 't' in ref: np.testing.assert_allclose(sol['t'],ref['t'],rtol=1e-12)
    target=np.stack([CubicSpline(ref['r'][j],ref['stress'][:,j],axis=-1)(sol['r'][j]) for j in range(2)],axis=1)
    for step in (4,1):
        dref=target[::step]
        pct=100*abs(sol['p'][::step]/ref['p'][::step]-1)
        pooled=100*np.linalg.norm(sol['stress'][::step]-dref)/np.linalg.norm(dref)
        assert max(pct.max(),pooled)<.001
        rows.append([method,n,len(pct),pct.max(),pooled,.001-max(pct.max(),pooled)])
print("method nodes outputs pressure_pct pooled_stress_pct margin_pct_points")
for row in rows:
    print(*row)
