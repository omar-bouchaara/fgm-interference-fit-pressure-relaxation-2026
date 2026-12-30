"""Read or regenerate the 49 reference states shared by the timing comparisons."""
from pathlib import Path
import sys
import numpy as np

def load_reference():
    folder = Path(__file__).resolve().parent
    tp = np.loadtxt(folder.parent/'references/reference.csv', delimiter=',', skiprows=1)
    if tp.shape != (1153, 2):
        raise ValueError("Unexpected reference table size")
    path = folder/'reference-49.csv'
    if not path.exists():
        # Match regenerate_references.py before subsampling every 24th state.
        sys.path.insert(0, str(folder.parents[1]/'src'))
        try:
            import creep_solver as solver
        finally:
            sys.path.pop(0)
        base = solver.run(family=3, design=solver.DESIGNS[4], N=513, steps=1152)
        np.testing.assert_allclose(base['t'], tp[:,0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(base['p'], tp[:,1], rtol=1e-10, atol=1e-10)
        return dict(t=tp[::24,0], p=tp[::24,1], r=base['r'],
                    stress=base['stress'][::24].copy())
    rows = np.loadtxt(path, delimiter=',', skiprows=1)
    if rows.shape != (49*2*513, 6):
        raise ValueError("Unexpected reference table size")
    profiles = rows.reshape(49, 2, 513, 6)
    time = tp[::24, 0]
    radius = profiles[0, :, :, 2]
    if not (np.all(profiles[:,:,:,0] == time[:,None,None]) and
            np.all(profiles[:,:,:,1] == np.array([1,2])[None,:,None]) and
            np.all(profiles[:,:,:,2] == radius[None,:,:]) and
            np.all(np.diff(radius,axis=1) > 0) and np.isfinite(rows).all()):
        raise ValueError("Unexpected time, member, radius or stress")
    return dict(t=time, p=tp[::24,1], r=radius,
                stress=profiles[:,:,:,3:].transpose(0,1,3,2).copy())
