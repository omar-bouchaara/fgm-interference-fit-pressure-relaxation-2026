"""Independent reconstruction for Chen et al. 2007 using log-radius
collocation and displacement compatibility. Read markers.csv beside this file.
The calculation requires Python, NumPy and SciPy. The optional --plot
flag draws a comparison chart with Matplotlib. See README.md for details.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import lu_factor, lu_solve

ROOT = Path(__file__).resolve().parent
with (ROOT / 'markers.csv').open(encoding='utf8', newline='') as source:
    points = list(csv.DictReader(source))
panels = (2, 3, 4, 7, 9)
obs = {k: np.array([(float(p['x']), float(p['stress_MPa']))
                     for p in points if int(p['figure']) == k]) for k in panels}
assert list(map(len, obs.values())) == [29, 29, 29, 31, 25]


def solve(n, diagnostic, external):
    # Chebyshev-Lobatto grid and derivative matrix in x = log(r/10 mm)
    jj = np.arange(n)
    x = (1 - np.cos(np.pi * jj / (n - 1))) * np.log(2.) / 2
    w = (-1.) ** jj
    w[[0, -1]] *= .5
    r = 10*np.exp(x)
    D = (w[None, :] / w[:, None]) / (x[:, None] - x[None, :] + np.eye(n))
    D -= np.diag(D.sum(axis=1))
    I = np.eye(n)
    nu = .3
    E = 22000*r
    G = 1 + nu
    A = 1 - nu**2
    f = G*(1 - 2*nu)
    # y = radial stress rate, W = E*u_dot/r. Subscript x denotes d/dx.
    # A*y_x + f*y - W = -E*(creep_theta+nu*creep_z)
    # W_x - W + G*y_x = E*(creep_r-creep_theta), since E_x = E.
    # These are equilibrium plus radial and hoop compatibility.
    L = np.block([[A*D + f*I, -I], [G*D, D - I]])
    # Displace the second equation at the two boundaries so W is defined
    # everywhere by the first equation, including both ends.
    L[[n, 2*n-1], :] = np.eye(2*n)[[0, n-1], :]
    fac = lu_factor(L)
    # Solve the elastic problem using the same two-point operator.
    traction = np.zeros(2*n)
    traction[2*n-1 if external else n] = -50
    radial = lu_solve(fac, traction)[:n]
    hoop = radial + D@radial
    state0 = np.concatenate((radial, hoop, nu*(radial+hoop), np.zeros(n)))

    def rates(_, state):
        r0, h0, z0, _ = state.reshape(4, n)
        vm = np.sqrt(.5*((r0-h0)**2 + (h0-z0)**2 + (z0-r0)**2))
        factor = .5e-12 * vm**2.75
        cr = factor * (2*r0-h0-z0)
        ch = factor * (2*h0-r0-z0)
        cz = -(cr+ch)
        rhs = np.concatenate((-E*(ch+nu*cz), E*(cr-ch)))
        rhs[[n, 2*n-1]] = 0
        yr = lu_solve(fac, rhs)[:n]
        yh = yr + D@yr
        yz = nu*(yr+yh) - (22000. if diagnostic else E)*cz
        return np.concatenate((yr, yh, yz, cz))

    times = [100.] if external else np.r_[obs[9][:, 0], 100.]
    out = solve_ivp(rates, (0, 100), state0, method='RK45', t_eval=times,
                    rtol=2.e-10, atol=5.e-13)
    assert out.success
    radial, hoop, axial, creep = out.y[:, -1].reshape(4, n)
    strain = (axial - nu*(radial+hoop))/E + creep
    peak = max(abs(strain))
    assert peak > 1.e-5 if diagnostic else peak < 1.e-12
    fields = {7: axial} if external else {2: radial, 3: hoop, 4: axial}
    pred = {}
    for k, values in fields.items():
        # Evaluate boundary values at the specified wall radius.
        radii = np.clip(obs[k][:, 0], 10., 20.)
        pred[k] = BarycentricInterpolator(x, values, wi=w)(np.log(radii/10))
    if not external:
        pred[9] = out.y[2*n, :-1]
    return pred, peak


def run():
    curves = {}
    for n in [25, 41, 65]:
        for flag in (False, True):
            a, ei = solve(n, flag, False)
            b, eo = solve(n, flag, True)
            a.update(b)
            err = [max(abs(a[k]-obs[k][:, 1])) for k in panels]
            print(f'{n} nodes, {"E0 diagnostic" if flag else "graded E(r)"}')
            print('  Fig. 2, 3, 4, 7, 9 max errors (MPa)', ' '.join(f'{d:.6f}' for d in err))
            print(f'  Peak total axial strain at 100 h, internal {ei:.6g}, external {eo:.6g}')
            if n == 65:
                shift = max(max(abs(a[k]-curves[flag][k])) for k in panels)
                print(f'  Maximum change vs 41 nodes = {shift:.3g} MPa')
                assert shift < 1.e-4
                expected = ([.149389, .111999, .028364, .047342, .222993] if flag else
                            [.126720, .672612, 9.134690, 25.389425, 2.120657])
                np.testing.assert_allclose(err, expected, atol=1.e-5, rtol=0)
            curves[flag] = a
    return curves


def plot(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.65))
    fig.subplots_adjust(left=.065, right=.977, top=.73, bottom=.25, wspace=.31)
    fig.text(.03, .91, "Chen et al. (2007)   /   Axial stress", fontsize=17, weight='bold', color='#172f49')
    fig.text(.03, .835, "The constant-modulus diagnostic follows both spatial profiles more closely but violates total plane strain.", fontsize=11, color='#344a61')
    for ax, k, title in zip(axes, [4, 7, 9], ['Fig. 4   Internal load at 100 h', 'Fig. 7   External load at 100 h', 'Fig. 9   Bore under internal load']):
        x, y = obs[k].T
        ax.plot(x, curves[False][k], color='#175989', lw=2.2, label='Graded E(r) in the axial term')
        ax.plot(x, curves[True][k], color='#bf4b07', lw=2., ls='--', label='E₀ diagnostic only')
        ax.scatter(x, y, marker='o', edgecolors='#213342', facecolors='white', lw=.95, s=18, zorder=4, label='Digitized FE markers')
        ax.grid(axis='y', color='#dbe5ed', lw=.75)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('Time (h)' if k==9 else 'Radius (mm)')
        ax.set_title(title, loc='left', size=11, weight='bold', pad=11, color='#172f49')
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel('Axial stress (MPa)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc='lower center', frameon=False, bbox_to_anchor=(.5, .018))
    fig.savefig(ROOT/'axial-comparison.png', dpi=160)


if __name__ == '__main__':
    predictions = run()
    if '--plot' in sys.argv:
        plot(predictions)
