"""Reproduce the displacement-recovery sensitivity for Zrinej et al. using the shaft and hub radii in the article.
Python standard library. Pressures in MPa, radii and displacements in mm.
Only the displacement law is changed. Both branches use the same stress
modes, elastic constants, reference radii and pressure boundary conditions.
This is not a reconstruction of all geometric assumptions in Zrinej et al.
"""
import math

NU = 0.30
E_IN = 210000.0
DELTA = 0.020


def face(ri, ro, beta, sr_i, sr_o, at_bore, keep_axial):
    # If sigma_r is proportional to r**m, equilibrium implies
    # sigma_theta = (1 + m) sigma_r for this mode.
    root = math.sqrt((2-beta)**2 + 4*beta*(1-2*NU)/(1-NU))
    m1, m2 = ((beta-2+root)/2, (beta-2-root)/2)
    w1, w2 = ((ro/ri)**m1, (ro/ri)**m2)
    c1 = (sr_o - w2*sr_i)/(w1-w2)
    c2 = sr_i-c1
    r = ri if at_bore else ro
    a = c1*(r/ri)**m1
    b = c2*(r/ri)**m2
    sr = a+b
    st = (1+m1)*a + (1+m2)*b
    sz = NU*(sr+st) if keep_axial else 0.0
    assert math.isclose(sr, sr_i if at_bore else sr_o, abs_tol=1e-12)
    return r*(st-NU*(sr+sz))/(E_IN*(r/ri)**beta)


def pressure(bs, bh, keep_axial):
    us = face(25, 50+DELTA, bs, 0, -1, False, keep_axial)
    uh = face(50, 100, bh, -1, 0, True, keep_axial)
    return DELTA/(uh-us)


if __name__ == "__main__":
    for bs,bh,expected in [(0,0,(27.694098,25.201241)), (0.75,1.25,(38.884066,36.178733))]:
        main, variant = (pressure(bs,bh,z) for z in (True,False))
        for value, test in zip((main,variant),expected):
            assert abs(value-test) < 0.5e-6
        print(f"beta = ({bs}, {bh}), with axial term {main:.8f} MPa, "
              f"without axial term {variant:.8f} MPa, "
              f"relative change {100*(variant-main)/main:.3f}%")
