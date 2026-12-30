"""Reproducible isothermal graded interference-fit solvers; mm, MPa, hour.

Green recovery and an independently solved displacement/traction BVP share
only constitutive laws, state grids and RK4 time integration on a fixed
per-decade physical-time schedule.
"""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from time import perf_counter
import warnings
import numpy as np
from functools import cached_property, lru_cache

@lru_cache(maxsize=16)
def second_derivative_map(n):
    h=1/(n-1)
    A=np.zeros((n,n)); D=np.zeros((n,n))
    A[0,:3]=[1,-2,1]; A[-1,-3:]=[1,-2,1]
    for j in range(1,n-1):
        A[j,j-1:j+2]=[1,4,1]
        D[j,j-1:j+2]=np.array([1,-2,1])*6/h**2
    return np.linalg.solve(A,D)

class Spline:
    """Uniform-grid, not-a-knot cubic spline implemented with NumPy only."""
    def __init__(self,r,y):
        self.r,self.y=r,np.asarray(y)
        self.h=r[1]-r[0]
        self.M=self.y @ second_derivative_map(len(r)).T/(r[-1]-r[0])**2
    def derivative(self):
        d=np.empty_like(self.y)
        d[...,:-1]=np.diff(self.y,axis=-1)/self.h-self.h*(2*self.M[...,:-1]+self.M[...,1:])/6
        d[...,-1]=(self.y[...,-1]-self.y[...,-2])/self.h+self.h*(self.M[...,-2]+2*self.M[...,-1])/6
        return d
    def integral_nodes(self):
        pieces=self.h*(self.y[...,:-1]+self.y[...,1:])/2-self.h**3*(self.M[...,:-1]+self.M[...,1:])/24
        return np.concatenate((np.zeros(self.y.shape[:-1]+(1,)),np.cumsum(pieces,axis=-1)),axis=-1)
    def midpoints(self):
        return (self.y[...,:-1]+self.y[...,1:])/2-self.h**2*(self.M[...,:-1]+self.M[...,1:])/16
    def at(self,x):
        x=np.asarray(x)
        ix=np.clip(np.searchsorted(self.r,x,side='right')-1,0,len(self.r)-2)
        a=(self.r[ix+1]-x)/self.h; b=1-a
        return a*self.y[...,ix]+b*self.y[...,ix+1]+self.h**2*((a**3-a)*self.M[...,ix]+(b**3-b)*self.M[...,ix+1])/6

NU = 0.3
E0 = 210000.0
DELTA = 0.02
RADII = ((25.0, 50.02), (50.0, 100.0))
DESIGNS = ((0., 0.), (-1.5, -1.5), (-1.5, 1.5), (1.5, -1.5), (1.5, 1.5))
TF = 1e6
PER_DECADE = 24
DECADES = 6
METHODS = ("green", "strong2", "strong2_factorized")


def _integer_at_least(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)

def time_grid(steps=PER_DECADE*DECADES):
    """Fixed per-decade physical-time schedule: `steps` equal logarithmic
    divisions spread over DECADES decades from 1 h to TF=1e6 h, so every
    decade carries the same step count and decade boundaries $10^k$~h fall
    exactly on grid points. The t=0 elastic state precedes the first creep step,
    which spans [0, 10**(1/div)] h."""
    steps = _integer_at_least(steps, "steps", 1)
    div, rem = divmod(steps, DECADES)
    if rem:
        raise ValueError(f"the logarithmic grid requires a multiple of {DECADES} steps")
    return np.concatenate(([0.0], 10.0**(np.arange(1, steps+1)/div)))

def uniform_grid(steps):
    """Constant-dt physical-time schedule: `steps` equal intervals covering
    the assembled state to TF=1e6 h (dt = TF/steps, t=0 initial state)."""
    return np.linspace(0.0, TF, _integer_at_least(steps, "steps", 1) + 1)

@dataclass
class Body:
    k: int
    beta: float
    family: int
    N: int
    outer_modulus_anchor: bool = False

    def __post_init__(self):
        self.ri, self.ro = RADII[self.k]
        self.r = np.linspace(self.ri, self.ro, self.N)
        if self.family == 4 and self.k == 1:
            # Codex-comparison family: hub Norton exponent graded 4 -> 5 (power law)
            kappa_n = np.log(5.0 / 4.0) / np.log(self.ro / self.ri)
            self.n = 4.0 * (self.r / self.ri) ** kappa_n      # nodal array; rate() broadcasts
        else:
            self.n = 5 if self.k == 1 and self.family == 3 else 4
        Bout = 1e-17 if self.k == 0 or self.family in (1, 4) else 1e-21
        self.gamma = np.log(Bout/1e-16)/np.log(self.ro/self.ri)
        self.B = 1e-16*(self.r/self.ri)**self.gamma
        self.lam, self.mu, self.A = self.moduli(self.r)
        self.m = np.roots([1, self.beta, NU*self.beta/(1-NU)-1])
        self.phi = (self.r[None,:]/self.ri)**self.m[:,None]
        self.dphi = self.m[:,None]*self.phi/self.r
        self.tr = self.A*self.dphi + self.lam*self.phi/self.r
        self.boundary = self.tr[:,[0,-1]].T
        self.boundary_inv = np.linalg.inv(self.boundary)
        self.W = self.phi[0]*self.dphi[1]-self.dphi[0]*self.phi[1]
        self.qweights = self.phi/(self.A*self.W)
        target = np.array([0., -1.]) if self.k == 0 else np.array([-1., 0.])
        c = self.boundary_inv @ target
        self.unit_u = c @ self.phi
        self.unit_du = c @ self.dphi
        self.unit_s = self.stress(self.unit_u, self.unit_du, np.zeros((3,self.N)))

    def moduli(self, r):
        anchor_radius = self.ro if self.outer_modulus_anchor else self.ri
        E = E0*(np.asarray(r)/anchor_radius)**self.beta
        mu = E/(2*(1+NU))
        lam = NU*E/((1+NU)*(1-2*NU))
        return lam,mu,lam+2*mu

    def stress(self, u, du, eps):
        tr = eps.sum(axis=0)
        return np.array([self.A*du+self.lam*u/self.r-self.lam*tr-2*self.mu*eps[0],
                         self.lam*du+self.A*u/self.r-self.lam*tr-2*self.mu*eps[1],
                         self.lam*(du+u/self.r-tr)-2*self.mu*eps[2]])

    def auxiliary(self, eps, full_trace=False):
        deps = Spline(self.r,eps).derivative()
        muprime = self.beta*self.mu/self.r
        f = 2*muprime*eps[0]+2*self.mu*deps[0]+2*self.mu*(eps[0]-eps[1])/self.r
        if full_trace:
            f += self.beta*self.lam/self.r*eps.sum(axis=0)+self.lam*deps.sum(axis=0)
        v = self.qweights*f
        ints = Spline(self.r,v).integral_nodes()
        up = -self.phi[0]*ints[1]+self.phi[1]*ints[0]
        dup = -self.dphi[0]*ints[1]+self.dphi[1]*ints[0]
        sp = self.stress(up, dup, eps)
        c = self.boundary_inv @ (-sp[0,[0,-1]])
        u = up+c@self.phi
        du = dup+c@self.dphi
        return u, self.stress(u,du,eps)

def _thermal_profiles(initial_strain, nodes):
    """Two dimensionless isotropic strains, each a constant or a radial nodal profile."""
    if initial_strain is None:
        return None
    if (not isinstance(initial_strain, (tuple, list, np.ndarray))
            or isinstance(initial_strain, np.ndarray) and initial_strain.ndim == 0
            or len(initial_strain) != 2):
        raise ValueError("initial_thermal_strain requires shaft and hub profiles")
    profiles = np.empty((2, nodes))
    for row, values in zip(profiles, initial_strain):
        profile = np.asarray(values)
        if profile.shape not in ((), (nodes,)) or profile.dtype.kind not in 'fiu':
            raise ValueError("each thermal strain must be a real scalar or one value per radial node")
        row[:] = profile
    if not np.isfinite(profiles).all():
        raise ValueError("thermal strains must be finite")
    profiles.setflags(write=False)
    return profiles if profiles.any() else None


class Fit:
    def __init__(self, family=3, design=(1.5,1.5), N=129, method='green', *, outer_modulus_anchor=False,
                 initial_thermal_strain=None, creep_option=10, crossover_hours=(0.0, 0.0)):
        self.family, self.design, self.N, self.method = family,design,N,method
        self.creep_option, self.crossover_hours = validate_creep_law(creep_option, crossover_hours)
        self.initial_thermal_strain = _thermal_profiles(initial_thermal_strain, N)
        self.bodies = [Body(k, design[k], family, N, outer_modulus_anchor) for k in range(2)]
        self.Kel = self.bodies[1].unit_u[0]-self.bodies[0].unit_u[-1]
        self.x = np.linspace(0,1,N)
        self.calls = 0
        if method in ('strong2', 'strong2_factorized'): self.prepare_fd()
        elif method in ('strong','strongu','strong_mixed'):
            raise ValueError("the 4th-order spatial-shooting strong form ('strong'/'strongu'/"
                             "'strong_mixed') was retired on 2026-11-15 by user decision; "
                             "the canonical strong form is 'strong2' (second-order central-"
                             "difference FD, direct displacement solve). The retired code "
                             "remains in git history up to v57.")

    @cached_property
    def _free_thermal_fields(self):
        # The full eigenstrain trace supplies q' in equilibrium and -q in every normal stress.
        fields = [body.auxiliary(np.broadcast_to(profile, (3, self.N)), full_trace=True)
                  for body, profile in zip(self.bodies, self.initial_thermal_strain)]
        return np.stack([u for u, _ in fields]), np.stack([s for _, s in fields])

    @property
    def hot_interference_mm(self):
        if self.initial_thermal_strain is None:
            return DELTA
        u, _ = self._free_thermal_fields
        return DELTA + (u[0, -1] - u[1, 0])

    def green(self, eps, full_trace=False):
        aux = [b.auxiliary(e,full_trace) for b,e in zip(self.bodies,eps)]
        p = (self.hot_interference_mm-(aux[1][0][0]-aux[0][0][-1]))/self.Kel
        u = np.array([a[0]+p*b.unit_u for a,b in zip(aux,self.bodies)])
        sig = np.array([a[1]+p*b.unit_s for a,b in zip(aux,self.bodies)])
        if self.initial_thermal_strain is not None:
            thermal_u, thermal_stress = self._free_thermal_fields
            u += thermal_u
            sig += thermal_stress
        return p,u,sig

    def prepare_fd(self):
        """Second-order central-difference strong form solving the displacement
        directly: the raw second-order displacement Euler equation
        u'' + (beta+1)/r u' + (beta*lam/A-1)/r^2 u = g q/A is discretized with
        O(h^2) central differences in the interior and second-order one-sided
        differences at the boundaries and for the creep-strain derivatives.
        The nodal displacements of both bodies form one coupled linear system
        holding the interior FD rows, the free bore/outer traction rows, the
        interface traction-equality row and the compatibility row; the contact
        pressure is read off the solved field as -sigma_r at the shaft
        interface node."""
        nb = self.N
        bs, bh = self.bodies

        def pieces(b):
            n = len(b.r)
            hr = (b.ro-b.ri)/(n-1)
            beta = b.beta
            D = np.zeros((n,n))
            D[np.arange(1,n-1), np.arange(0,n-2)] = -1/(2*hr)
            D[np.arange(1,n-1), np.arange(2,n)] = 1/(2*hr)
            D[0,:3] = np.array((-3.,4.,-1.))/(2*hr)
            D[-1,-3:] = np.array((1.,-4.,3.))/(2*hr)
            G = np.stack([(beta*b.lam+2*b.mu*(beta+1.))/b.r,(beta*b.lam-2.*b.mu)/b.r,
                          beta*b.lam/b.r,b.lam+2.*b.mu,b.lam,b.lam],axis=1)
            P = (beta+1.)/b.r
            Q = (beta*b.lam/b.A-1.)/b.r**2
            b.fdD, b.fdG = D, G
            return D, P, Q, hr

        Ds, Ps, Qs, hrs = pieces(bs)
        Dh, Ph, Qh, hrh = pieces(bh)
        rs, rh = bs.r, bh.r
        Mb = np.zeros((2*nb, 2*nb))
        # shaft bore free-traction row
        Mb[0, 0:3] = bs.A[0]*Ds[0, :3]; Mb[0, 0] += bs.lam[0]/rs[0]
        # shaft interior FD Euler rows
        ii = np.arange(1, nb-1)
        Mb[ii, ii-1] = 1/hrs**2 - Ps[ii]/(2*hrs)
        Mb[ii, ii] = -2/hrs**2 + Qs[ii]
        Mb[ii, ii+1] = 1/hrs**2 + Ps[ii]/(2*hrs)
        # interface traction equality: sigma_r shaft(outer) - sigma_r hub(inner)
        Mb[nb-1, nb-3:nb] = bs.A[-1]*Ds[-1, -3:]
        Mb[nb-1, nb-1] += bs.lam[-1]/rs[-1]
        Mb[nb-1, nb+0:nb+3] = -bh.A[0]*Dh[0, :3]
        Mb[nb-1, nb] += -bh.lam[0]/rh[0]
        # interface compatibility: u_hub(inner) - u_shaft(outer) = delta
        Mb[nb, nb-1] = -1.
        Mb[nb, nb] = 1.
        # hub interior FD Euler rows
        ih = np.arange(nb+1, 2*nb-1)
        Mb[ih, ih-1] = 1/hrh**2 - Ph[ih-nb]/(2*hrh)
        Mb[ih, ih] = -2/hrh**2 + Qh[ih-nb]
        Mb[ih, ih+1] = 1/hrh**2 + Ph[ih-nb]/(2*hrh)
        # hub outer free-traction row
        Mb[2*nb-1, 2*nb-3:2*nb] = bh.A[-1]*Dh[-1, -3:]
        Mb[2*nb-1, 2*nb-1] += bh.lam[-1]/rh[-1]
        self.fdM = Mb
        if self.method == 'strong2_factorized':
            from scipy.sparse import csc_matrix, csr_matrix
            from scipy.sparse.linalg import splu
            self.fd_factor = splu(csc_matrix(Mb))
            for body in self.bodies:
                body.fdD = csr_matrix(body.fdD)

    def strong2(self, eps):
        nb = self.N
        bs, bh = self.bodies
        if self.initial_thermal_strain is not None:
            eps = eps + self.initial_thermal_strain[:, None, :]
        es, eh = eps[0], eps[1]
        trs, trh = es.sum(axis=0), eh.sum(axis=0)
        def force(b, e):
            deps = b.fdD @ e.T
            q = np.concatenate((e.T, deps), axis=1)
            return (b.fdG*q).sum(axis=1)
        rhs = np.zeros(2*nb)
        rhs[0] = bs.lam[0]*trs[0] + 2*bs.mu[0]*es[0, 0]
        rhs[1:nb-1] = force(bs, es)[1:nb-1]/bs.A[1:nb-1]
        rhs[nb-1] = (bs.lam[-1]*trs[-1] + 2*bs.mu[-1]*es[0, -1]
                     - (bh.lam[0]*trh[0] + 2*bh.mu[0]*eh[0, 0]))
        rhs[nb] = DELTA
        rhs[nb+1:2*nb-1] = force(bh, eh)[1:nb-1]/bh.A[1:nb-1]
        rhs[2*nb-1] = bh.lam[-1]*trh[-1] + 2*bh.mu[-1]*eh[0, -1]
        u = (self.fd_factor.solve(rhs) if self.method == 'strong2_factorized'
             else np.linalg.solve(self.fdM, rhs))
        u = np.stack((u[:nb], u[nb:]))
        du = np.stack((bs.fdD @ u[0], bh.fdD @ u[1]))
        sig = np.array([b.stress(u[k], du[k], eps[k]) for k, b in enumerate(self.bodies)])
        return -sig[0, 0, -1], u, sig

    def recover(self,eps):
        self.calls+=1
        if self.method=='green': return self.green(eps)
        if self.method in ('strong2', 'strong2_factorized'): return self.strong2(eps)
        raise ValueError("the 4th-order spatial-shooting strong form ('strong'/'strongu'/"
                         "'strong_mixed') was retired on 2026-11-15 by user decision; the "
                         "canonical strong form is 'strong2' (second-order central-"
                         "difference FD, direct displacement solve).")

    def rate(self, eps, elapsed_hours=None):
        _, _, sig = self.recover(eps)
        return self.rate_from_stress(sig, elapsed_hours)

    def _norton_rate_from_stress(self, sig):
        dev=sig-sig.mean(axis=1,keepdims=True)
        eq=np.sqrt(1.5*np.sum(dev**2,axis=1))
        rate=np.array([1.5*b.B[None,:]*eq[k][None,:]**(b.n-1)*dev[k] for k,b in enumerate(self.bodies)])
        return rate

    def rate_from_stress(self, sig, elapsed_hours=None):
        """Physical J2 strain rate in 1/h. A primary term requires positive elapsed time."""
        norton = self._norton_rate_from_stress(sig)
        if not any(self.crossover_hours):
            return norton
        if (not isinstance(elapsed_hours, Real) or isinstance(elapsed_hours, bool)
                or not isfinite(elapsed_hours) or elapsed_hours <= 0):
            raise ValueError("Option 11 with primary creep requires positive finite elapsed_hours.")
        primary = np.sqrt(self.crossover_hours) / np.sqrt(elapsed_hours)
        return (1 + primary[:, None, None]) * norton


def validate_creep_law(creep_option, crossover_hours):
    """Normalize the MAPDL law number and the shaft and hub crossover times in hours."""
    if not isinstance(creep_option, Integral) or creep_option not in (10, 11):
        raise ValueError("creep_option must be 10 (Norton) or 11 (primary and secondary).")
    times = np.asarray(crossover_hours, dtype=object)
    if times.shape != (2,) or any(isinstance(t, bool) or not isinstance(t, Real) for t in times):
        raise ValueError("crossover_hours must contain a shaft time and a hub time.")
    try:
        times = tuple(float(t) for t in times)
    except OverflowError as exc:
        raise ValueError("crossover_hours must fit finite solver floats.") from exc
    if any(not isfinite(t) or t < 0 for t in times):
        raise ValueError("crossover_hours must be finite and nonnegative.")
    if creep_option == 10 and any(times):
        raise ValueError("Positive crossover_hours require creep_option=11.")
    return int(creep_option), times


def equivalent(sig):
    dev = sig-sig.mean(axis=-2,keepdims=True)
    return np.sqrt(1.5*np.sum(dev**2,axis=-2))

def radial_field_rows(key, time_h, radii, displacement, stress, creep):
    """SQLite rows for one saved time, with one-based radial nodes in each body."""
    for b, body in enumerate(("shaft", "hub")):
        fields = zip(radii[b], displacement[b], *stress[b], *creep[b], strict=True)
        for node, values in enumerate(fields, 1):
            yield (key, time_h, body, node, *values)


def _save_run(storage, database, result, *, initial, final, samples, uniform, outer_modulus_anchor):
    """Append one complete solver result in a single SQLite transaction."""
    design = tuple(float(v) for v in result["design"])
    design_number = DESIGNS.index(design) if design in DESIGNS else None
    family = int(result["family"])
    case = f"F{family}_D{design_number}" if design_number is not None else None
    with storage.write_run(database) as db:
        run_id = storage.insert_run(db, dict(
            case_id=case, family=family, design=design_number, shaft_beta=design[0], hub_beta=design[1],
            method=result["method"], solver="Green" if result["method"] == "green" else "FD",
            nodes_per_body=int(result["N"]), steps=int(result["steps"]), substeps=1,
            time_grid="uniform" if uniform else "logarithmic",
            modulus_anchor="outer" if outer_modulus_anchor else "inner",
            requested_samples=None if samples is None else int(samples), saved_times=len(result["t"]),
            initial_pressure_MPa=initial, final_pressure_MPa=final,
            retention_pct=100 * final / initial if initial else None, min_pressure_MPa=result["min_pressure"],
            max_trace=result["max_trace"], max_compat_mm=result["max_compat"],
            max_traction_MPa=result["max_traction"], elapsed_seconds=result["seconds"],
        ))
        storage.save_initial_thermal_strain(db, run_id, result["r"], result.get("initial_thermal_strain"))
        storage.save_creep_law(db, run_id, result["creep_option"], result["crossover_hours"])
        db.executemany("INSERT INTO solver_pressure_history VALUES (?,?,?)",
                       ((run_id, t, p) for t, p in zip(result["t"], result["p"], strict=True)))
        for t, u, sig, creep in zip(result["t"], result["u"], result["stress"], result["creep"], strict=True):
            db.executemany("INSERT INTO solver_radial_fields VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                           radial_field_rows(run_id, t, result["r"], u, sig, creep))
    return run_id


def run(family=3, design=(1.5,1.5), N=129, steps=PER_DECADE*DECADES, method='green', samples=None,
        *, outer_modulus_anchor=False, uniform=False, p_c_warn=None, database=None,
        initial_thermal_strain=None, creep_option=10, crossover_hours=(0.0, 0.0)):
    """Solve one case. If database is a SQLite path, save the results and return their run_id.

    samples controls the stored time histories. The summary includes both actual endpoint
    pressures even for sparse samples. p_c_warn warns once at a committed or RK4 trial state.
    initial_thermal_strain specifies the fixed isotropic strain from reference to hold
    temperature as a constant or N inner-to-outer nodal values for each body.
    Option 10 uses secondary Norton creep. Option 11 adds a time-hardening term to each
    body with a positive crossover time in crossover_hours=(shaft_h, hub_h).
    """
    if isinstance(family, bool) or not isinstance(family, Integral) or not 1 <= family <= 4:
        raise ValueError("family must be an integer from 1 to 4")
    family = int(family)
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    # The cubic Green recovery needs four nodes; the FD boundary stencil needs three.
    N = _integer_at_least(N, "nodes per body", 4 if method == "green" else 3)
    if samples is not None:
        samples = _integer_at_least(samples, "samples", 0)
    betas = np.asarray(design, dtype=object)
    if betas.shape != (2,) or any(isinstance(beta, bool) or not isinstance(beta, Real) for beta in betas):
        raise ValueError("design must contain two finite real grading exponents")
    try:
        exponents = tuple(float(beta) for beta in betas)
    except OverflowError as exc:
        raise ValueError("design exponents must fit a finite solver float") from exc
    if not all(isfinite(beta) for beta in exponents):
        raise ValueError("design must contain two finite real grading exponents")
    if not isinstance(uniform, (bool, np.bool_)) or not isinstance(outer_modulus_anchor, (bool, np.bool_)):
        raise ValueError("uniform and outer_modulus_anchor must be booleans")
    if p_c_warn is not None and (
        isinstance(p_c_warn, bool) or not isinstance(p_c_warn, Real)
        or not 0 < p_c_warn < float("inf")
    ):
        raise ValueError("p_c_warn must be a positive finite pressure in MPa or None")
    if database is not None:
        if __package__:
            from . import results_db
        else:
            import results_db
        database = results_db.check_working_database(database)
    start=perf_counter()
    tgrid = uniform_grid(steps) if uniform else time_grid(steps)
    steps = int(steps)
    fit=Fit(family,exponents,N,method,outer_modulus_anchor=outer_modulus_anchor,
            initial_thermal_strain=initial_thermal_strain, creep_option=creep_option,
            crossover_hours=crossover_hours)
    primary = any(fit.crossover_hours)
    if primary:
        # In s = sqrt(t), d(eps)/ds = 2 (s + sqrt(tc)) times the Norton rate,
        # including the finite right-hand limit at t=0.
        clock = np.sqrt(tgrid)
        root_crossover = np.sqrt(fit.crossover_hours)[:, None, None]
    else:
        clock = tgrid

    def warn_if_low(pressure, time, step, location):
        nonlocal p_c_warn
        if p_c_warn is not None and np.isfinite(pressure) and pressure <= p_c_warn:
            indices = tuple(design)
            case = f"F{family}/D{DESIGNS.index(indices)}" if indices in DESIGNS else f"F{family}, design {indices}"
            warnings.warn(
                f"Contact pressure {pressure:.12g} MPa <= p_c_warn {p_c_warn:.12g} MPa "
                f"for {case} at t={time:.12g} h "
                f"(step {step}, {location}).",
                RuntimeWarning,
                stacklevel=3,
            )
            p_c_warn = None

    def stage_rate(state, coordinate, step, stage):
        if not primary and p_c_warn is None:
            return fit.rate(state)
        pressure, _, stress = fit.recover(state)
        warn_if_low(pressure, coordinate**2 if primary else coordinate, step, stage)
        if primary:
            return 2 * (coordinate + root_crossover) * fit._norton_rate_from_stress(stress)
        return fit.rate_from_stress(stress)

    eps=np.zeros((2,3,N))
    take=set(range(steps+1)) if samples is None else set(np.round(np.linspace(0,steps,samples)).astype(int))
    ts=[];ps=[];us=[];ss=[];es=[]
    max_trace=max_compat=max_traction=0.
    min_pressure=np.inf
    for j,t in enumerate(tgrid):
        p,u,sig=fit.recover(eps)
        if j == 0:
            initial_pressure = p
        warn_if_low(p, t, j, "committed state")
        if not np.isfinite(sig).all() or not np.isfinite(p) or p < 0:
            raise RuntimeError(f'Invalid committed state: {family} {design} {j} p={p}')
        min_pressure=min(min_pressure,p)
        max_trace=max(max_trace,float(abs(eps.sum(axis=1)).max()))
        max_compat=max(max_compat,float(abs(u[1,0]-u[0,-1]-DELTA)))
        max_traction=max(max_traction,float(max(abs(sig[0,0,0]),abs(sig[1,0,-1]),abs(sig[0,0,-1]+p),abs(sig[1,0,0]+p))))
        if j in take:
            ts.append(t); ps.append(p); us.append(u.copy()); ss.append(sig.copy()); es.append(eps.copy())
        if j==steps: break
        left, right = clock[j], clock[j+1]
        step = right - left
        midpoint = left + step/2
        k1=stage_rate(eps, left, j+1, "k1")
        k2=stage_rate(eps+step*k1/2, midpoint, j+1, "k2")
        k3=stage_rate(eps+step*k2/2, midpoint, j+1, "k3")
        k4=stage_rate(eps+step*k3, right, j+1, "k4")
        eps += step*(k1+2*k2+2*k3+k4)/6
    elapsed=perf_counter()-start
    result = dict(t=np.array(ts),p=np.array(ps),u=np.array(us),stress=np.array(ss),creep=np.array(es),
                r=np.array([b.r for b in fit.bodies]),seconds=elapsed,N=N,steps=steps,method=method,
                family=family,design=design,max_trace=max_trace,max_compat=max_compat,
                max_traction=max_traction,min_pressure=min_pressure,
                creep_option=fit.creep_option,crossover_hours=fit.crossover_hours)
    if fit.initial_thermal_strain is not None:
        result["initial_thermal_strain"] = fit.initial_thermal_strain
    if method == "green":
        result["hot_interference_mm"] = fit.hot_interference_mm
    if database is not None:
        result["run_id"] = _save_run(results_db, database, result, initial=initial_pressure, final=p, samples=samples,
                                     uniform=uniform, outer_modulus_anchor=outer_modulus_anchor)
    return result


def _demo():
    for design in DESIGNS:
        f=Fit(1,design,65)
        zero=np.zeros((2,3,65))
        a=f.green(zero); g=Fit(1,design,65,method='strong2'); b=g.recover(zero)
        print('elastic',design,a[0],b[0],np.max(abs(a[2]-b[2])),flush=True)
    for method in ['green','strong2']:
        v=run(N=65,method=method)
        print(method,v['p'][[0,-1]],v['seconds'],v['max_trace'],flush=True)


if __name__ == "__main__":
    import argparse
    import sys

    if len(sys.argv) == 1:
        _demo()
    else:
        parser = argparse.ArgumentParser(description="Solve a creep case and save its results directly to SQLite.")
        parser.add_argument("--database", required=True, help="new or existing writable SQLite file")
        parser.add_argument("--family", type=int, choices=range(1, 5), help="creep family (default: 1)")
        parser.add_argument("--design", type=int, choices=range(len(DESIGNS)), help="elastic design (default: 0)")
        parser.add_argument("--all-cases", action="store_true", help="run all 20 family/design combinations")
        parser.add_argument("--nodes", type=int, default=80, help="radial nodes per body (default: 80)")
        parser.add_argument("--steps", type=int, default=PER_DECADE*DECADES, help="integration steps (default: 144)")
        parser.add_argument("--method", choices=METHODS, default="green")
        parser.add_argument("--samples", type=int, help="number of sampled times (default: all)")
        parser.add_argument("--uniform", action="store_true", help="use a uniform physical-time grid")
        parser.add_argument("--outer-modulus-anchor", action="store_true", help="anchor elastic moduli at the outer radius")
        parser.add_argument("--thermal-strain", nargs=2, type=float, metavar=("SHAFT", "HUB"),
                            help="fixed dimensionless initial thermal strain in each body (default: zero)")
        parser.add_argument("--creep-option", type=int, choices=(10, 11), default=10,
                            help="10 for secondary Norton (default), 11 for combined primary and secondary")
        parser.add_argument("--crossover-hours", nargs=2, type=float, default=(0.0, 0.0), metavar=("SHAFT", "HUB"),
                            help="option 11 crossover time in hours for each body (zero disables its primary term)")
        args = parser.parse_args()
        if args.all_cases and (args.family is not None or args.design is not None):
            parser.error("select --all-cases or a single --family/--design")
        cases = ([(f, d) for f in range(1, 5) for d in range(len(DESIGNS))] if args.all_cases
                 else [(args.family or 1, args.design or 0)])
        for family, design_number in cases:
            try:
                result = run(family, DESIGNS[design_number], N=args.nodes, steps=args.steps, method=args.method,
                             samples=args.samples, uniform=args.uniform, outer_modulus_anchor=args.outer_modulus_anchor,
                             database=args.database, initial_thermal_strain=args.thermal_strain,
                             creep_option=args.creep_option, crossover_hours=args.crossover_hours)
            except ValueError as exc:
                parser.error(str(exc))
            print(f"F{family}_D{design_number} saved to {args.database} with run_id={result['run_id']}", flush=True)
