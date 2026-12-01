"""Optimal distribution of tungsten particles in a simply supported epoxy beam under a moving force.
Mesoscale model (corrected): particles = exact point masses + first-order Eshelby bending-stiffness
dipoles. Fast analytic damped modal solution of the moving-load problem.
Design: particle counts in symmetric level-pairs (|z| levels) of coarse x-cells; budget N; lattice
capacity enforces the minimum spacing s = d + gap."""
import numpy as np, json, sys, time
from scipy.linalg import eigh
from scipy.optimize import minimize
from tensors import iso_C, dipole_tensors

# ---------------- data
Eb, nub, rhob = 3.5e9, 0.35, 1200.0
Ei, nui, rhoi = 411e9, 0.28, 19300.0
L, b, H = 1.0, 0.05, 0.05
A, I0 = b * H, b * H ** 3 / 12
EI0, mu0 = Eb * I0, rhob * A
d, gap, cover = 0.005, 0.001, 0.001
s = d + gap                                   # lattice spacing (minimum centre distance)
Vp = np.pi * d ** 3 / 6
dm = (rhoi - rhob) * Vp                       # added mass per particle (exact, zeroth-order coefficient)
nvec = np.array([1, -nub, -nub, 0, 0, 0])
M_hat, _, _ = dipole_tensors(iso_C(Eb, nub), iso_C(Ei, nui))
m_corr = nvec @ M_hat @ nvec                  # corrected dipole modulus (uniaxial beam strain)
m_voigt = nvec @ (iso_C(Ei, nui) - iso_C(Eb, nub)) @ nvec   # published/Voigt-type local modulus
zeta = 0.01
# lattice: levels |z| = H/2 - cover - d/2 - k s (pairs top/bottom), across-width rows
nlev = 4
zlev = H / 2 - cover - d / 2 - np.arange(nlev) * s
nwid = int((b - 2 * cover - d) // s) + 1      # particles across the width
ncell = 20
xe = np.linspace(0, L, ncell + 1)
ncol = int(round((L / ncell) // s))           # lattice columns per cell
cap = 2 * nwid * ncol                         # particles per (cell, level-pair)
phi_total = 0.05
Nbudget = int(round(phi_total * L * A / Vp))

K = 30; nmod = 8
kk = np.arange(1, K + 1)
xq = np.linspace(0, L, 801); wq = np.full(xq.size, xq[1] - xq[0]); wq[[0, -1]] *= 0.5
Sq = np.sin(np.outer(xq, kk) * np.pi / L); S2q = -(kk * np.pi / L) ** 2 * Sq
cell_of = np.minimum((xq / (L / ncell)).astype(int), ncell - 1)
M0 = (Sq * (wq * mu0)[:, None]).T @ Sq
K0 = (S2q * (wq * EI0)[:, None]).T @ S2q
xo = np.linspace(0, L, 81); So = np.sin(np.outer(xo, kk) * np.pi / L)
wst0 = L ** 3 / (48 * EI0)
om0 = (np.pi / L) ** 2 * np.sqrt(EI0 / mu0); vcr0 = om0 * L / np.pi


def matrices(n, m_eff=m_corr, discrete=None):
    """n: (ncell, nlev) particle counts (continuous allowed). Smeared per cell.
    discrete: optional list of (x, z) particle positions -> exact point masses/dipoles."""
    if discrete is None:
        dmu = (n.sum(1) * dm / (L / ncell))[cell_of]
        dEI = ((n * zlev[None] ** 2).sum(1) * Vp * m_eff / (L / ncell))[cell_of]
        Mm = M0 + (Sq * (wq * dmu)[:, None]).T @ Sq
        Kk = K0 + (S2q * (wq * dEI)[:, None]).T @ S2q
    else:
        xs = np.array([p[0] for p in discrete]); zs = np.array([p[1] for p in discrete])
        Sx = np.sin(np.outer(xs, kk) * np.pi / L); S2x = -(kk * np.pi / L) ** 2 * Sx
        Mm = M0 + dm * Sx.T @ Sx
        Kk = K0 + Vp * m_eff * (S2x * (zs ** 2)[:, None]).T @ S2x
    lam, V = eigh(Kk, Mm)
    return np.sqrt(lam[:nmod]), V[:, :nmod]


def osc(t, w, Om, z=zeta):
    """response of q''+2 z w q'+w^2 q = sin(Om t), q(0)=q'(0)=0; returns q, q'. Broadcasts."""
    Dl = (w ** 2 - Om ** 2) ** 2 + (2 * z * w * Om) ** 2
    Ap = (w ** 2 - Om ** 2) / Dl; Bp = -2 * z * w * Om / Dl
    wd = w * np.sqrt(1 - z ** 2)
    C1 = -Bp; C2 = (z * w * C1 - Ap * Om) / wd
    e = np.exp(-z * w * t); c, s_ = np.cos(wd * t), np.sin(wd * t)
    q = Ap * np.sin(Om * t) + Bp * np.cos(Om * t) + e * (C1 * c + C2 * s_)
    qd = Ap * Om * np.cos(Om * t) - Bp * Om * np.sin(Om * t) + e * (-z * w * (C1 * c + C2 * s_) + wd * (-C1 * s_ + C2 * c))
    return q, qd


def daf(om, V, speeds, nt=240, nfree=120):
    """max_{x,t} |w| / wst0 for each speed (unit moving force)."""
    out = np.empty(len(speeds))
    phi_o = So @ V                                                    # (nx, nmod) mode shapes
    for i, v in enumerate(speeds):
        T = L / v
        t = np.linspace(0, T, nt)[:, None, None]                       # (nt,1,1)
        Om = (kk * np.pi * v / L)[None, None, :]                       # (1,1,K)
        w = om[None, :, None]                                          # (1,nmod,1)
        q, qd = osc(t, w, Om)                                          # (nt,nmod,K)
        q = (q * V.T[None]).sum(2); qd = (qd * V.T[None]).sum(2)       # modal force = sum_j V_jk sin(...)
        # free vibration after the load leaves
        tf = np.linspace(0, 1.5 * 2 * np.pi / om[0], nfree)[:, None]
        wd = om * np.sqrt(1 - zeta ** 2)
        q0, v0 = q[-1], qd[-1]
        qf = np.exp(-zeta * om * tf) * (q0 * np.cos(wd * tf) + (v0 + zeta * om * q0) / wd * np.sin(wd * tf))
        Q = np.vstack([q, qf])
        out[i] = np.abs(Q @ phi_o.T).max() / wst0
    return out


def unpack(c):
    return (c.reshape(ncell, nlev)) * cap


def evaluate(n, speeds, m_eff=m_corr):
    om, V = matrices(n, m_eff)
    return daf(om, V, speeds), om


def optimise(speeds, m_eff=m_corr, x0=None, maxiter=60, label=""):
    nv = ncell * nlev
    budget_frac = Nbudget / cap
    if x0 is None:
        x0 = np.full(nv, budget_frac / nv)
    t0 = time.time()
    cache = {}

    def F(c):
        key = c.tobytes()
        if key not in cache:
            cache[key] = evaluate(unpack(c), speeds, m_eff)[0]
        return cache[key]

    def jac_F(c, h=1e-3):
        f0 = F(c); Jm = np.empty((len(speeds), nv))
        for j in range(nv):
            cj = c.copy(); cj[j] += h
            Jm[:, j] = (evaluate(unpack(cj), speeds, m_eff)[0] - f0) / h
        return Jm

    # epigraph: variables y = (c, s); min s  s.t. s - DAF_i(c) >= 0, sum c = budget, 0<=c<=1
    def obj(y): return y[-1]
    def dobj(y): g = np.zeros_like(y); g[-1] = 1; return g
    jc = {}
    def cons(y): return y[-1] - F(y[:-1])
    def dcons(y):
        k = y[:-1].tobytes()
        if k not in jc:
            jc[k] = jac_F(y[:-1])
        return np.hstack([-jc[k], np.ones((len(speeds), 1))])
    y0 = np.r_[x0, F(x0).max()]
    res = minimize(obj, y0, jac=dobj, method="SLSQP",
                   constraints=[dict(type="ineq", fun=cons, jac=dcons),
                                dict(type="eq", fun=lambda y: y[:-1].sum() - budget_frac, jac=lambda y: np.r_[np.ones(nv), 0])],
                   bounds=[(0, 1)] * nv + [(0, None)], options=dict(maxiter=maxiter, ftol=1e-6))
    c = np.clip(res.x[:-1], 0, 1)
    print(f"[{label}] SLSQP: {res.message} it={res.nit} J={F(c).max():.4f} t={time.time()-t0:.0f}s", flush=True)
    return c


def realise(c):
    """round continuous counts to integers (largest remainder, keeping the budget) and place them on
    lattice sites; returns integer counts and the list of particle (x, z)."""
    n = unpack(c).ravel()
    base = np.floor(n).astype(int); rem = n - base
    short = Nbudget - base.sum()
    if short > 0:
        idx = np.argsort(-rem)[:short]; base[idx] += 1
    base = np.minimum(base, cap)
    base = base.reshape(ncell, nlev)
    parts = []
    for ic in range(ncell):
        xs = xe[ic] + (np.arange(ncol) + 0.5) * (L / ncell) / ncol
        for il in range(nlev):
            k = base[ic, il]
            # fill columns alternately top/bottom so the cell remains symmetric
            slots = [(x, sgn * zlev[il]) for x in xs for sgn in (1, -1) for _ in range(nwid)]
            order = np.argsort([abs(x - (xe[ic] + xe[ic + 1]) / 2) for x, _ in slots], kind="stable")
            parts += [slots[j] for j in order[:k]]
    return base, parts


if __name__ == "__main__":
    print(f"plain: f1={om0/2/np.pi:.2f} Hz vcr={vcr0:.1f} m/s; N={Nbudget} particles d={d*1e3:.0f} mm; "
          f"cap/cell-level={cap}; m_corr/Eb={m_corr/Eb:.3f}, m_voigt/Eb={m_voigt/Eb:.1f}", flush=True)
    # sanity: analytic vs numerical ODE (uniform design)
    if "check" in sys.argv:
        from scipy.integrate import solve_ivp
        n = np.full((ncell, nlev), Nbudget / (ncell * nlev))
        om, V = matrices(n)
        v = 0.6 * vcr0
        print("analytic DAF", daf(om, V, [v])[0])
        T = L / v
        def rhs(t, y):
            f = V.T @ np.sin(kk * np.pi * v * t / L) if t <= T else 0 * om
            return np.r_[y[nmod:], f - 2 * zeta * om * y[nmod:] - om ** 2 * y[:nmod]]
        sol = solve_ivp(rhs, (0, T + 3 * np.pi / om[0]), np.zeros(2 * nmod), max_step=T / 2000, rtol=1e-9, atol=1e-15)
        print("ODE DAF", np.abs(So @ V @ sol.y[:nmod]).max() / wst0)
        sys.exit()
    windows = {"all": np.linspace(0.05, 1.6, 32) * vcr0, "low": np.linspace(0.2, 0.45, 12) * vcr0,
               "high": np.linspace(0.8, 1.3, 16) * vcr0}
    results = {"vcr0": vcr0, "f1": om0 / 2 / np.pi, "N": Nbudget, "cap": cap, "ncell": ncell, "nlev": nlev,
               "zlev": zlev.tolist(), "m_corr": m_corr, "m_voigt": m_voigt, "d": d, "s": s, "nwid": nwid, "ncol": ncol,
               "windows": {k: [float(v[0] / vcr0), float(v[-1] / vcr0)] for k, v in windows.items()}}
    sweep = np.linspace(0.05, 1.6, 63) * vcr0
    results["sweep"] = (sweep / vcr0).tolist()
    nz = np.zeros((ncell, nlev))
    unif = np.full((ncell, nlev), Nbudget / (ncell * nlev))
    for nm_, nn in [("plain", nz), ("uniform", unif)]:
        om_, V_ = matrices(nn)
        results[nm_] = dict(n=nn.tolist(), daf=daf(om_, V_, sweep).tolist(), f=(om_[:3] / 2 / np.pi).tolist(),
                            J={w: float(daf(om_, V_, sp).max()) for w, sp in windows.items()})
    bf = Nbudget / cap
    def heuristic(cells, levels):
        c = np.zeros((ncell, nlev)); slots = [(ci, l) for l in levels for ci in cells]
        rem = bf
        for ci, l in slots:
            take = min(1.0, rem); c[ci, l] = take; rem -= take
            if rem <= 0: break
        return c.ravel()
    mid = sorted(range(ncell), key=lambda ci: abs(ci + 0.5 - ncell / 2))
    sup = sorted(range(ncell), key=lambda ci: -abs(ci + 0.5 - ncell / 2))
    starts = {"uniform": np.full(ncell * nlev, bf / (ncell * nlev)),
              "outer, mid-span": heuristic(mid, [0, 1, 2, 3]), "outer, supports": heuristic(sup, [0, 1, 2, 3])}
    for wname, sp in windows.items():
        for model, me in ([("corr", m_corr), ("voigt", m_voigt)] if wname == "all" else [("corr", m_corr)]):
            best = None
            for st_name, x0 in starts.items():
                c = optimise(sp, me, x0=x0, label=f"{wname}/{model}/{st_name}")
                J = float(evaluate(unpack(c), sp, me)[0].max())
                if best is None or J < best[0]:
                    best = (J, c, st_name)
            c = best[1]
            nint, parts = realise(c)
            om_d, V_d = matrices(None, m_corr, discrete=parts)
            rec = dict(c=c.tolist(), n=nint.tolist(), nparts=len(parts), start=best[2],
                       J_smeared_design_model=best[0],
                       J_smeared_corr=float(evaluate(unpack(c), sp, m_corr)[0].max()),
                       J_discrete_corr=float(daf(om_d, V_d, sp).max()),
                       daf_sweep_corr=daf(om_d, V_d, sweep).tolist(),
                       daf_sweep_design_model=evaluate(unpack(c), sweep, me)[0].tolist(),
                       f=(om_d[:3] / 2 / np.pi).tolist(),
                       J_start={k: float(evaluate(unpack(v), sp, me)[0].max()) for k, v in starts.items()})
            results[f"{wname}_{model}"] = rec
            print(f"  {wname}/{model}: plain {results['plain']['J'][wname]:.3f} uniform {results['uniform']['J'][wname]:.3f} "
                  f"best start {best[2]} opt {best[0]:.3f} -> corrected {rec['J_smeared_corr']:.3f} discrete {rec['J_discrete_corr']:.3f} "
                  f"f1={rec['f'][0]:.1f} Hz  starts {rec['J_start']}", flush=True)
            json.dump(results, open("beam_opt.json", "w"))
