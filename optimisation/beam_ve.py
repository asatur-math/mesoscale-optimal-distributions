"""Step (iii): viscoelastic particles. Two particle types on the beam lattice: stiff elastic (SiC) and
viscoelastic (complex modulus E*=E'(1+i eta)). Complex Eshelby dipole -> complex bending-stiffness
contribution; modal loss factors by the modal strain energy method, zeta_j = zeta_0 + eta_j/2."""
import numpy as np, json, time, sys
from scipy.linalg import eigh
from scipy.optimize import minimize
import beam_opt as B
from tensors import iso_C, hill_P

Cb = iso_C(B.Eb, B.nub); Pb = hill_P(Cb)
def m_complex(E, nu, eta):
    dC = iso_C(E, nu) * (1 + 1j * eta) - Cb
    return B.nvec @ np.linalg.solve(np.eye(6) + dC @ Pb, dC) @ B.nvec
TYPES = {"SiC": dict(m=m_complex(410e9, 0.14, 0.0), rho=3210.0),
         "VE": dict(m=m_complex(1.0e9, 0.45, 1.0), rho=1100.0)}
for k, v in TYPES.items():
    print(k, "m/Eb =", v["m"] / B.Eb)
nt_ = len(TYPES)

def system(c):
    """c: (ntypes, ncell, nlev) occupied fractions -> om, V, zeta per mode."""
    dmu = np.zeros(B.xq.size); dEI = np.zeros(B.xq.size, complex)
    for t, (k, v) in enumerate(TYPES.items()):
        n = c[t] * B.cap
        dmu += (n.sum(1) * (v["rho"] - B.rhob) * B.Vp / (B.L / B.ncell))[B.cell_of]
        dEI += ((n * B.zlev[None] ** 2).sum(1) * B.Vp * v["m"] / (B.L / B.ncell))[B.cell_of]
    Mm = B.M0 + (B.Sq * (B.wq * dmu)[:, None]).T @ B.Sq
    KR = B.K0 + (B.S2q * (B.wq * dEI.real)[:, None]).T @ B.S2q
    KI = (B.S2q * (B.wq * dEI.imag)[:, None]).T @ B.S2q
    lam, V = eigh(KR, Mm)
    V = V[:, :B.nmod]
    eta = np.einsum("km,kl,lm->m", V, KI, V) / lam[:B.nmod]
    return np.sqrt(lam[:B.nmod]), V, B.zeta + eta / 2

def daf(om, V, zt, speeds, nt=240, nfree=120):
    out = np.empty(len(speeds)); phi_o = B.So @ V
    for i, v in enumerate(speeds):
        T = B.L / v
        t = np.linspace(0, T, nt)[:, None, None]
        Om = (B.kk * np.pi * v / B.L)[None, None, :]
        q, qd = B.osc(t, om[None, :, None], Om, zt[None, :, None])
        q = (q * V.T[None]).sum(2); qd = (qd * V.T[None]).sum(2)
        tf = np.linspace(0, 1.5 * 2 * np.pi / om[0], nfree)[:, None]
        wd = om * np.sqrt(1 - zt ** 2); q0, v0 = q[-1], qd[-1]
        qf = np.exp(-zt * om * tf) * (q0 * np.cos(wd * tf) + (v0 + zt * om * q0) / wd * np.sin(wd * tf))
        out[i] = np.abs(np.vstack([q, qf]) @ phi_o.T).max() / B.wst0
    return out

NA, DA = 8, 1.0          # train: number of equal loads and their spacing (m)

def daf_train(om, V, zt, speeds, m_sub=60):
    """worst |w| / wst0 for NA unit loads spaced DA, crossing at speed v (superposition of shifted
    single-load responses on a uniform time grid)."""
    out = np.empty(len(speeds)); phi_o = B.So @ V
    for i, v in enumerate(speeds):
        T = B.L / v; dt = (DA / v) / m_sub
        n1 = int(np.ceil(T / dt)); t1 = np.arange(n1 + 1) * dt
        Om = (B.kk * np.pi * v / B.L)[None, None, :]
        q, qd = B.osc(t1[:, None, None], om[None, :, None], Om, zt[None, :, None])
        q = (q * V.T[None]).sum(2); qd = (qd * V.T[None]).sum(2)
        q[t1 > T] = 0; qd[t1 > T] = 0
        iT = int(np.floor(T / dt)); q0, v0 = q[iT], qd[iT]
        ntot = (NA - 1) * m_sub + n1 + int(2.0 * 2 * np.pi / om[0] / dt)
        tf = (np.arange(ntot) - iT) * dt
        wd = om * np.sqrt(1 - zt ** 2)
        qf = np.exp(-zt * om * tf[:, None]) * (q0 * np.cos(wd * tf[:, None]) + (v0 + zt * om * q0) / wd * np.sin(wd * tf[:, None]))
        qs = np.where((np.arange(ntot) <= iT)[:, None], 0.0, qf)
        qs[:iT + 1] = q[:iT + 1]
        Q = np.zeros_like(qs)
        for a in range(NA):
            sh = a * m_sub
            Q[sh:] += qs[:ntot - sh]
        out[i] = np.abs(Q @ phi_o.T).max() / B.wst0
    return out

MODE = "train" if "train" in sys.argv else "single"

def J(c, speeds):
    om, V, zt = system(c.reshape(nt_, B.ncell, B.nlev))
    return daf_train(om, V, zt, speeds) if MODE == "train" else daf(om, V, zt, speeds)

def optimise(speeds, x0, maxiter=60, allowed=(True, True)):
    nv = nt_ * B.ncell * B.nlev; bf = B.Nbudget / B.cap
    ub = np.concatenate([np.full(B.ncell * B.nlev, 1.0 if a else 0.0) for a in allowed])
    cache = {}
    def F(c):
        k = c.tobytes()
        if k not in cache: cache[k] = J(c, speeds)
        return cache[k]
    jc = {}
    def jac(c, h=1e-3):
        k = c.tobytes()
        if k not in jc:
            f0 = F(c); Jm = np.zeros((len(speeds), nv))
            for j in range(nv):
                if ub[j] == 0: continue
                cj = c.copy(); cj[j] += h; Jm[:, j] = (J(cj, speeds) - f0) / h
            jc[k] = Jm
        return jc[k]
    A_site = np.hstack([np.eye(B.ncell * B.nlev)] * nt_)          # per (cell, level): sum over types <= 1
    cons = [dict(type="ineq", fun=lambda y: y[-1] - F(y[:-1]), jac=lambda y: np.hstack([-jac(y[:-1]), np.ones((len(speeds), 1))])),
            dict(type="eq", fun=lambda y: y[:-1].sum() - bf, jac=lambda y: np.r_[np.ones(nv), 0]),
            dict(type="ineq", fun=lambda y: 1 - A_site @ y[:-1], jac=lambda y: np.hstack([-A_site, np.zeros((A_site.shape[0], 1))]))]
    y0 = np.r_[np.minimum(x0, ub), F(np.minimum(x0, ub)).max()]
    res = minimize(lambda y: y[-1], y0, jac=lambda y: np.r_[np.zeros(nv), 1], method="SLSQP", constraints=cons,
                   bounds=[(0, u) for u in ub] + [(0, None)], options=dict(maxiter=maxiter, ftol=1e-6))
    c = np.clip(res.x[:-1], 0, ub)
    return c, float(F(c).max()), res

if __name__ == "__main__":
    if MODE == "train":
        sp = np.linspace(0.3, 0.7, 21) * B.vcr0; sweep = np.linspace(0.2, 0.8, 61) * B.vcr0
    else:
        sp = np.linspace(0.05, 1.6, 32) * B.vcr0; sweep = np.linspace(0.05, 1.6, 63) * B.vcr0
    sic = json.load(open("beam_sic.json"))["sic"]["all"]
    c_sic = np.array(sic["c"])
    nv1 = B.ncell * B.nlev
    out = {"types": {k: dict(m_re=float(v["m"].real / B.Eb), m_im=float(v["m"].imag / B.Eb), rho=v["rho"]) for k, v in TYPES.items()}}
    runs = {"SiC only": (np.r_[c_sic, np.zeros(nv1)], (True, False)),
            "VE only": (np.r_[np.zeros(nv1), c_sic], (False, True)),
            "SiC + VE": (np.r_[0.5 * c_sic, 0.5 * c_sic], (True, True))}
    for name, (x0, allowed) in runs.items():
        t0 = time.time()
        c, Jv, res = optimise(sp, x0, allowed=allowed)
        if name == "SiC + VE":   # second start: SiC optimum + VE nowhere -> let optimiser trade
            c2, J2, _ = optimise(sp, np.r_[0.8 * c_sic, 0.2 * c_sic], allowed=allowed)
            if J2 < Jv: c, Jv = c2, J2
        om, V, zt = system(c.reshape(nt_, B.ncell, B.nlev))
        cc = c.reshape(nt_, B.ncell, B.nlev)
        out[name] = dict(c=c.tolist(), J=Jv, f=(om[:3] / 2 / np.pi).tolist(), zeta=zt[:3].tolist(),
                         n_types=[float(cc[t].sum() * B.cap) for t in range(nt_)],
                         daf_sweep=(daf_train(om, V, zt, sweep) if MODE == "train" else daf(om, V, zt, sweep)).tolist())
        print(f"{name:10s} J={Jv:.3f} f1={om[0]/2/np.pi:.1f} Hz zeta1={zt[0]:.4f} particles SiC/VE = "
              f"{out[name]['n_types'][0]:.0f}/{out[name]['n_types'][1]:.0f}  ({time.time()-t0:.0f}s, {res.message})", flush=True)
        json.dump(out, open(f"beam_ve_{MODE}.json", "w"))
    # loss-vs-stiffness map of the particle dipole (for the report table)
    out["map"] = [dict(E=E, eta=eta, m=[float(m_complex(E * 1e9, nu, eta).real / B.Eb), float(m_complex(E * 1e9, nu, eta).imag / B.Eb)])
                  for E, nu, eta in [(0.01, 0.49, 1.0), (0.1, 0.47, 1.0), (1.0, 0.45, 1.0), (3.5, 0.35, 1.0), (10, 0.3, 0.5), (410, 0.14, 0.0)]]
    out["plain_daf_sweep"] = (daf_train(*system(np.zeros((nt_, B.ncell, B.nlev))), sweep) if MODE == "train" else
                              daf(*system(np.zeros((nt_, B.ncell, B.nlev))), sweep)).tolist()
    out["sweep"] = (sweep / B.vcr0).tolist(); out["window"] = [float(sp[0] / B.vcr0), float(sp[-1] / B.vcr0)]
    json.dump(out, open(f"beam_ve_{MODE}.json", "w"), indent=1)
