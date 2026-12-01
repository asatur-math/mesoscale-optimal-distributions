"""Through-thickness optimisation of ZrW2O8 / Cu particle distributions in a simply supported epoxy
plate heated by a Gaussian source moving along the top surface. Objective: max over the transit of
max |w| (quasi-static Kirchhoff bending about the neutral plane). Local effective properties:
dilute (first-order, report 1) or Mori-Tanaka (robustness check)."""
import numpy as np, json, sys, time
from scipy.optimize import minimize

L, Hp = 0.2, 0.004
nz, Mm = 24, 40
z = (np.arange(nz) + 0.5) / nz * Hp - Hp / 2; dz = Hp / nz
Q, r0, v, hc = 2.0, 0.005, 0.002, 10.0
mat = {"epoxy": (3.5e9, 0.35, 60e-6, 0.2, 1200, 1100),
       "ZrW2O8": (88e9, 0.30, -9e-6, 0.6, 5090, 400),
       "Cu": (120e9, 0.34, 17e-6, 400.0, 8960, 385)}
TYPES = ["ZrW2O8", "Cu"]
nb = 12                                            # design bands through the thickness (top -> bottom)
band_of = np.minimum(((Hp / 2 - z) / Hp * nb).astype(int), nb - 1)
PHI_CAP = 0.20
PHI_TOT = 0.05                                    # total particle volume / plate volume


def eff_multi(phis, scheme="dilute"):
    """effective E, alpha, k, rho c for epoxy + several isotropic spherical phases (phis: dict)."""
    Eb, nub, ab, kb, rb, cb = mat["epoxy"]
    Kb, mub = Eb / (3 * (1 - 2 * nub)), Eb / (2 * (1 + nub))
    al = (1 + nub) / (3 * (1 - nub)); be = 2 * (4 - 5 * nub) / (15 * (1 - nub))
    ftot = sum(phis.values())
    sK = smu = sk = 0.0; sKa = 0.0; rc = (1 - ftot) * rb * cb
    dK = {}
    for p, f in phis.items():
        Ei, nui, ai, ki, ri, ci = mat[p]
        Ki, mui = Ei / (3 * (1 - 2 * nui)), Ei / (2 * (1 + nui))
        AK = 1 / (1 + al * (Ki - Kb) / Kb); Amu = 1 / (1 + be * (mui - mub) / mub)
        bk = (ki - kb) / (ki + 2 * kb)
        sK += f * (Ki - Kb) * AK; smu += f * (mui - mub) * Amu; sk += f * 3 * kb * bk
        # thermal: polarisation of the eigenstress, isotropic: tau = AK*3*(Ki ai - Kb ab) - ... use
        # first-order thermal stress coefficient beta_eff = beta_b + f * that_i  (report 1, Cor. 3.2)
        sKa += f * AK * 3 * (Ki * ai - Kb * ab) / 3  # = f*AK*(Ki ai - Kb ab)
        rc += f * ri * ci
        dK[p] = (f, AK, Amu, bk)
    if scheme == "voigt":   # rule of mixtures for every property (published macroscale limit)
        fb = 1 - ftot
        E = fb * Eb + sum(f * mat[p][0] for p, f in phis.items())
        a = fb * ab + sum(f * mat[p][2] for p, f in phis.items())
        k = fb * kb + sum(f * mat[p][3] for p, f in phis.items())
        return E, a, k, rc
    if scheme == "dilute":
        K = Kb + sK; mu = mub + smu; k = kb + sk
        Ka = Kb * ab + sKa                          # bulk thermal-stress coefficient beta/3 = K alpha
    else:  # Mori-Tanaka: concentration renormalised by (1-ftot) + sum f A
        den_K = (1 - ftot) + sum(f * AK for f, AK, _, _ in dK.values())
        den_mu = (1 - ftot) + sum(f * Amu for f, _, Amu, _ in dK.values())
        den_k = (1 - ftot) + sum(f * 3 * kb / (mat[p][3] + 2 * kb) for p, (f, _, _, _) in dK.items())
        K = Kb + sK / den_K; mu = mub + smu / den_mu; k = kb + sum(f * (mat[p][3] - kb) * 3 * kb / (mat[p][3] + 2 * kb) for p, (f, _, _, _) in dK.items()) / den_k
        Ka = Kb * ab + sKa / den_K
    E = 9 * K * mu / (3 * K + mu)
    a = Ka / K                                       # effective expansion
    return E, a, k, rc


def props(c, scheme="dilute"):
    """c: (ntypes, nb) band volume fractions -> layer arrays."""
    E = np.empty(nz); a = np.empty(nz); k = np.empty(nz); rc = np.empty(nz)
    for i in range(nz):
        E[i], a[i], k[i], rc[i] = eff_multi({t: c[j, band_of[i]] for j, t in enumerate(TYPES)}, scheme)
    return E, a, k, rc


m = np.arange(1, Mm + 1); alm = m * np.pi / L
AL, BE = np.meshgrid(alm, alm, indexing="ij"); k2 = (AL ** 2 + BE ** 2).ravel()
xg = np.linspace(0, L, 801); wq = np.gradient(xg)
Sg = np.sin(np.outer(m, xg) * np.pi / L)
y0 = L / 2
Py = (Sg * np.exp(-((xg - y0) / r0) ** 2) * wq).sum(1) * 4 / L ** 2
xs = np.linspace(0, L, 101); Sx = np.sin(np.outer(m, xs) * np.pi / L)
dt = 0.5; T_end = L / v + 30; nt = int(T_end / dt)
Px_t = []
for it in range(nt):
    xc = v * (it + 1) * dt
    Px_t.append((Sg * np.exp(-((xg - xc) / r0) ** 2) * wq).sum(1) if xc <= L else np.zeros(Mm))
Px_t = np.array(Px_t)


def simulate(c, scheme="dilute", return_hist=False):
    E, a, k, rc = props(c, scheme)
    nu = 0.35
    z0 = (E * z).sum() / E.sum()
    D = (E * (z - z0) ** 2).sum() * dz / (1 - nu ** 2)
    kf = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
    lo = -np.r_[0, kf] / dz ** 2                    # coefficient of T_{i-1}
    up = -np.r_[kf, 0] / dz ** 2                    # coefficient of T_{i+1}
    dg0 = rc / dt + (np.r_[0, kf] + np.r_[kf, 0]) / dz ** 2
    dg0[0] += hc / dz; dg0[-1] += hc / dz
    # Thomas algorithm vectorised over modes: diag_i(mode) = dg0_i + k_i k2
    dg = dg0[:, None] + k[:, None] * k2[None, :]
    cp = np.empty_like(dg); denom = np.empty_like(dg)
    denom[0] = dg[0]; cp[0] = up[0] / denom[0]
    for i in range(1, nz):
        denom[i] = dg[i] - lo[i] * cp[i - 1]
        cp[i] = up[i] / denom[i]
    Th = np.zeros((nz, k2.size))
    wcoef = ((E * a) * (z - z0) * dz)[:, None]            # M_T = int E alpha theta (z - z0) dz
    wmax = 0.0; hist = []; wlist = []
    for it in range(nt):
        qm = (Q / (np.pi * r0 ** 2)) * np.outer(Px_t[it], Py).ravel()
        rhs = rc[:, None] * Th / dt
        rhs[-1] += qm / dz
        dp = np.empty_like(rhs); dp[0] = rhs[0] / denom[0]
        for i in range(1, nz):
            dp[i] = (rhs[i] - lo[i] * dp[i - 1]) / denom[i]
        Th[-1] = dp[-1]
        for i in range(nz - 2, -1, -1):
            Th[i] = dp[i] - cp[i] * Th[i + 1]
        if it % 4 == 3:
            MT = (wcoef * Th).sum(0)
            wm = (MT / (D * (1 - nu) * k2)).reshape(Mm, Mm)
            W = Sx.T @ wm @ Sx
            wa = np.abs(W).max(); wmax = max(wmax, wa); wlist.append(wa)
            if return_hist:
                hist.append(((it + 1) * dt, wa, W[50, 50]))
    if return_hist == "ks":
        return np.array(wlist)
    return (wmax, hist) if return_hist else wmax


def optimise(scheme="dilute", starts=None, maxiter=60, rho=300.0):
    nt_ = len(TYPES); nv = nt_ * nb
    w0 = simulate(np.zeros((nt_, nb)))
    def ks(x):
        w = simulate(x.reshape(nt_, nb), scheme, return_hist="ks") / w0
        mx = w.max(); return mx + np.log(np.exp(rho * (w - mx)).sum()) / rho
    def g(x, h=1e-3):
        gr = np.empty(nv)
        for j in range(nv):
            xp = x.copy(); xm = x.copy(); xp[j] += h; xm[j] = max(xm[j] - h, 0.0)
            gr[j] = (ks(xp) - ks(xm)) / (xp[j] - xm[j])
        return gr
    cons = [dict(type="eq", fun=lambda x: x.sum() / nb - PHI_TOT, jac=lambda x: np.ones(nv) / nb)]
    for b_ in range(nb):   # total particle fraction per band <= cap
        jb = np.zeros(nv); jb[[t * nb + b_ for t in range(nt_)]] = -1
        cons.append(dict(type="ineq", fun=lambda x, jb=jb: PHI_CAP + jb @ x, jac=lambda x, jb=jb: jb))
    best = None
    for name, x0 in starts.items():
        t0 = time.time()
        res = minimize(ks, x0.ravel(), jac=g, method="SLSQP", bounds=[(0, PHI_CAP)] * nv, constraints=cons,
                       options=dict(maxiter=maxiter, ftol=1e-7))
        J = simulate(res.x.reshape(nt_, nb), scheme) / w0
        print(f"[{scheme}] start={name}: {res.message} it={res.nit} J={J:.4f} t={time.time()-t0:.0f}s", flush=True)
        if best is None or J < best[0]:
            best = (J, res.x.reshape(nt_, nb), name)
    return best[1], w0, best[2]


if __name__ == "__main__":
    t0 = time.time(); w0 = simulate(np.zeros((2, nb))); print("matrix wmax", w0, "time", time.time() - t0, flush=True)
    if "check" in sys.argv:
        sys.exit()
    out = {"w0": w0, "nb": nb, "phi_tot": PHI_TOT, "cap": PHI_CAP, "types": TYPES}
    # reference designs (same budget): uniform mix; each type in top quarter
    designs = {"uniform (both types)": np.full((2, nb), PHI_TOT / 2),
               "ZrW2O8 top quarter": np.array([[PHI_CAP if b < int(round(nb * PHI_TOT / PHI_CAP)) else 0 for b in range(nb)], [0] * nb], float),
               "Cu top quarter": np.array([[0] * nb, [PHI_CAP if b < int(round(nb * PHI_TOT / PHI_CAP)) else 0 for b in range(nb)]], float)}
    for name, c in designs.items():
        out[name] = dict(c=c.tolist(), J_dilute=simulate(c) / w0, J_MT=simulate(c, "mt") / w0)
        print(name, out[name]["J_dilute"], out[name]["J_MT"], flush=True)
    copt, _, sname = optimise("dilute", starts={k: designs[k] for k in designs})
    out["optimal_start"] = sname
    wopt, hist = simulate(copt, return_hist=True)
    _, hist0 = simulate(np.zeros((2, nb)), return_hist=True)
    out["optimal"] = dict(c=copt.tolist(), J_dilute=wopt / w0, J_MT=simulate(copt, "mt") / w0, hist=hist, hist0=hist0)
    print("optimal", out["optimal"]["J_dilute"], out["optimal"]["J_MT"], np.round(copt, 3), flush=True)
    json.dump(out, open("plate_opt.json", "w"))
