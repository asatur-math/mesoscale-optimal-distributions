"""Step (i): in-plane (particle-cluster) placement in the plate under the moving heat source.
First-order mesoscale model: each site (in-plane cell x FV layer) holding particle volume v_s acts as
 - an elastic/thermal-stress dipole tau = Mhat eps_b - That theta_b  -> point bending moment,
 - a heat dipole  -v mhat grad(theta_b)  and a point heat capacity  -v d(rho c) dtheta_b/dt
   -> perturbation of the temperature -> thermal moment.
The deflection is linear in the occupations -> minimax LP (HiGHS)."""
import numpy as np, json, time, sys
from scipy.optimize import linprog
import plate_opt as P
from tensors import iso_C, dipole_tensors

L, Hp, nz, Mm, dz, z = P.L, P.Hp, P.nz, P.Mm, P.dz, P.z
Eb, nub, ab, kb, rb, cb = P.mat["epoxy"]
alm = P.alm; AL, BE = P.AL.ravel(), P.BE.ravel(); k2 = P.k2; nmod = k2.size
D = Eb * Hp ** 3 / (12 * (1 - nub ** 2))
Am = Eb * Hp / (1 - nub ** 2)
Cb = iso_C(Eb, nub); betab = Cb @ np.array([ab] * 3 + [0] * 3)
TYPES = {}
for p in ["ZrW2O8", "Cu"]:
    Ei, nui, ai, ki, ri, ci = P.mat[p]
    Ci = iso_C(Ei, nui); betai = Ci @ np.array([ai] * 3 + [0] * 3)
    Mh, Th_, _ = dipole_tensors(Cb, Ci, betab, betai)
    TYPES[p] = dict(M=Mh, T=Th_, m=3 * kb * (ki - kb) / (ki + 2 * kb), drc=ri * ci - rb * cb)

# ---------------- base (matrix) transient, stored
def base_run():
    E, a, k, rc = P.props(np.zeros((2, P.nb)))
    return transient(k, rc, source=None)

def transient_samples(source):
    """site perturbation transient; returns deflection on the output grid at the sample times."""
    Th = np.zeros((nz, nmod)); out = []
    for it in range(P.nt):
        rhs = rc0[:, None] * Th / P.dt + source(it)
        Th = step(Th, rhs)
        if it % 4 == 3:
            out.append(grid_w(w_from_theta_ok(Th)))
    return np.array(out)


def thomas_setup(k, rc):
    kf = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
    lo = -np.r_[0, kf] / dz ** 2; up = -np.r_[kf, 0] / dz ** 2
    dg0 = rc / P.dt + (np.r_[0, kf] + np.r_[kf, 0]) / dz ** 2; dg0[0] += P.hc / dz; dg0[-1] += P.hc / dz
    dg = dg0[:, None] + k[:, None] * k2[None, :]
    cp = np.empty_like(dg); den = np.empty_like(dg); den[0] = dg[0]; cp[0] = up[0] / den[0]
    for i in range(1, nz):
        den[i] = dg[i] - lo[i] * cp[i - 1]; cp[i] = up[i] / den[i]
    return lo, cp, den

E0, a0, k0, rc0 = P.props(np.zeros((2, P.nb)))
LO, CP, DEN = thomas_setup(k0, rc0)

def step(Th, rhs):
    dp = np.empty_like(rhs); dp[0] = rhs[0] / DEN[0]
    for i in range(1, nz):
        dp[i] = (rhs[i] - LO[i] * dp[i - 1]) / DEN[i]
    out = np.empty_like(rhs); out[-1] = dp[-1]
    for i in range(nz - 2, -1, -1):
        out[i] = dp[i] - CP[i] * out[i + 1]
    return out

def transient(k=None, rc=None, source=None, store=True):
    """source: function(it) -> (nz, nmod) volumetric source; None -> moving flux (base)."""
    Th = np.zeros((nz, nmod)); hist = np.empty((P.nt, nz, nmod)) if store else None
    for it in range(P.nt):
        rhs = rc0[:, None] * Th / P.dt
        if source is None:
            rhs[-1] += (P.Q / (np.pi * P.r0 ** 2)) * np.outer(P.Px_t[it], P.Py).ravel() / dz
        else:
            rhs += source(it)
        Th = step(Th, rhs)
        if store: hist[it] = Th
    return hist

# ---------------- output sampling
xo = np.linspace(0, L, 21); yo = np.linspace(0, L / 2, 11)
Sxo = np.sin(np.outer(alm, xo)); Syo = np.sin(np.outer(alm, yo))
tsamp = np.arange(3, P.nt, 4)
def grid_w(wm):                      # wm (nmod,) -> (21, 11)
    return Sxo.T @ wm.reshape(Mm, Mm) @ Syo
def w_from_theta_ok(Th):            # D Delta w = -M_T/(1-nu)  =>  w_mn = M_T,mn / ((1-nu) D k2)
    return ((Eb * ab * z * dz) @ Th) / ((1 - nub) * D * k2)

# ---------------- sites
nxs, nys, nls = 20, 10, 8            # in-plane cells (half plate in y), top 8 FV layers
dxs, dys = L / nxs, (L / 2) / nys
xs = (np.arange(nxs) + 0.5) * dxs; ys = (np.arange(nys) + 0.5) * dys
layers = np.arange(nz - 1, nz - 1 - nls, -1)          # FV layer indices from the top
Vcell = dxs * dys * dz                                 # one side; pair = 2 Vcell

def trig(x, y):
    sx, cx = np.sin(alm * x), np.cos(alm * x); sy, cy = np.sin(alm * y), np.cos(alm * y)
    return (np.outer(sx, sy).ravel(), np.outer(cx, cy).ravel(), np.outer(cx, sy).ravel(), np.outer(sx, cy).ravel())

if __name__ == "__main__":
    t0 = time.time()
    H = base_run()                                     # (nt, nz, nmod)
    print("base done", time.time() - t0, flush=True)
    # base membrane + bending modal fields at every time
    n_mem = ((Eb * ab / (1 - nub)) * dz * H.sum(1).T).T if False else (Eb * ab / (1 - nub) * dz) * H.sum(1)   # (nt, nmod)
    a11 = Am * (AL ** 2 + (1 - nub) / 2 * BE ** 2); a22 = Am * (BE ** 2 + (1 - nub) / 2 * AL ** 2)
    a12 = Am * AL * BE * (nub + (1 - nub) / 2); det = a11 * a22 - a12 ** 2
    U1 = (a22 * (-AL * n_mem) - a12 * (-BE * n_mem)) / det; U2 = (a11 * (-BE * n_mem) - a12 * (-AL * n_mem)) / det
    WM = np.array([w_from_theta_ok(H[it]) for it in range(P.nt)])       # (nt, nmod)
    w_base = np.array([grid_w(WM[it]) for it in tsamp])                  # (ns, 21, 11)
    print("base max |w| (um)", 1e6 * np.abs(w_base).max(), "plate_opt:", 1e6 * P.simulate(np.zeros((2, P.nb))), flush=True)
    # influence functions
    G = {p: [] for p in TYPES}; site_list = []
    tick = time.time()
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            ss1, cc1, cs1, sc1 = trig(x, y); ss2, cc2, cs2, sc2 = trig(x, L - y)       # site and its mirror
            for jl, j in enumerate(layers):
                zj = z[j]
                # base fields at the two mirrored points (identical by symmetry): use the first
                ss, cc, cs, sc = ss1, cc1, cs1, sc1
                th = H[:, j, :] @ ss                                            # (nt,)
                thx = H[:, j, :] @ (AL * cs); thy = H[:, j, :] @ (BE * sc)
                jm, jp = max(j - 1, 0), min(j + 1, nz - 1)
                thz = (H[:, jp, :] - H[:, jm, :]) @ ss / ((jp - jm) * dz)
                tht = np.gradient(th, P.dt)
                e11 = (-AL * U1) @ ss; e22 = (-BE * U2) @ ss; g12 = (BE * U1 + AL * U2) @ cc
                w11 = (-AL ** 2 * WM) @ ss; w22 = (-BE ** 2 * WM) @ ss; w12 = (AL * BE * WM) @ cc
                ex = e11 - zj * w11; ey = e22 - zj * w22; exy = 0.5 * g12 - zj * w12
                ez = (betab[2] * th - Cb[2, 0] * ex - Cb[2, 1] * ey) / Cb[2, 2]
                epsM = np.stack([ex, ey, ez, 0 * ex, 0 * ex, np.sqrt(2) * exy], 1)     # (nt, 6) Mandel
                # modal maps of a unit point moment at both mirror points
                fac = 4 / (L ** 2 * D * k2 ** 2) * zj
                A11 = Sxo.T @ ((-AL ** 2 * (ss1 + ss2) * fac).reshape(Mm, Mm)) @ Syo
                A22 = Sxo.T @ ((-BE ** 2 * (ss1 + ss2) * fac).reshape(Mm, Mm)) @ Syo
                A12 = Sxo.T @ ((2 * AL * BE * (cc1 - cc2) * fac).reshape(Mm, Mm)) @ Syo   # tau12 flips sign at the mirror
                # heat-perturbation sources (per unit particle volume), three basis transients
                srcs = []
                proj1, proj2 = 4 / L ** 2 * ss1, 4 / L ** 2 * ss2
                px1 = 4 / L ** 2 * (AL * cs1); py1 = 4 / L ** 2 * (BE * sc1)
                px2 = 4 / L ** 2 * (AL * cs2); py2 = 4 / L ** 2 * (BE * sc2)
                # y-gradient at the mirror point has opposite sign: thy(mirror) = -thy
                def src_cap(it, j=j):
                    S = np.zeros((nz, nmod)); S[j] = -tht[it] * (proj1 + proj2) / dz; return S
                def src_inp(it, j=j):
                    S = np.zeros((nz, nmod)); S[j] = -(thx[it] * (px1 + px2) + thy[it] * (py1 - py2)) / dz; return S
                def src_z(it, j=j, jm=jm, jp=jp):
                    S = np.zeros((nz, nmod)); g = -thz[it] * (proj1 + proj2) / ((jp - jm) * dz) / dz
                    S[jp] += g; S[jm] -= g; return S
                resp = []
                for src in (src_cap, src_inp, src_z):
                    resp.append(transient_samples(src))
                for p, d in TYPES.items():
                    tau = epsM @ d["M"].T - np.outer(th, d["T"])                  # (nt, 6)
                    cz = -nub / (1 - nub)                                       # condensed eps33 of the test field
                    t11 = tau[tsamp, 0] + cz * tau[tsamp, 2]; t22 = tau[tsamp, 1] + cz * tau[tsamp, 2]
                    t12 = tau[tsamp, 5] / np.sqrt(2)
                    g = (t11[:, None, None] * A11 + t22[:, None, None] * A22 + t12[:, None, None] * A12
                         + d["drc"] * resp[0] + d["m"] * (resp[1] + resp[2]))
                    G[p].append(g.ravel())
                site_list.append((ix, iy, jl))
        print(f"x-column {ix+1}/{nxs} done, {time.time()-tick:.0f}s", flush=True)
    np.savez("plate_inplane_G.npz", w_base=w_base.ravel(), GZ=np.array(G["ZrW2O8"]).T, GC=np.array(G["Cu"]).T,
             sites=np.array(site_list), xs=xs, ys=ys, layers=layers, Vcell=Vcell, tsamp=tsamp)
    print("saved", time.time() - t0, flush=True)
