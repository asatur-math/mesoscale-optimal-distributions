"""Step (i): minimax LP for the in-plane particle placement (first-order influence functions)."""
import numpy as np, json
from scipy.optimize import linprog
import plate_opt as P

d = np.load("plate_inplane_G.npz")
wb = d["w_base"] * 1e6                         # um
GZ, GC = d["GZ"] * 1e6, d["GC"] * 1e6          # um per m^3 of particles
sites = d["sites"]; nS = len(sites); Vpair = 2 * float(d["Vcell"])
CAP, PHI_TOT = 0.2, 0.05
Vplate = P.L * P.L * P.Hp
G = np.hstack([GZ, GC]) * (Vpair / 2)          # G holds both mirror points, each per unit volume
nv = 2 * nS
w0 = np.abs(wb).max()

def first_order_J(f):
    return np.abs(wb + G @ f).max() / w0

# layered optimum and references expressed on the sites (band = FV-layer pair)
po = json.load(open("plate_opt.json"))
def layered_to_sites(c):
    c = np.array(c); f = np.zeros(nv)
    for s, (ix, iy, jl) in enumerate(sites):
        b = jl // 2
        f[s] = c[0][b]; f[nS + s] = c[1][b]
    return f
checks = {}
for key in ["optimal", "ZrW2O8 top quarter", "Cu top quarter"]:
    f = layered_to_sites(po[key]["c"])
    checks[key] = dict(first_order=first_order_J(f), full_layered=po[key]["J_dilute"])
    print(f"{key:20s} first-order J = {checks[key]['first_order']:.4f}  full layered model J = {checks[key]['full_layered']:.4f}")

# LP (cutting planes): variables (f_1..f_nv, t); constraints |wb_k + G_k f| <= t added for violated samples
budget = PHI_TOT * Vplate / Vpair                   # sum of occupied fractions
import scipy.sparse as sps
A_site = sps.hstack([sps.eye(nS), sps.eye(nS), sps.csr_matrix((nS, 1))])
active = np.argsort(-np.abs(wb))[:200]
for it in range(30):
    Ga = G[active]
    A_ub = sps.vstack([sps.csr_matrix(np.hstack([Ga, -np.ones((len(active), 1))])),
                       sps.csr_matrix(np.hstack([-Ga, -np.ones((len(active), 1))])), A_site]).tocsr()
    b_ub = np.r_[-wb[active], wb[active], np.full(nS, CAP)]
    res = linprog(np.r_[np.zeros(nv), 1.0], A_ub=A_ub, b_ub=b_ub, A_eq=np.r_[np.ones(nv), 0][None], b_eq=[budget],
                  bounds=[(0, CAP)] * nv + [(0, None)], method="highs")
    f_, t_ = res.x[:nv], res.x[-1]
    w_all = np.abs(wb + G @ f_)
    viol = np.where(w_all > t_ * (1 + 1e-6))[0]
    print(f"  cutting-plane iteration {it}: {len(active)} samples, t = {t_/w0:.4f}, max over all = {w_all.max()/w0:.4f}, violated {len(viol)}", flush=True)
    if len(viol) == 0:
        break
    active = np.union1d(active, viol[np.argsort(-w_all[viol])][:300])
f = f_
J_lp = first_order_J(f)
print("LP status:", res.message, " in-plane optimum, first-order J =", round(J_lp, 4))
fZ, fC = f[:nS], f[nS:]
nx, ny, nl = 20, 10, 8
mapZ = np.zeros((nl, nx, ny)); mapC = np.zeros((nl, nx, ny))
for s, (ix, iy, jl) in enumerate(sites):
    mapZ[jl, ix, iy] = fZ[s]; mapC[jl, ix, iy] = fC[s]
# time histories (max over the grid at each sample time)
ns = len(d["tsamp"])
hist = {"plain": np.abs(wb.reshape(ns, -1)).max(1),
        "layered optimum (first order)": np.abs((wb + G @ layered_to_sites(po["optimal"]["c"])).reshape(ns, -1)).max(1),
        "in-plane optimum (first order)": np.abs((wb + G @ f).reshape(ns, -1)).max(1)}
out = dict(J_lp=J_lp, checks=checks, budget_fraction=float(f.sum() * Vpair / Vplate), vol_Z=float(fZ.sum() * Vpair / Vplate),
           vol_C=float(fC.sum() * Vpair / Vplate), mapZ=mapZ.tolist(), mapC=mapC.tolist(),
           t=(np.array(d["tsamp"]) + 1).astype(float).tolist(), hist={k: v.tolist() for k, v in hist.items()}, w0_um=w0,
           xs=d["xs"].tolist(), ys=d["ys"].tolist())
json.dump(out, open("plate_lp.json", "w"))
print("ZrW2O8 / Cu volume fractions of the plate:", out["vol_Z"], out["vol_C"])
