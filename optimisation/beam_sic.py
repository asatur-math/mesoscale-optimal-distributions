"""(i) static vs dynamic split of the optimal tungsten designs; (ii) re-optimisation with SiC particles."""
import numpy as np, json, importlib
import beam_opt as B
o = json.load(open("beam_opt.json"))
def static_mid(n):
    om, V = B.matrices(n)
    # static midspan deflection under P=1 at midspan: w = sum_j phi_j(l/2)^2 / om_j^2 (mass-normalised modes, all K)
    from scipy.linalg import eigh
    dmu = (n.sum(1) * B.dm / (B.L / B.ncell))[B.cell_of]
    dEI = ((n * B.zlev[None] ** 2).sum(1) * B.Vp * B.m_corr / (B.L / B.ncell))[B.cell_of]
    Kk = B.K0 + (B.S2q * (B.wq * dEI)[:, None]).T @ B.S2q
    s = np.sin(B.kk * np.pi / 2)
    return s @ np.linalg.solve(Kk, s)
res = {}
for k in ["plain", "uniform", "all_corr", "high_corr"]:
    n = np.array(o[k]["n"], float)
    ws = static_mid(n) / B.wst0
    J = o[k]["J"]["all"] if k in ("plain", "uniform") else o[k]["J_discrete_corr"]
    res[k] = dict(static_ratio=float(ws))
    print(f"{k:10s} static midspan deflection / plain = {ws:.3f}")
# SiC
B.Ei, B.nui, B.rhoi = 410e9, 0.14, 3210.0
from tensors import iso_C, dipole_tensors
M, _, _ = dipole_tensors(iso_C(B.Eb, B.nub), iso_C(B.Ei, B.nui))
B.m_corr = B.nvec @ M @ B.nvec
B.dm = (B.rhoi - B.rhob) * B.Vp
print("SiC: m/Eb =", B.m_corr / B.Eb, "added mass per particle (g)", B.dm * 1e3)
out = {}
for wname, sp in {"all": np.linspace(0.05, 1.6, 32) * B.vcr0, "high": np.linspace(0.8, 1.3, 16) * B.vcr0}.items():
    x0 = np.array(o[f"{wname}_corr"]["c"])
    c = B.optimise(sp, B.m_corr, x0=x0, label=f"SiC/{wname}")
    nint, parts = B.realise(c)
    om_d, V_d = B.matrices(None, B.m_corr, discrete=parts)
    J = float(B.daf(om_d, V_d, sp).max())
    Jw = float(B.evaluate(np.array(o[f"{wname}_corr"]["n"], float), sp)[0].max())
    out[wname] = dict(c=c.tolist(), n=nint.tolist(), J=J, J_Wlayout_with_SiC=Jw, f=(om_d[:3] / 2 / np.pi).tolist(),
                      daf_sweep=B.daf(om_d, V_d, np.array(o["sweep"]) * B.vcr0).tolist())
    print(f"SiC {wname}: optimum {J:.3f} (tungsten optimum {o[f'{wname}_corr']['J_discrete_corr']:.3f}); W layout filled with SiC {Jw:.3f}; f1={om_d[0]/2/np.pi:.1f} Hz", flush=True)
json.dump(dict(static=res, sic=out), open("beam_sic.json", "w"))
