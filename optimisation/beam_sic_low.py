import numpy as np, json, beam_opt as B
from tensors import iso_C, dipole_tensors
o = json.load(open("beam_opt.json")); r = json.load(open("beam_sic.json"))
B.Ei, B.nui, B.rhoi = 410e9, 0.14, 3210.0
M, _, _ = dipole_tensors(iso_C(B.Eb, B.nub), iso_C(B.Ei, B.nui)); B.m_corr = B.nvec @ M @ B.nvec; B.dm = (B.rhoi - B.rhob) * B.Vp
sp = np.linspace(0.2, 0.45, 12) * B.vcr0
best = None
for st in [np.array(o["low_corr"]["c"]), np.full(B.ncell * B.nlev, B.Nbudget / B.cap / (B.ncell * B.nlev))]:
    c = B.optimise(sp, B.m_corr, x0=st, label="SiC/low")
    J = float(B.evaluate(B.unpack(c), sp)[0].max())
    if best is None or J < best[0]: best = (J, c)
nint, parts = B.realise(best[1]); om_d, V_d = B.matrices(None, B.m_corr, discrete=parts)
J = float(B.daf(om_d, V_d, sp).max())
r["sic"]["low"] = dict(c=best[1].tolist(), n=nint.tolist(), J=J, f=(om_d[:3] / 2 / np.pi).tolist(),
                       daf_sweep=B.daf(om_d, V_d, np.array(o["sweep"]) * B.vcr0).tolist())
print(f"SiC low: optimum {J:.3f} (tungsten {o['low_corr']['J_discrete_corr']:.3f}); f1={om_d[0]/2/np.pi:.1f} Hz; per level {nint.sum(0)}")
json.dump(r, open("beam_sic.json", "w"))
