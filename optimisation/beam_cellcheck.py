"""Re-evaluate the optimal beam designs with the layer stiffness calibrated on resolved unit cells:
dE(phi) = a phi + b phi^2, a = first-order (dilute) slope, b from the resolved cell at phi* = 0.303."""
import numpy as np, json, beam_opt as B
from scipy.linalg import eigh
cell = json.load(open("cell_results.json"))
lay_vol = (B.L / B.ncell) * B.b * B.s * 2
out = {}
for part, rho in [("W", 19300.0), ("SiC", 3210.0)]:
    r = cell[f"{part}_0.303"]; Eb = 3.5
    a = (r["est"]["dilute"]["E"] - Eb) / 0.303          # first-order slope of E (GPa per unit phi)
    b = ((r["E"] - Eb) - a * 0.303) / 0.303 ** 2
    from tensors import iso_C, dipole_tensors
    Ei, nui = (411e9, 0.28) if part == "W" else (410e9, 0.14)
    M, _, _ = dipole_tensors(iso_C(B.Eb, B.nub), iso_C(Ei, nui)); m = B.nvec @ M @ B.nvec
    dm = (rho - B.rhob) * B.Vp
    designs = {"all": json.load(open("beam_opt.json"))["all_corr"]["n"] if part == "W" else json.load(open("beam_sic.json"))["sic"]["all"]["n"]}
    sp = np.linspace(0.05, 1.6, 32) * B.vcr0
    for k, n in designs.items():
        n = np.array(n, float); phi = n * B.Vp / lay_vol
        fac = np.where(phi > 0, (a * phi + b * phi ** 2) / np.maximum(a * phi, 1e-30), 1.0)   # ratio to first order
        res = {}
        for lab, f in [("first order", np.ones_like(fac)), ("cell-calibrated", fac)]:
            dmu = (n.sum(1) * dm / (B.L / B.ncell))[B.cell_of]
            dEI = ((n * f * B.zlev[None] ** 2).sum(1) * B.Vp * m / (B.L / B.ncell))[B.cell_of]
            Mm = B.M0 + (B.Sq * (B.wq * dmu)[:, None]).T @ B.Sq; Kk = B.K0 + (B.S2q * (B.wq * dEI)[:, None]).T @ B.S2q
            lam, V = eigh(Kk, Mm); om = np.sqrt(lam[:B.nmod]); V = V[:, :B.nmod]
            res[lab] = float(B.daf(om, V, sp).max())
        out[f"{part}_{k}"] = dict(res, max_phi=float(phi.max()), stiff_factor_at_full=float(fac.max()))
        print(part, k, res, "max local phi", round(phi.max(), 3), "stiffness factor at max phi", round(fac.max(), 3))
json.dump(out, open("beam_cellcheck.json", "w"), indent=1)
