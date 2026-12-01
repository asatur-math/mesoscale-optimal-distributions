"""Optimal particle distribution for the thermal switch:
    max G_on(phi)  s.t.  T_open(phi) = T_target,  phi >= 0,  sum_p phi_p <= PHI_CAP in every design cell.
The total particle volume fraction is free (it follows from the optimum). SLSQP, multi-start."""
import numpy as np, json
from scipy.optimize import minimize
import switch as S

NV = len(S.TYPES) * S.NS * S.NZ


def run(target, starts):
    best = None
    obj = lambda x: -S.Switch(x).G_on() / 0.1
    con = [{"type": "eq", "fun": lambda x: (S.Switch(x).T_open() - target) / 10.0}]
    A = np.zeros((S.NS * S.NZ, NV))
    for c in range(S.NS * S.NZ):
        for p in range(len(S.TYPES)):
            A[c, p * S.NS * S.NZ + c] = 1.0
    con.append({"type": "ineq", "fun": lambda x: S.PHI_CAP - A @ x, "jac": lambda x: -A})
    for x0 in starts:
        r = minimize(obj, x0, method="SLSQP", bounds=[(0, S.PHI_CAP)] * NV, constraints=con,
                     options=dict(maxiter=300, ftol=1e-10), jac="2-point")
        sw = S.Switch(r.x)
        ok = abs(sw.T_open() - target) < 0.05 and (A @ r.x <= S.PHI_CAP + 1e-6).all()
        print(f"  target {target}: start -> G_on {sw.G_on():.5f}, T_open {sw.T_open():.3f}, ok {ok}, it {r.nit}", flush=True)
        if ok and (best is None or sw.G_on() > best[1]):
            best = (r.x.copy(), sw.G_on())
    return best


def starts_for(target):
    out = []
    for fw, fz in [(0.1, 0.1), (0.3, 0.0), (0.0, 0.3), (0.15, 0.15)]:
        x = np.zeros((len(S.TYPES), S.NS, S.NZ)); x[0] = fw; x[1] = fz
        out.append(x.ravel())
    x = np.zeros((len(S.TYPES), S.NS, S.NZ)); x[0, :, 0] = 0.3; x[1, :, 1:] = 0.2
    out.append(x.ravel())
    return out


if __name__ == "__main__":
    res = {}
    plain = S.Switch(np.zeros(NV))
    res["plain"] = dict(T_open=plain.T_open(), G_on=plain.G_on(), G_off=plain.G_off()[0], F0=plain.F0())
    for target in [60.0, 70.0, 80.0]:
        x, g = run(target, starts_for(target))
        sw = S.Switch(x); goff, gap = sw.G_off()
        res[f"{target:.0f}"] = dict(phi=x.reshape(len(S.TYPES), S.NS, S.NZ).tolist(), G_on=g, T_open=sw.T_open(),
                                    G_off=goff, gap10=gap, F0=sw.F0(), vf=sw.volume_fraction(),
                                    vf_types=[float((x.reshape(len(S.TYPES), S.NS, S.NZ)[i] @ (S.zl[:-1] - S.zl[1:])).sum() / (S.H / 2) / S.NS) for i in range(len(S.TYPES))])
        print(target, {k: v for k, v in res[f"{target:.0f}"].items() if k != "phi"}, flush=True)
        # reference: uniform single-type designs meeting the same target (bisection on the volume fraction)
        for i, p in enumerate(S.TYPES):
            lo, hi = 0.0, S.PHI_CAP
            def T(f):
                y = np.zeros((len(S.TYPES), S.NS, S.NZ)); y[i] = f; return S.Switch(y).T_open()
            if T(hi) < target:
                res[f"{target:.0f}"][f"uniform_{p}"] = None; continue
            for _ in range(50):
                m = 0.5 * (lo + hi); lo, hi = (m, hi) if T(m) < target else (lo, m)
            y = np.zeros((len(S.TYPES), S.NS, S.NZ)); y[i] = 0.5 * (lo + hi)
            res[f"{target:.0f}"][f"uniform_{p}"] = dict(phi=0.5 * (lo + hi), G_on=S.Switch(y).G_on())
        print("   uniform refs", {p: res[f"{target:.0f}"][f"uniform_{p}"] for p in S.TYPES})
    json.dump(res, open("switch_opt.json", "w"), indent=1)
