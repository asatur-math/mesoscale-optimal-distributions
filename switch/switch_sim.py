"""Switching behaviour of the optimal thermal switches: quasi-static heating/cooling branches (hysteresis)
and a transient run with a hot-plate temperature cycle (cold plate with heat capacity and heat sink)."""
import numpy as np, json
import switch as S


def contact_state(sw, Th):
    m = sw.mech(Th)
    return m, sw.hc(m["F"], m["gap"])


def steady(sw, dTh, Th0, it=400, relax=0.5):
    """fixed point Th = thermal(h(mech(Th))) starting from Th0 (follows the branch of Th0)."""
    Th = Th0.copy()
    for _ in range(it):
        m, h = contact_state(sw, Th)
        Tn, Tc = sw.steady(dTh, h)
        if np.abs(Tn - Th).max() < 1e-8:
            break
        Th = (1 - relax) * Th + relax * Tn
    m, h = contact_state(sw, Th)
    Tn, Tc = sw.steady(dTh, h)
    Q = float(((h * S.b * S.dxs * S.PAD) * (Tn - Tc)).sum())
    return Tn, dict(F=m["F"], gap=m["gap"], Q=Q, Tc=Tc + S.T_amb, open=m["open"], Tmean=Tn.mean() + S.T_amb, w=m["w"])


def sweep(sw, Tmax=100.0, dT=0.25):
    up, down = [], []
    Th = np.zeros(S.NX)
    for T in np.arange(S.T_amb, Tmax + 1e-9, dT):
        Th, r = steady(sw, T - S.T_amb, Th); up.append((T, r))
    for T in np.arange(Tmax, S.T_amb - 1e-9, -dT):
        Th, r = steady(sw, T - S.T_amb, Th); down.append((T, r))
    pack = lambda br: {k: [float(r[k]) for _, r in br] for k in ["F", "gap", "Q", "Tc", "Tmean"]} | {"Th": [float(T) for T, _ in br]}
    return pack(up), pack(down)


def transient(sw, profile, t_end, dt=0.5, snap_times=(), frozen_h=None):
    n = S.NX
    Cn = sw.cA * S.dxs                                   # heat capacity of the beam nodes
    Th = np.zeros(n); Tc = 0.0; out = dict(t=[], Thot=[], Tc=[], F=[], gap=[], Q=[], wmid=[], Tmid=[]); snaps = {}
    t = 0.0
    while t < t_end - 1e-9:
        t += dt
        dTh = profile(t) - S.T_amb
        m, h = contact_state(sw, Th)
        if frozen_h is not None:
            h = frozen_h
        A = sw.thermal_matrix(h); r = np.zeros(n + 1)
        r[0] += sw._gend[0] * dTh; r[n - 1] += sw._gend[1] * dTh
        cap = np.r_[Cn, S.C_cold] / dt
        A[np.arange(n + 1), np.arange(n + 1)] += cap
        r += cap * np.r_[Th, Tc]
        z = np.linalg.solve(A, r); Th, Tc = z[:n], z[n]
        Q = float(((h * S.b * S.dxs * S.PAD) * (Th - Tc)).sum())
        out["t"].append(t); out["Thot"].append(profile(t)); out["Tc"].append(Tc + S.T_amb); out["F"].append(m["F"])
        out["gap"].append(m["gap"]); out["Q"].append(Q); out["wmid"].append(float(np.interp(S.L / 2, S.xc, m["w"])))
        out["Tmid"].append(float(np.interp(S.L / 2, S.xc, Th)) + S.T_amb)
        for ts in snap_times:
            if abs(t - ts) < dt / 2:
                snaps[str(int(ts))] = dict(T=(Th + S.T_amb).tolist(), w=m["w"].tolist(), F=m["F"], gap=m["gap"])
    return out, snaps


if __name__ == "__main__":
    opt = json.load(open("switch_opt.json"))
    res = {"sweeps": {}}
    for key in ["60", "70", "80"]:
        sw = S.Switch(np.array(opt[key]["phi"]))
        up, down = sweep(sw)
        res["sweeps"][key] = dict(up=up, down=down)
        # switching temperatures from the branches
        To = next(T for T, F in zip(up["Th"], up["F"]) if F == 0.0)
        Tcl = next(T for T, F in zip(down["Th"], down["F"]) if F > 0.0)
        res["sweeps"][key]["T_open_sweep"] = To; res["sweeps"][key]["T_close_sweep"] = Tcl
        print(key, "design T_open %.2f | sweep: opens at %.2f, closes at %.2f" % (opt[key]["T_open"], To, Tcl), flush=True)
    # transient: hot plate 20 -> 100 C in 15 min, hold to 25 min, back to 20 C at 40 min, hold to 45 min
    def prof(t):
        m = t / 60
        if m < 15: return 20 + 80 * m / 15
        if m < 25: return 100.0
        if m < 40: return 100 - 80 * (m - 25) / 15
        return 20.0
    sw = S.Switch(np.array(opt["70"]["phi"]))
    tr, snaps = transient(sw, prof, 45 * 60, snap_times=[300, 540, 660, 1200, 1980, 2400])
    res["transient"] = tr; res["snaps"] = snaps
    t = np.array(tr["t"]); F = np.array(tr["F"])
    i_open = np.argmax(F == 0); i_close = i_open + np.argmax(F[i_open:] > 0)
    print("transient: opens at t = %.1f min (T_hot %.1f C, T_cold %.1f C); closes at t = %.1f min (T_hot %.1f C); max T_cold %.1f C" %
          (t[i_open] / 60, tr["Thot"][i_open], tr["Tc"][i_open], t[i_close] / 60, tr["Thot"][i_close], max(tr["Tc"])))
    res["transient_events"] = dict(t_open=t[i_open], T_open=tr["Thot"][i_open], t_close=t[i_close], T_close=tr["Thot"][i_close], Tc_max=max(tr["Tc"]))
    # reference: contact kept (contact conductance frozen at its assembly value)
    ref, _ = transient(sw, prof, 45 * 60, frozen_h=sw.hc(sw.F0(), 0.0))
    res["reference"] = dict(t=ref["t"], Tc=ref["Tc"], Q=ref["Q"])
    print("reference max T_cold %.1f C" % max(ref["Tc"]))
    json.dump(res, open("switch_sim.json", "w"))
