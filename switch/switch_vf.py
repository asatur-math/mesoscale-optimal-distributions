"""Switching temperature against particle volume fraction for different placements (first-order model).
Writes switch_vf.json (used by switch_figs.py)."""
import numpy as np, json
import switch as S

phis = np.linspace(0, 0.3, 31)
cases = {"W, uniform": (0, slice(None)), "W, outer layers": (0, [0]), "W, inner layers": (0, [2]),
         "ZrW2O8, uniform": (1, slice(None)), "ZrW2O8, outer layers": (1, [0]), "ZrW2O8, inner layers": (1, [2])}
out = {"phi": phis.tolist()}
for lab, (p, ks) in cases.items():
    T = []
    for f in phis:
        x = np.zeros((len(S.TYPES), S.NS, S.NZ)); x[p][:, ks] = f
        T.append(S.Switch(x).T_open())
    out[lab] = T
    d = np.diff(T)
    print(f"{lab:24s} {T[0]:.2f} -> {T[-1]:.2f} C,", "increasing" if (d > 0).all() else ("decreasing" if (d < 0).all() else "non-monotone"))
json.dump(out, open("switch_vf.json", "w"))
