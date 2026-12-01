"""Rule-of-mixtures optimum and mechanism decomposition for the plate (run after plate_opt.py)."""
import numpy as np, json, plate_opt as P
out = json.load(open("plate_opt.json"))
starts = {"ZrW2O8 top": np.array(out["ZrW2O8 top quarter"]["c"]), "Cu top": np.array(out["Cu top quarter"]["c"]),
          "uniform": np.array(out["uniform (both types)"]["c"])}
cv, _, _ = P.optimise("voigt", starts=starts)
w0 = P.simulate(np.zeros((2, P.nb)))
out["voigt_design"] = dict(c=cv.tolist(), J_voigt=P.simulate(cv, "voigt") / P.simulate(np.zeros((2, P.nb)), "voigt"),
                           J_dilute=P.simulate(cv) / w0, J_MT=P.simulate(cv, "mt") / w0)
json.dump(out, open("plate_opt.json", "w"))
base = dict(P.mat); opt = np.array(out["optimal"]["c"]); Eb, nub, ab, kb, rb, cb = base["epoxy"]
res = {}
for label, ov in [("full", {}), ("stiffness only", dict(a=ab, k=kb, r=rb, c=cb)), ("expansion only", dict(E=Eb, nu=nub, k=kb, r=rb, c=cb)),
                  ("conduction only", dict(E=Eb, nu=nub, a=ab, r=rb, c=cb)), ("heat capacity only", dict(E=Eb, nu=nub, a=ab, k=kb))]:
    P.mat = dict(base)
    for part in ["ZrW2O8", "Cu"]:
        E, nu, a, k, r, c = base[part]; dd = dict(E=E, nu=nu, a=a, k=k, r=r, c=c); dd.update(ov)
        P.mat[part] = (dd["E"], dd["nu"], dd["a"], dd["k"], dd["r"], dd["c"])
    res[label] = P.simulate(opt) / w0 - 1
P.mat = dict(base)
json.dump(res, open("plate_decomp.json", "w"), indent=1)
print("voigt design", out["voigt_design"]); print("decomp", res)
