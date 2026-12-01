import numpy as np, json, beam_opt as B
from collections import defaultdict
def particles(c, mat):
    _, parts = B.realise(np.array(c))
    cnt = defaultdict(int); out = []
    for x, z in parts:
        k = (round(x, 9), round(z, 9)); i = cnt[k]; cnt[k] += 1
        y = B.cover + B.d / 2 + i * B.s
        out.append([float(x), float(y - B.b / 2 + B.b / 2), float(z), mat])
    return out
o = json.load(open("beam_opt.json")); s = json.load(open("beam_sic.json"))["sic"]
D = {"beam_W_all": ("tungsten, optimum for all speeds", o["all_corr"]["c"], "W"),
     "beam_W_low": ("tungsten, optimum for v/v_cr in [0.2,0.45]", o["low_corr"]["c"], "W"),
     "beam_W_high": ("tungsten, optimum for v/v_cr in [0.8,1.3]", o["high_corr"]["c"], "W"),
     "beam_W_ruleofmixtures": ("tungsten, optimum of the rule-of-mixtures model", o["all_voigt"]["c"], "W"),
     "beam_SiC_all": ("SiC, optimum for all speeds", s["all"]["c"], "SiC"),
     "beam_SiC_low": ("SiC, optimum for v/v_cr in [0.2,0.45]", s["low"]["c"], "SiC"),
     "beam_SiC_high": ("SiC, optimum for v/v_cr in [0.8,1.3]", s["high"]["c"], "SiC")}
for fn, (name, c, mat) in D.items():
    P = particles(c, mat)
    json.dump({"name": name, "units": "m; z from the neutral axis, y from a side face", "particles": P},
              open(f"../designs/{fn}.json", "w"))
    print(fn, len(P))
