import numpy as np, json, beam_opt as B
o = json.load(open("beam_ve_train.json"))
for key, fn in [("SiC + VE", "beam_SiC_VE_train"), ("VE only", "beam_VE_train"), ("SiC only", "beam_SiC_train")]:
    c = np.array(o[key]["c"]).reshape(2, B.ncell, B.nlev)
    parts = []
    used = np.zeros((B.ncell, B.nlev), int)
    for t, mat in enumerate(["SiC", "VE"]):
        n = c[t] * B.cap; target = int(round(n.sum())); base = np.floor(n).astype(int)
        rem = (n - base).ravel(); short = target - base.sum()
        if short > 0:
            base.ravel()[np.argsort(-rem)[:short]] += 1
        for ic in range(B.ncell):
            xs = B.xe[ic] + (np.arange(B.ncol) + 0.5) * (B.L / B.ncell) / B.ncol
            for il in range(B.nlev):
                slots = [(x, sg * B.zlev[il], k) for x in xs for sg in (1, -1) for k in range(B.nwid)]
                order = np.argsort([abs(x - (B.xe[ic] + B.xe[ic + 1]) / 2) for x, _, _ in slots], kind="stable")
                take = [slots[j] for j in order[used[ic, il]:used[ic, il] + base[ic, il]]]
                used[ic, il] += base[ic, il]
                parts += [[float(x), float(B.cover + B.d / 2 + k * B.s), float(z), mat] for x, z, k in take]
    json.dump({"name": f"{key} particles, optimum for a train of 8 loads, v/v_cr in [0.3,0.7]",
               "units": "m; z from the neutral axis, y from a side face", "particles": parts},
              open(f"../designs/{fn}.json", "w"))
    print(fn, len(parts), {m: sum(p[3] == m for p in parts) for m in ["SiC", "VE"]})
