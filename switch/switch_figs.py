import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon
import switch as S
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8.5, "legend.fontsize": 7})
OUT = "figures/"
opt = json.load(open("switch_opt.json")); sim = json.load(open("switch_sim.json"))
CU, CU2, WC, ZC = "#c8803f", "#e8c39e", "#222222", "#1a9850"


# ------------------------------------------------------------ schematic
def beam_shape(x, state):
    """vertical offset of the beam axis (drawing units): closed = preload sag, open = buckled away."""
    amp = 0.6 if state == "closed" else 2.6
    return -amp * np.sin(np.pi * x / 80)


def draw_state(ax, state, phi):
    Hd = 2.6                      # drawn thickness (exaggerated)
    y0 = 6.0                      # beam mid-plane at the supports
    # hot plate
    ax.add_patch(Rectangle((-12, -3), 104, 3, fc=CU, ec="k", lw=0.6))
    ax.text(40, -1.5, "hot copper plate", ha="center", va="center", fontsize=7.5, color="w")
    for xa in np.linspace(5, 75, 6):
        ax.add_patch(FancyArrowPatch((xa, -7.0), (xa, -3.3), arrowstyle="-|>", mutation_scale=7, color="#d73027", lw=0.9))
    ax.text(40, -7.6, "heat input", ha="center", va="top", fontsize=7, color="#d73027")
    # supports (immovable hinges)
    for xs in (0, 80):
        ax.add_patch(Polygon([[xs - 3.2, 0], [xs + 3.2, 0], [xs, y0]], closed=True, fc="0.75", ec="k", lw=0.6))
        ax.add_patch(Circle((xs, y0), 0.8, fc="w", ec="k", lw=0.6, zorder=5))
        for k in range(5):
            ax.plot([xs - 4.2 + 0.9 * k * 2, xs - 4.2 + 0.9 * k * 2 - 1.0], [0, -0.0 - 1.0 + 1.0], color="k", lw=0)
    # beam outline (deformed) and particles
    xs_ = np.linspace(0, 80, 400); yc = y0 + beam_shape(xs_, state)
    ax.fill_between(xs_, yc - Hd / 2, yc + Hd / 2, color=CU2, ec="k", lw=0.6, zorder=2)
    rng = np.random.default_rng(4)
    nseg = S.NS; segw = 40 / nseg
    for side in (0, 1):
        for i in range(nseg):
            xa = i * segw if side == 0 else 80 - (i + 1) * segw
            for k in range(S.NZ):
                for sgn in (1, -1):
                    z_out, z_in = S.zl[k] / (S.H / 2), S.zl[k + 1] / (S.H / 2)       # 1 -> 0 (outer -> inner)
                    for p, col in [(0, WC), (1, ZC)]:
                        n = int(round(phi[p, i, k] * 40))
                        if n == 0:
                            continue
                        px = rng.uniform(xa + 0.2, xa + segw - 0.2, n)
                        pz = sgn * rng.uniform(z_in, z_out, n) * (Hd / 2 - 0.15)
                        ax.scatter(px, y0 + beam_shape(px, state) + pz, s=1.6, color=col, lw=0, zorder=3)
    # cold plate with contact pad
    pad_bot = y0 + beam_shape(np.array([40.0]), "closed")[0] + Hd / 2      # pad touches the beam when closed
    top = pad_bot
    ax.add_patch(Rectangle((-12, top + 1.2), 104, 3, fc=CU, ec="k", lw=0.6))
    ax.add_patch(Rectangle((37.5, top), 5, 1.2, fc=CU, ec="k", lw=0.6))
    ax.text(40, top + 2.7, "cold copper plate", ha="center", va="center", fontsize=7.5, color="w")
    for xa in np.linspace(8, 72, 5):
        ax.add_patch(FancyArrowPatch((xa, top + 4.5), (xa, top + 7.6), arrowstyle="-|>", mutation_scale=7, color="#4575b4", lw=0.9))
    ax.text(40, top + 7.9, "heat sink", ha="center", va="bottom", fontsize=7, color="#4575b4")
    beam_top_mid = y0 + beam_shape(np.array([40.0]), state)[0] + Hd / 2
    if state == "closed":
        # heat path
        for xa, xb in [(6, 30), (74, 50)]:
            ax.add_patch(FancyArrowPatch((xa, y0 + beam_shape(np.array([xa]), state)[0]), (xb, y0 + beam_shape(np.array([xb]), state)[0]),
                                         arrowstyle="-|>", mutation_scale=8, color="#d73027", lw=1.2, zorder=6))
        ax.add_patch(FancyArrowPatch((40, beam_top_mid - 0.5), (40, top + 2.3), arrowstyle="-|>", mutation_scale=8, color="#d73027", lw=1.2, zorder=6))
        ax.set_title(r"(a) closed: $\Theta_{\rm hot} < \Theta_{\rm s}$, contact force $F > 0$, heat flows to the cold plate")
    else:
        ax.annotate("", xy=(44.5, top), xytext=(44.5, beam_top_mid), arrowprops=dict(arrowstyle="<->", lw=0.6))
        ax.text(45.5, 0.5 * (top + beam_top_mid), "gap", fontsize=7, va="center")
        ax.annotate("contact pad", xy=(37.4, top + 0.8), xytext=(24, top + 0.6), fontsize=7, va="center", arrowprops=dict(arrowstyle="-", lw=0.5))
        ax.set_title(r"(b) open: $\Theta_{\rm hot} > \Theta_{\rm s}$, the beam buckles, contact is lost, the cold plate cools")
    ax.text(-6.5, y0 - 3.0, "immovable\nhinge", fontsize=6.5, ha="center", va="top")
    ax.set_xlim(-14, 94); ax.set_ylim(-9, top + 10.5); ax.set_aspect("auto"); ax.axis("off")


phi70 = np.array(opt["70"]["phi"])
fig = plt.figure(figsize=(7.4, 4.3))
ax1 = fig.add_axes([0.0, 0.51, 0.78, 0.44]); draw_state(ax1, "closed", phi70)
ax2 = fig.add_axes([0.0, 0.02, 0.78, 0.44]); draw_state(ax2, "open", phi70)
# legend and cross-section inset
axl = fig.add_axes([0.79, 0.55, 0.2, 0.4]); axl.axis("off"); axl.set_xlim(0, 1); axl.set_ylim(0, 1)
labs = ["outer", "middle", "inner", "inner", "middle", "outer"]
for q in range(6):
    axl.add_patch(Rectangle((0.1, 0.25 + q * 0.08), 0.4, 0.08, fc=CU2 if q % 2 else "#f2dcc6", ec="k", lw=0.4))
    axl.text(0.54, 0.29 + q * 0.08, labs[q], fontsize=5.8, va="center")
axl.plot([0.05, 0.55], [0.49, 0.49], "k-.", lw=0.4)
axl.text(0.3, 0.76, "$b = 5$ mm", ha="center", fontsize=6.5)
axl.text(0.02, 0.49, "$H = 2$ mm", va="center", ha="center", fontsize=6.5, rotation=90)
axl.text(0.3, 0.2, "cross-section: three layer\npairs (symmetric); eight\nsegments per half length", ha="center", va="top", fontsize=6)
axk = fig.add_axes([0.79, 0.1, 0.2, 0.35]); axk.axis("off")
axk.scatter([0.1], [0.8], s=10, color=WC); axk.text(0.18, 0.8, "W particles", va="center", fontsize=7)
axk.scatter([0.1], [0.65], s=10, color=ZC); axk.text(0.18, 0.65, "ZrW$_2$O$_8$ particles", va="center", fontsize=7)
axk.add_patch(Rectangle((0.05, 0.45), 0.1, 0.08, fc=CU2, ec="k", lw=0.5)); axk.text(0.18, 0.49, "copper matrix", va="center", fontsize=7)
axk.text(0.05, 0.3, "$l = 80$ mm, preload\n$\\delta_0 = 0.1$ mm at mid-span\n(vertical scale exaggerated)", fontsize=6.3, va="top")
axk.set_xlim(0, 1); axk.set_ylim(0, 1)
fig.savefig(OUT + "switch_schematic.pdf")

# ------------------------------------------------------------ optimal distributions
fig, axs = plt.subplots(2, 3, figsize=(7.4, 2.9), sharex=True, sharey=True)
xs_e = np.r_[np.linspace(0, 40, S.NS + 1)]
for j, key in enumerate(["60", "70", "80"]):
    ph = np.array(opt[key]["phi"])
    for i, (p, cm) in enumerate([("W", "Greys"), ("ZrW$_2$O$_8$", "Greens")]):
        a = axs[i, j]
        full = np.zeros((2 * S.NS, 2 * S.NZ))
        half = ph[i]                                     # (NS from support, NZ outer->inner)
        prof = np.r_[half, half[::-1]]                   # along the length
        full = np.c_[prof[:, ::-1][:, ::-1], prof[:, ::-1]]   # z: bottom outer ... top outer
        zedges = np.r_[-S.zl[:-1] * 1e3, 0, S.zl[::-1][1:] * 1e3]
        zedges = np.sort(np.r_[-S.zl * 1e3, S.zl[:-1] * 1e3])
        zz = np.unique(np.r_[-S.zl, S.zl]) * 1e3
        lay = np.r_[half[:, :], ]
        M = np.zeros((2 * S.NS, 2 * S.NZ))
        for s in range(2 * S.NS):
            seg = s if s < S.NS else 2 * S.NS - 1 - s
            for k in range(S.NZ):
                M[s, k] = ph[i, seg, k]                      # bottom outer ... bottom inner
                M[s, 2 * S.NZ - 1 - k] = ph[i, seg, k]       # top outer
        xedge = np.linspace(0, 80, 2 * S.NS + 1)
        im = a.pcolormesh(xedge, zz, M.T, cmap=cm, vmin=0, vmax=S.PHI_CAP, shading="flat")
        if i == 0:
            a.set_title(f"$\\Theta_{{\\rm s}}$ = {key} °C ($\\varphi$ = {100 * opt[key]['vf']:.1f}%)")
        if j == 0:
            a.set_ylabel(f"{p}\n$z$ (mm)")
        if i == 1:
            a.set_xlabel("$x$ (mm)")
    for i in range(2):
        pass
cb1 = fig.colorbar(axs[0, 0].collections[0], ax=axs[0, :], pad=0.01, shrink=0.9); cb1.set_label("$\\varphi_{\\rm W}$")
cb2 = fig.colorbar(axs[1, 0].collections[0], ax=axs[1, :], pad=0.01, shrink=0.9); cb2.set_label("$\\varphi_{\\rm ZrW_2O_8}$")
fig.savefig(OUT + "switch_designs.pdf", bbox_inches="tight")

# ------------------------------------------------------------ switching characteristics
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.4))
for key, c in zip(["plain", "60", "70", "80"], ["k", "C0", "C1", "C3"]):
    sw = sim["sweeps"][key]
    for br, ls in [("up", "-"), ("down", "--")]:
        d = sw[br]
        axs[0].plot(d["Th"], d["F"], ls, color=c, lw=1)
        axs[1].plot(d["Th"], np.array(d["gap"]) * 1e3, ls, color=c, lw=1)
        axs[2].plot(d["Th"], d["Q"], ls, color=c, lw=1, label=((f"$\\Theta_{{\\rm s}}$ = {key} °C" if key != "plain" else "no particles") if br == "up" else None))
axs[0].set_ylabel("contact force $F$ (N)"); axs[1].set_ylabel("gap at the pad (mm)"); axs[2].set_ylabel("heat flow to the cold plate (W)")
for a, l_ in zip(axs, "abc"):
    a.set_xlabel("hot-plate temperature (°C)"); a.set_title(f"({l_})")
axs[2].legend(frameon=False, fontsize=6.5, loc="upper right")
axs[1].plot([], [], "k-", lw=1, label="heating"); axs[1].plot([], [], "k--", lw=1, label="cooling"); axs[1].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "switch_characteristics.pdf")

# ------------------------------------------------------------ transient
tr = sim["transient"]; ref = sim["reference"]; t = np.array(tr["t"]) / 60
fig = plt.figure(figsize=(7.4, 4.6))
a1 = fig.add_axes([0.07, 0.58, 0.25, 0.36]); a2 = fig.add_axes([0.39, 0.58, 0.25, 0.36]); a3 = fig.add_axes([0.70, 0.58, 0.23, 0.36])
a1.plot(t, tr["Thot"], "k-", lw=1, label="hot plate"); a1.plot(t, tr["Tc"], "C0-", lw=1.2, label="cold plate, switch")
a1.plot(np.array(ref["t"]) / 60, ref["Tc"], "C0--", lw=1, label="cold plate, contact kept"); a1.plot(t, tr["Tmid"], "C3-", lw=0.8, label="beam at mid-span")
a1.set_ylabel("temperature (°C)"); a1.set_ylim(15, 142); a1.legend(frameon=False, fontsize=5.4, loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.6)
a2.plot(t, tr["Q"], "C0-", lw=1.2, label="switch"); a2.plot(np.array(ref["t"]) / 60, ref["Q"], "C0--", lw=1, label="contact kept")
a2.set_ylabel("heat flow (W)"); a2.legend(frameon=False, fontsize=6, loc="upper right")
a3.plot(t, tr["F"], "k-", lw=1); a3.set_ylabel("contact force (N)")
a3b = a3.twinx(); a3b.plot(t, np.array(tr["gap"]) * 1e3, "C3-", lw=1); a3b.set_ylabel("gap (mm)", color="C3"); a3b.tick_params(axis="y", colors="C3")
Fo = np.array(tr["F"]) == 0.0
edges = np.flatnonzero(np.diff(Fo.astype(int)))
t_on, t_off = t[edges[0] + 1], t[edges[1] + 1]
for a, l_ in zip([a1, a2, a3], "abc"):
    a.set_xlabel("$t$ (min)"); a.set_title(f"({l_})")
    a.axvspan(t_on, t_off, color="0.9", zorder=0)
a3.text(0.5 * (t_on + t_off), 0.5, "open", ha="center", fontsize=7, transform=a3.get_xaxis_transform())
a2.text(t_on, 0.03, " detaches", fontsize=6, transform=a2.get_xaxis_transform()); a2.text(t_off, 0.03, " reattaches", fontsize=6, transform=a2.get_xaxis_transform())
# snapshots of the beam
snaps = sim["snaps"]; keys = sorted(snaps, key=lambda k: int(k))
a4 = fig.add_axes([0.07, 0.08, 0.80, 0.36])
norm = plt.Normalize(20, 100)
for n_, k in enumerate(keys):
    s = snaps[k]; w = -np.array(s["w"]) * 1e3; T = np.array(s["T"])
    off = -1.6 * n_
    a4.scatter(S.xc * 1e3, off + w + 0 * T, c=T, cmap="inferno", norm=norm, s=4, lw=0)
    a4.plot([0, 80], [off, off], color="0.7", lw=0.4)
    a4.plot([33, 47], [off - 0.1, off - 0.1], color=CU, lw=3, solid_capstyle="butt")
    st = "open" if s["F"] == 0 else "closed"
    a4.text(82, off - 0.2, f"$t$ = {int(k)/60:.0f} min: {st}", fontsize=6.5, va="center")
a4.set_xlim(0, 100); a4.set_xlabel("$x$ (mm)"); a4.set_yticks([]); a4.set_title("(d) beam at six instants (offset per instant), coloured by temperature; bar: contact pad surface", loc="left")
for sp in ["left", "right", "top"]:
    a4.spines[sp].set_visible(False)
sm = plt.cm.ScalarMappable(norm=norm, cmap="inferno"); cb = fig.colorbar(sm, ax=a4, pad=0.01, fraction=0.03); cb.set_label("$\\Theta$ (°C)")
fig.savefig(OUT + "switch_transient.pdf")
print("ok")

# ------------------------------------------------------------ switching temperature vs volume fraction
vf = json.load(open("switch_vf.json")); ph = np.array(vf["phi"]) * 100
fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.0))
for lab, c, ls in [("W, uniform", "k", "-"), ("W, outer layers", "k", "--"), ("W, inner layers", "k", ":"),
                   ("ZrW2O8, uniform", "C2", "-"), ("ZrW2O8, outer layers", "C2", "--"), ("ZrW2O8, inner layers", "C2", ":")]:
    ax.plot(ph, vf[lab], ls, color=c, lw=1.2, label=lab.replace("ZrW2O8", "ZrW$_2$O$_8$"))
ax.set_xlabel("volume fraction in the filled layers (%)"); ax.set_ylabel("switching temperature (°C)")
ax.legend(frameon=False, fontsize=6.5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT + "switch_vf.pdf")
