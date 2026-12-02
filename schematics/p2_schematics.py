"""Schematics of Problem 1 (beam under a moving load) and Problem 2 (plate under a moving heat source)."""
import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch, Circle, Ellipse
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8.5})
OUT = "./"
EP, WC, ZC, CC = "#e9dcc3", "#222222", "#1a9850", "#c8803f"

# ------------------------------------------------------------------ Problem 1
d = json.load(open("../designs/beam_W_all.json"))
P = np.array([p[:3] for p in d["particles"]], float)
fig = plt.figure(figsize=(7.4, 2.3))
ax = fig.add_axes([0.0, 0.0, 0.74, 1.0]); ax.axis("off")
Ls, Hs = 100.0, 8.0                                   # drawing units: length 1 m -> 100, height 50 mm -> 8 (exaggerated 1.6 times)
ax.add_patch(Rectangle((0, -Hs / 2), Ls, Hs, fc=EP, ec="k", lw=0.7))
xs = P[:, 0] * Ls; zs = P[:, 2] / 0.025 * (Hs / 2)
ax.scatter(xs, zs, s=1.6, color=WC, lw=0, zorder=3)
# position of the cross-section (b)
ax.plot([Ls / 2, Ls / 2], [-Hs / 2 - 1.2, Hs / 2 + 1.2], color="0.35", ls="--", lw=0.6, zorder=4)
ax.text(Ls / 2 + 0.8, -Hs / 2 - 1.0, "(b)", fontsize=7, color="0.25", va="top")
# supports
ax.add_patch(Polygon([[0, -Hs / 2], [-2.2, -Hs / 2 - 3.2], [2.2, -Hs / 2 - 3.2]], fc="0.75", ec="k", lw=0.6))
ax.add_patch(Polygon([[Ls, -Hs / 2], [Ls - 2.2, -Hs / 2 - 2.6], [Ls + 2.2, -Hs / 2 - 2.6]], fc="0.75", ec="k", lw=0.6))
for xx in (Ls - 1.6, Ls, Ls + 1.6):
    ax.add_patch(Circle((xx, -Hs / 2 - 3.1), 0.45, fc="w", ec="k", lw=0.5))
ax.plot([-4, 4], [-Hs / 2 - 3.2] * 2, "k-", lw=0.8); ax.plot([Ls - 4, Ls + 4], [-Hs / 2 - 3.65] * 2, "k-", lw=0.8)
# moving force
xp = 30
ax.add_patch(FancyArrowPatch((xp, Hs / 2 + 8), (xp, Hs / 2 + 0.2), arrowstyle="-|>", mutation_scale=10, color="#d73027", lw=1.4))
ax.text(xp + 1.2, Hs / 2 + 6.5, "$P$", color="#d73027", fontsize=10)
ax.add_patch(FancyArrowPatch((xp + 2, Hs / 2 + 3.2), (xp + 14, Hs / 2 + 3.2), arrowstyle="-|>", mutation_scale=9, color="k", lw=0.9))
ax.text(xp + 15, Hs / 2 + 3.2, "$v$", va="center", fontsize=9)
ax.annotate("", xy=(0, -Hs / 2 - 6.5), xytext=(Ls, -Hs / 2 - 6.5), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(Ls / 2, -Hs / 2 - 7.6, "$l = 1$ m", ha="center", va="top")
ax.text(Ls / 2, -Hs / 2 - 11.5, "tungsten: outer level pair over $0.22 \\leq x/l \\leq 0.79$, second level pair over $0.42 \\leq x/l \\leq 0.63$",
        ha="center", va="top", fontsize=6.5)
ax.set_xlim(-6, 106); ax.set_ylim(-19, 16)
ax.text(-5, 14.5, "(a) side view (height exaggerated)", fontsize=8)
# cross-section at mid-span with lattice sites
a2 = fig.add_axes([0.76, 0.06, 0.22, 0.9]); a2.set_aspect("equal"); a2.axis("off")
a2.add_patch(Rectangle((-25, -25), 50, 50, fc=EP, ec="k", lw=0.7))
ys = -21.0 + 6 * np.arange(8); zl = [21.5, 15.5, 9.5, 3.5]
mid = np.abs(P[:, 0] - 0.5) < 0.00625 / 2 + 1e-9
occ = set((round(z * 1e3, 1)) for z in P[mid, 2])
for z in zl:
    for s in (1, -1):
        filled = (round(s * z, 1) in occ)
        for y in ys:
            if filled:
                a2.add_patch(Circle((y, s * z), 2.5, fc=WC, ec=WC, lw=0.3))
            else:                                                   # empty lattice site
                a2.plot(y, s * z, ".", color="0.6", ms=1.5)
a2.text(0, 27.5, "$b = 50$ mm", ha="center", fontsize=7); a2.text(28, 0, "$H = 50$ mm", rotation=90, va="center", fontsize=7)
a2.text(0, -29, "(b) cross-section at $x = l/2$:\nblack: tungsten ($d = 5$ mm),\ngray dots: empty lattice sites", ha="center", va="top", fontsize=6.5)
a2.set_xlim(-32, 32); a2.set_ylim(-42, 32)
fig.savefig(OUT + "schematic_beam.pdf")

# ------------------------------------------------------------------ Problem 2
pl = json.load(open("../designs/plate_optimal.json"))
phiZ, phiC = np.array(pl["phi"]["ZrW2O8"]), np.array(pl["phi"]["Cu"])
fig = plt.figure(figsize=(7.4, 2.9))
ax = fig.add_axes([0.0, 0.0, 0.55, 1.0]); ax.axis("off"); ax.set_aspect("equal")
# oblique projection of the plate: x right, y into the page (skewed), thickness exaggerated
def P2(x, y, z):
    return np.array([x + 0.45 * y, 0.32 * y + z])
Lp, T = 10.0, 0.9
top = [P2(0, 0, T), P2(Lp, 0, T), P2(Lp, Lp, T), P2(0, Lp, T)]
front = [P2(0, 0, 0), P2(Lp, 0, 0), P2(Lp, 0, T), P2(0, 0, T)]
side = [P2(Lp, 0, 0), P2(Lp, Lp, 0), P2(Lp, Lp, T), P2(Lp, 0, T)]
ax.add_patch(Polygon(top, fc=EP, ec="k", lw=0.7)); ax.add_patch(Polygon(front, fc="#d9c7a6", ec="k", lw=0.7))
ax.add_patch(Polygon(side, fc="#cdb894", ec="k", lw=0.7))
# source path y = l/2 and heat spot
p0, p1 = P2(0, Lp / 2, T), P2(Lp, Lp / 2, T)
ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "k--", lw=0.6)
xs_ = 3.5; c = P2(xs_, Lp / 2, T)
for r_, a_ in [(0.9, 0.25), (0.55, 0.45), (0.28, 0.9)]:
    ax.add_patch(Ellipse(c, 2 * r_, 2 * r_ * 0.32, fc="#d73027", alpha=a_, lw=0))
for dx in (-0.4, 0.0, 0.4):
    ax.add_patch(FancyArrowPatch((c[0] + dx, c[1] + 2.4), (c[0] + dx * 0.4, c[1] + 0.15), arrowstyle="-|>", mutation_scale=7, color="#d73027", lw=0.9))
ax.text(c[0] - 1.4, c[1] + 2.7, "moving heat source $Q$", color="#d73027", fontsize=7)
q = P2(xs_ + 1.5, Lp / 2, T)
ax.add_patch(FancyArrowPatch((q[0], q[1]), (q[0] + 2.2, q[1]), arrowstyle="-|>", mutation_scale=8, color="k", lw=0.9))
ax.text(q[0] + 2.4, q[1], "$v$", va="center", fontsize=9)
ax.text(P2(Lp / 2, 0, 0)[0], -0.7, "$l = 200$ mm, simply supported edges", ha="center", va="top", fontsize=7)
ax.text(P2(Lp, Lp / 2, 0)[0] + 0.4, P2(Lp, Lp / 2, 0)[1], "$2h = 4$ mm", fontsize=7, va="center")
ax.set_xlim(-0.8, 16.5); ax.set_ylim(-2.2, 7.5)
ax.text(-0.6, 7.2, "(a) plate and heat source (thickness exaggerated)", fontsize=8)
# through-thickness section with the optimal bands
a2 = fig.add_axes([0.6, 0.12, 0.38, 0.78]); a2.axis("off")
nb = len(phiZ); rng = np.random.default_rng(2)
for k in range(nb):
    z0 = 1 - (k + 1) / nb
    a2.add_patch(Rectangle((0, z0), 1, 1 / nb, fc=EP, ec="0.6", lw=0.3))
    for ph, col in [(phiZ[k], ZC), (phiC[k], CC)]:
        n = int(round(ph * 260))
        a2.scatter(rng.uniform(0.01, 0.99, n), z0 + rng.uniform(0.01, 0.99, n) / nb, s=3, color=col, lw=0)
a2.add_patch(Rectangle((0, 0), 1, 1, fc="none", ec="k", lw=0.7))
a2.text(1.03, 1 - 1 / nb, "ZrW$_2$O$_8$, $20\\%$", color=ZC, fontsize=7, va="center")
a2.text(1.03, 1 - 2.5 / nb, "Cu, $16\\%$ and $4\\%$", color="#9a5a1e", fontsize=7, va="center")
a2.text(1.03, 0.4, "epoxy", fontsize=7, va="center")
a2.annotate("heated face", xy=(0.5, 1.0), xytext=(0.5, 1.12), ha="center", fontsize=7, arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#d73027"))
a2.text(0.5, -0.06, "(b) through-thickness section: 12 bands,\noptimal volume fractions", ha="center", va="top", fontsize=6.8)
a2.set_xlim(-0.05, 1.5); a2.set_ylim(-0.25, 1.22)
fig.savefig(OUT + "schematic_plate.pdf")
print("ok")
