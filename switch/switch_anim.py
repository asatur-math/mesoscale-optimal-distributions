"""Animation of the transient switching cycle (70 C design): beam and cold-plate pad (vertical scale
exaggerated), beam temperature, and the time histories. Writes switch_cycle.mp4 (needs ffmpeg)."""
import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import switch as S
from switch_sim import transient

opt = json.load(open("switch_opt.json"))
sw = S.Switch(np.array(opt["70"]["phi"]))
def prof(t):
    m = t / 60
    if m < 15: return 20 + 80 * m / 15
    if m < 25: return 100.0
    if m < 40: return 100 - 80 * (m - 25) / 15
    return 20.0
frames_t = np.arange(10, 45 * 60 + 1, 10)
tr, snaps = transient(sw, prof, 45 * 60, snap_times=list(frames_t))
t = np.array(tr["t"]) / 60
fig = plt.figure(figsize=(8, 5))
ax = fig.add_axes([0.1, 0.47, 0.8, 0.46]); ah = fig.add_axes([0.1, 0.1, 0.36, 0.25]); ag = fig.add_axes([0.58, 0.1, 0.36, 0.25])
norm = plt.Normalize(20, 100); cmap = plt.cm.inferno
ah.plot(t, tr["Thot"], "k-", lw=1, label="hot plate"); ah.plot(t, tr["Tc"], "C0-", lw=1, label="cold plate")
ah.set_xlabel("t (min)"); ah.set_ylabel("T (°C)"); ah.legend(frameon=False, fontsize=7)
ag.plot(t, np.array(tr["gap"]) * 1e3, "C3-", lw=1); ag.set_xlabel("t (min)"); ag.set_ylabel("gap at the pad (mm)")
m1, = ah.plot([], [], "ko", ms=4); m2, = ag.plot([], [], "ko", ms=4)
def draw(k):
    ts = frames_t[k]; s = snaps[str(int(ts))]
    ax.clear()
    w = np.array(s["w"]) * 1e3; T = np.array(s["T"]); x = S.xc * 1e3
    for i in range(len(x) - 1):
        ax.fill_between(x[i:i + 2], -w[i:i + 2] - 0.15, -w[i:i + 2] + 0.15, color=cmap(norm(T[i])), lw=0)
    ax.fill_between([37.5, 42.5], [-S.delta0 * 1e3 + 0.15] * 2, [0.45, 0.45], color="#c8803f")
    ax.fill_between([-5, 85], [0.45, 0.45], [0.7, 0.7], color="#c8803f"); ax.text(40, 0.58, "cold copper plate", ha="center", va="center", color="w", fontsize=8)
    ax.plot([0, 80], [0, 0], "k:", lw=0.5)
    for xs in (0, 80):
        ax.plot(xs, 0, "k^", ms=8)
    state = "OPEN" if s["F"] == 0 else "CLOSED (contact force %.2f N)" % s["F"]
    ax.set_title("t = %.1f min, hot plate %.1f °C: %s" % (ts / 60, prof(ts), state), fontsize=10)
    ax.set_xlim(-5, 85); ax.set_ylim(-1.6, 0.8); ax.set_xlabel("x (mm)"); ax.set_ylabel("deflection (mm)")
    i = np.argmin(np.abs(t * 60 - ts)); m1.set_data([t[i]], [tr["Tc"][i]]); m2.set_data([t[i]], [tr["gap"][i] * 1e3])
    return []
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.03).set_label("beam T (°C)")
ani = FuncAnimation(fig, draw, frames=len(frames_t), blit=False)
ani.save("switch_cycle.mp4", writer=FFMpegWriter(fps=20, bitrate=1800), dpi=110)
print("written switch_cycle.mp4")
