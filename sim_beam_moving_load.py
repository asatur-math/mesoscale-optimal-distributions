#!/usr/bin/env python3
"""
Supplementary code: simply supported particle-reinforced Euler-Bernoulli beam under a constant force
moving at constant speed. Every particle is modelled individually (mesoscale model, see the paper, Sect. 3):
  * inertia: exact point mass (rho_i - rho_b) V,
  * stiffness: first-order Eshelby bending dipole V m z_n^2, m = n:M:n, M = (C_i - C_b):A,
  * viscoelastic particles: complex modulus E*(1+i eta) -> complex m -> modal loss factors
    (modal strain energy), zeta_j = zeta_0 + eta_j / 2.
The modal equations are integrated in closed form (no time-stepping error).

Usage
  python sim_beam_moving_load.py                                   # tungsten optimum, v = 0.6 v_cr
  python sim_beam_moving_load.py --design designs/beam_W_all.json --speed 0.45 --animate
  python sim_beam_moving_load.py --design plain --sweep            # DAF vs speed of the plain beam
Outputs (folder ./out_beam): fields .npz, 3D snapshot figure, space-time surface, optional .mp4.
Requires numpy, scipy, matplotlib (and ffmpeg for --animate).
"""
import argparse, json, os
import numpy as np
from scipy.linalg import eigh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

# ----------------------------------------------------------------------------- data
EB, NUB, RHOB = 3.5e9, 0.35, 1200.0            # epoxy matrix
L, B, H = 1.0, 0.05, 0.05                      # beam
D_P = 0.005                                    # particle diameter
VP = np.pi * D_P ** 3 / 6
ZETA0 = 0.01                                   # modal damping of the plain beam
K_SINES, N_MODES = 30, 8
PARTICLES = {  # E [Pa], nu, rho, loss factor
    "W": (411e9, 0.28, 19300.0, 0.0), "SiC": (410e9, 0.14, 3210.0, 0.0), "VE": (1.0e9, 0.45, 1100.0, 1.0)}


def dipole_modulus(E, nu, eta=0.0):
    """m = n:M:n for a sphere in the isotropic matrix, n = (1,-nu_b,-nu_b) (uniaxial beam strain).
    M = 3k J + 2g K with the closed-form Eshelby factors; complex moduli allowed (correspondence)."""
    Kb, mub = EB / (3 * (1 - 2 * NUB)), EB / (2 * (1 + NUB))
    Ki = E * (1 + 1j * eta) / (3 * (1 - 2 * nu)); mui = E * (1 + 1j * eta) / (2 * (1 + nu))
    a = (1 + NUB) / (3 * (1 - NUB)); b = 2 * (4 - 5 * NUB) / (15 * (1 - NUB))
    k = (Ki - Kb) / (1 + a * (Ki - Kb) / Kb); g = (mui - mub) / (1 + b * (mui - mub) / mub)
    tr = 1 - 2 * NUB                                   # trace of n
    dev2 = (1 + NUB) ** 2 * 2 / 3                      # |dev n|^2
    return k * tr ** 2 + 2 * g * dev2


class Beam:
    def __init__(self, particles):
        """particles: list of (x, y, z, type)."""
        kk = np.arange(1, K_SINES + 1); self.kk = kk
        A, I = B * H, B * H ** 3 / 12
        self.EI0, self.mu0 = EB * I, RHOB * A
        M = np.eye(K_SINES) * self.mu0 * L / 2
        KR = np.diag(self.EI0 * (kk * np.pi / L) ** 4 * L / 2); KI = np.zeros_like(KR)
        for x, y, z, t in particles:
            E, nu, rho, eta = PARTICLES[t]
            s = np.sin(kk * np.pi * x / L); s2 = -(kk * np.pi / L) ** 2 * s
            M += (rho - RHOB) * VP * np.outer(s, s)
            m = dipole_modulus(E, nu, eta)
            KR += VP * m.real * z ** 2 * np.outer(s2, s2); KI += VP * m.imag * z ** 2 * np.outer(s2, s2)
        lam, V = eigh(KR, M)
        self.om = np.sqrt(lam[:N_MODES]); self.V = V[:, :N_MODES]
        self.zeta = ZETA0 + 0.5 * np.einsum("km,kl,lm->m", self.V, KI, self.V) / lam[:N_MODES]
        self.wst0 = L ** 3 / (48 * self.EI0)
        self.vcr0 = np.pi / L * np.sqrt(self.EI0 / self.mu0)        # critical speed of the plain beam

    def modes(self, x):
        return np.sin(np.outer(x, self.kk) * np.pi / L) @ self.V

    def response(self, v, x, nt=400, t_after=None, n_free=None):
        """w(x, t) for a unit force crossing at speed v; closed-form damped modal solution."""
        om, z, V = self.om, self.zeta, self.V
        T = L / v; t1 = np.linspace(0, T, nt)
        Om = self.kk * np.pi * v / L
        w_, Om_, t_ = om[None, :, None], Om[None, None, :], t1[:, None, None]
        Dl = (w_ ** 2 - Om_ ** 2) ** 2 + (2 * z[None, :, None] * w_ * Om_) ** 2
        Ap = (w_ ** 2 - Om_ ** 2) / Dl; Bp = -2 * z[None, :, None] * w_ * Om_ / Dl
        wd = w_ * np.sqrt(1 - z[None, :, None] ** 2); C1 = -Bp; C2 = (z[None, :, None] * w_ * C1 - Ap * Om_) / wd
        e = np.exp(-z[None, :, None] * w_ * t_)
        q = Ap * np.sin(Om_ * t_) + Bp * np.cos(Om_ * t_) + e * (C1 * np.cos(wd * t_) + C2 * np.sin(wd * t_))
        qd = Ap * Om_ * np.cos(Om_ * t_) - Bp * Om_ * np.sin(Om_ * t_) + e * (-z[None, :, None] * w_ * (C1 * np.cos(wd * t_) + C2 * np.sin(wd * t_)) + wd * (-C1 * np.sin(wd * t_) + C2 * np.cos(wd * t_)))
        q = (q * V.T[None]).sum(2); qd = (qd * V.T[None]).sum(2)
        t_after = t_after or 1.5 * 2 * np.pi / om[0]
        t2 = np.linspace(0, t_after, (n_free or nt // 2))[1:, None]; wd1 = om * np.sqrt(1 - z ** 2)
        qf = np.exp(-z * om * t2) * (q[-1] * np.cos(wd1 * t2) + (qd[-1] + z * om * q[-1]) / wd1 * np.sin(wd1 * t2))
        t = np.r_[t1, T + t2[:, 0]]
        return t, np.vstack([q, qf]) @ self.modes(x).T            # (nt_total, nx)

    def response_train(self, v, x, n_loads=8, spacing=1.0, m_sub=60):
        """n_loads equal unit forces, spaced `spacing`, crossing at speed v (exact superposition of
        time-shifted single-load responses)."""
        T = L / v; dt = (spacing / v) / m_sub
        t_end = (n_loads - 1) * spacing / v + T + 2 * 2 * np.pi / self.om[0]
        nt_cross = int(np.ceil(T / dt)); t, W1 = self.response(v, x, nt=4 * nt_cross + 1, t_after=t_end,
                                                               n_free=4 * int(t_end / dt) + 2)
        # resample the single-load response on the uniform grid
        tg = np.arange(int(t_end / dt) + 1) * dt
        W1g = np.array([np.interp(tg, t, W1[:, j], right=0.0) for j in range(len(x))]).T
        W = np.zeros_like(W1g)
        for a in range(n_loads):
            sh = a * m_sub
            W[sh:] += W1g[:len(tg) - sh]
        return tg, W

    def daf(self, v, train=None):
        x = np.linspace(0, L, 81)
        if train:
            return np.abs(self.response_train(v, x, *train)[1]).max() / self.wst0
        return np.abs(self.response(v, x)[1]).max() / self.wst0


# ----------------------------------------------------------------------------- 3D rendering
def beam_surfaces(ax, x, w, cmap, norm, zfac, wfac, ysc):
    """deformed beam as a 3D box coloured by the deflection; cross-section scaled by ysc."""
    yb = np.array([0, B]) * ysc; zb = np.array([-H / 2, H / 2]) * ysc
    X, Yv = np.meshgrid(x, yb, indexing="ij"); C = np.repeat(w[:, None], 2, 1)
    for zc in zb:   # bottom / top faces
        ax.plot_surface(X * 1e3, Yv * 1e3, (zc - wfac * C) * 1e3, facecolors=cmap(norm(C)), shade=False, linewidth=0, rstride=1, cstride=1)
    X, Zv = np.meshgrid(x, zb, indexing="ij")
    for yc in yb:   # side faces
        ax.plot_surface(X * 1e3, np.full_like(X, yc) * 1e3, (Zv - wfac * C) * 1e3, facecolors=cmap(norm(C)), shade=False, linewidth=0, rstride=1, cstride=1)


def style3d(ax, title):
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False; pane.set_edgecolor("none")
    ax.grid(False); ax.set_yticks([]); ax.set_zticks([]); ax.set_xticks([0, 500, 1000])
    ax.set_xticklabels(["0", "x = 500 mm", "1000"]); ax.tick_params(labelsize=6, pad=-3)
    ax.set_box_aspect((1, 0.12, 0.28)); ax.view_init(elev=18, azim=-70); ax.set_title(title, fontsize=7, pad=-4)


def snapshot_figure(beam, v, particles, fname, label, train=None):
    x = np.linspace(0, L, 201)
    T = L / v
    if train:
        t, W = beam.response_train(v, x, *train)
        ipk = int(np.argmax(abs(W).max(1))); n_l, sp = train
        picks = [("first load at midspan", int(np.argmin(abs(t - 0.5 * T)))),
                 (f"load {n_l // 2 + 1} at midspan", int(np.argmin(abs(t - (n_l // 2) * sp / v - 0.5 * T)))),
                 ("peak response", ipk),
                 ("after the last load", int(np.argmin(abs(t - ((n_l - 1) * sp / v + T + 0.5 / (beam.om[0] / 2 / np.pi))))))]
    else:
        t, W = beam.response(v, x)
        picks = [(f"load at x = {f:.2f} l", int(np.argmin(abs(t - f * T)))) for f in (0.25, 0.5, 0.75)]
        picks.append(("after exit (peak free vibration)", int(len(t) // 1.5 + np.argmax(abs(W[int(len(t) // 1.5):]).max(1)))))
    wmax = abs(W).max(); norm = colors.Normalize(-wmax / beam.wst0, wmax / beam.wst0); cmap = cm.RdBu_r
    fig = plt.figure(figsize=(7.4, 6.2))
    ax = fig.add_subplot(3, 2, 1, projection="3d")
    P = np.array([(p[0], p[1], p[2]) for p in particles]) if particles else np.zeros((0, 3))
    beam_surfaces(ax, x, 0 * x, cm.Greys, colors.Normalize(-1, 8), 0, 0, 4)
    if len(P):
        col = {"W": "k", "SiC": "#2ca02c", "VE": "#9467bd"}
        cs = [col.get(p[3], "k") for p in particles]
        ax.scatter(P[:, 0] * 1e3, P[:, 1] * 4e3, (P[:, 2] * 4) * 1e3, s=0.6, c=cs, depthshade=False)
    style3d(ax, f"particle layout ({len(P)} particles; cross-section $\\times4$)")
    for k, (ttl, i) in enumerate(picks):
        ax = fig.add_subplot(3, 2, k + 2, projection="3d")
        wf = 0.12 * L / (wmax / beam.wst0)
        beam_surfaces(ax, x, W[i] / beam.wst0, cmap, norm, 1, wf, 4)
        if t[i] <= T and not train:
            wl = np.interp(v * t[i], x, W[i] / beam.wst0)
            ax.scatter([v * t[i] * 1e3], [B * 2e3], [(H * 2 - wf * wl) * 1e3 + 30], marker="v", s=30, c="k", depthshade=False)
        style3d(ax, f"{ttl}, t = {1e3*t[i]:.1f} ms")
    ax = fig.add_subplot(3, 2, 6, projection="3d")
    TT, XX = np.meshgrid(t * 1e3, x * 1e3, indexing="ij")
    ax.plot_surface(XX, TT, W / beam.wst0, facecolors=cmap(norm(W / beam.wst0)), shade=False, linewidth=0, rstride=2, cstride=2)
    if not train:
        ax.plot(v * t[t <= T] * 1e3, t[t <= T] * 1e3, 0 * t[t <= T], "k--", lw=0.6)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
    ax.set_xlabel("x (mm)", fontsize=6, labelpad=-6); ax.set_ylabel("t (ms)", fontsize=6, labelpad=-6)
    ax.set_zlabel(r"$w/w^{\rm st}_0$", fontsize=6, labelpad=-6); ax.tick_params(labelsize=5, pad=-2)
    ax.view_init(elev=30, azim=-130); ax.set_title("space-time deflection (dashed: load path)", fontsize=7, pad=-4)
    cax = fig.add_axes([0.3, 0.055, 0.4, 0.012])
    fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal").set_label(
        r"deflection $w/w^{\rm st}_0$ ($w^{\rm st}_0$: static midspan deflection of the plain beam)", fontsize=7)
    cax.tick_params(labelsize=6)
    fig.suptitle(f"{label}: $v = {v/beam.vcr0:.2f}\\,v_{{cr}}$, DAF = {wmax/beam.wst0:.3f}, $f_1$ = {beam.om[0]/2/np.pi:.1f} Hz", fontsize=8, y=0.995)
    fig.subplots_adjust(left=-0.03, right=1.0, top=0.93, bottom=0.10, wspace=-0.08, hspace=-0.05)
    fig.savefig(fname, dpi=200); plt.close(fig)
    return t, x, W


def animate(beam, v, fname, label):
    from matplotlib.animation import FuncAnimation
    x = np.linspace(0, L, 151); t, W = beam.response(v, x, nt=240)
    wmax = abs(W).max(); norm = colors.Normalize(-wmax / beam.wst0, wmax / beam.wst0)
    fig = plt.figure(figsize=(7, 3)); T = L / v
    def draw(i):
        fig.clf(); ax = fig.add_subplot(111, projection="3d")
        beam_surfaces(ax, x, W[i] / beam.wst0, cm.RdBu_r, norm, 1, 0.12 * L / (wmax / beam.wst0), 4)
        style3d(ax, f"{label}: t = {1e3*t[i]:.1f} ms" + (f", load at x = {v*t[i]:.2f} m" if t[i] <= T else ", load has left"))
    FuncAnimation(fig, draw, frames=range(0, len(t), 2)).save(fname, writer="ffmpeg", fps=20, dpi=110)
    plt.close(fig)


def load_design(arg):
    if arg == "plain":
        return {"name": "plain epoxy beam", "particles": []}
    return json.load(open(arg))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default=os.path.join(here, "designs", "beam_W_all.json"))
    ap.add_argument("--speed", type=float, default=0.6, help="load speed / critical speed of the plain beam")
    ap.add_argument("--out", default="out_beam")
    ap.add_argument("--sweep", action="store_true", help="DAF against speed")
    ap.add_argument("--animate", action="store_true")
    ap.add_argument("--train", type=int, default=0, help="number of equally spaced loads (0: single load)")
    ap.add_argument("--spacing", type=float, default=1.0, help="load spacing in a train (m)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    des = load_design(a.design); parts = [tuple(p) for p in des["particles"]]
    beam = Beam(parts)
    v = a.speed * beam.vcr0
    tr = (a.train, a.spacing) if a.train else None
    print(f"{des['name']}: {len(parts)} particles, f1..3 = {np.round(beam.om[:3]/2/np.pi, 2)} Hz, "
          f"zeta1..3 = {np.round(beam.zeta[:3], 4)}, DAF(v={a.speed} v_cr) = {beam.daf(v, tr):.3f}")
    t, x, W = snapshot_figure(beam, v, parts, os.path.join(a.out, "beam_snapshots.png"),
                              des["name"] + (f", train of {a.train} loads" if a.train else ""), train=tr)
    np.savez_compressed(os.path.join(a.out, "beam_response.npz"), t=t, x=x, w=W, wst0=beam.wst0, v=v)
    if a.sweep:
        sp = np.linspace(0.05, 1.6, 63)
        d = [beam.daf(s * beam.vcr0, tr) for s in sp]
        np.savetxt(os.path.join(a.out, "daf_sweep.csv"), np.c_[sp, d], delimiter=",", header="v/v_cr,DAF")
        print("max DAF over 0.05-1.6 v_cr:", max(d))
    if a.animate:
        animate(beam, v, os.path.join(a.out, "beam_animation.mp4"), des["name"])
    print("written to", a.out)
