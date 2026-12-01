#!/usr/bin/env python3
"""
Supplementary code: simply supported particle-reinforced plate heated by a Gaussian source moving
along its upper surface. Computes and visualises temperature, deflection and thermal stresses.

Model (see the paper, Sect. 4):
  * transient heat conduction, in-plane sine series (edges at ambient temperature), finite-volume
    layers through the thickness, convection on both faces, implicit Euler;
  * quasi-static Kirchhoff plate about the neutral plane: D lap(w) = -M_T/(1-nu),
    membrane (plane-stress) problem with thermal force, simply supported (normal in-plane
    displacement free, tangential fixed);
  * particles in through-thickness bands; local properties from the first-order (dilute) mesoscale
    model: Eshelby (stiffness), Levin-type thermal-stress dipole, Maxwell (conduction), volume average
    (heat capacity).

Usage
  python sim_plate_moving_source.py                         # optimal design, figures
  python sim_plate_moving_source.py --design plain          # matrix only
  python sim_plate_moving_source.py --design designs/plate_optimal.json --animate
Outputs (folder ./out_plate): fields .npz, 3D snapshots .png/.pdf, optional .mp4 animation.
Requires numpy, scipy, matplotlib (and ffmpeg for --animate).
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

# ----------------------------------------------------------------------------- data
MAT = {  # E [Pa], nu, alpha [1/K], kappa [W/mK], rho [kg/m3], c [J/kgK]
    "epoxy": (3.5e9, 0.35, 60e-6, 0.2, 1200, 1100),
    "ZrW2O8": (88e9, 0.30, -9e-6, 0.6, 5090, 400),
    "Cu": (120e9, 0.34, 17e-6, 400.0, 8960, 385),
}
L, Hp = 0.2, 0.004                      # side, thickness
Q, r0, v, hc = 2.0, 0.005, 0.002, 10.0  # source power, radius, speed; convection coefficient
NZ, MM, DT = 24, 40, 0.5                # FV layers, sine modes per direction, time step
NU = 0.35                               # Poisson ratio used in the plate stiffnesses


def effective(phis):
    """first-order (dilute) effective E, alpha, kappa, rho*c for epoxy + phases {name: phi}."""
    Eb, nub, ab, kb, rb, cb = MAT["epoxy"]
    Kb, mub = Eb / (3 * (1 - 2 * nub)), Eb / (2 * (1 + nub))
    aE = (1 + nub) / (3 * (1 - nub)); bE = 2 * (4 - 5 * nub) / (15 * (1 - nub))
    K, mu, k, KA = Kb, mub, kb, Kb * ab
    rc = (1 - sum(phis.values())) * rb * cb
    for p, f in phis.items():
        Ei, nui, ai, ki, ri, ci = MAT[p]
        Ki, mui = Ei / (3 * (1 - 2 * nui)), Ei / (2 * (1 + nui))
        AK = 1 / (1 + aE * (Ki - Kb) / Kb); Amu = 1 / (1 + bE * (mui - mub) / mub)
        K += f * (Ki - Kb) * AK                      # Eshelby dipole, bulk part
        mu += f * (mui - mub) * Amu                  # Eshelby dipole, shear part
        KA += f * AK * (Ki * ai - Kb * ab)           # thermal-stress dipole (beta/3)
        k += f * 3 * kb * (ki - kb) / (ki + 2 * kb)  # Maxwell (heat dipole)
        rc += f * ri * ci                            # heat capacity: exact (zeroth order)
    E = 9 * K * mu / (3 * K + mu)
    return E, KA / K, k, rc


def layer_properties(design):
    """design: dict with 'bands' (n_b) and phi per type per band, from the heated face downwards."""
    z = (np.arange(NZ) + 0.5) / NZ * Hp - Hp / 2
    E, a, k, rc = (np.empty(NZ) for _ in range(4))
    nb = design.get("nb", 12)
    band = np.minimum(((Hp / 2 - z) / Hp * nb).astype(int), nb - 1)
    for i in range(NZ):
        ph = {t: design["phi"][t][band[i]] for t in design.get("phi", {})}
        E[i], a[i], k[i], rc[i] = effective(ph)
    return z, E, a, k, rc


class PlateSimulation:
    def __init__(self, design):
        self.z, self.E, self.a, self.k, self.rc = layer_properties(design)
        self.dz = Hp / NZ
        m = np.arange(1, MM + 1); self.al = m * np.pi / L
        AL, BE = np.meshgrid(self.al, self.al, indexing="ij"); self.AL, self.BE = AL.ravel(), BE.ravel()
        self.k2 = self.AL ** 2 + self.BE ** 2
        E, z, dz = self.E, self.z, self.dz
        self.z0 = (E * z).sum() / E.sum()                                  # neutral plane
        self.D = (E * (z - self.z0) ** 2).sum() * dz / (1 - NU ** 2)
        self.A = E.sum() * dz / (1 - NU ** 2)
        # tridiagonal (implicit Euler) set-up, vectorised over modes
        k, rc = self.k, self.rc
        kf = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
        self.lo = -np.r_[0, kf] / dz ** 2; up = -np.r_[kf, 0] / dz ** 2
        dg = rc / DT + (np.r_[0, kf] + np.r_[kf, 0]) / dz ** 2; dg[0] += hc / dz; dg[-1] += hc / dz
        dg = dg[:, None] + k[:, None] * self.k2[None, :]
        self.cp = np.empty_like(dg); self.den = np.empty_like(dg)
        self.den[0] = dg[0]; self.cp[0] = up[0] / self.den[0]
        for i in range(1, NZ):
            self.den[i] = dg[i] - self.lo[i] * self.cp[i - 1]; self.cp[i] = up[i] / self.den[i]
        # source projection (separable Gaussian)
        xg = np.linspace(0, L, 801); wq = np.gradient(xg); Sg = np.sin(np.outer(m, xg) * np.pi / L)
        self.Py = (Sg * np.exp(-((xg - L / 2) / r0) ** 2) * wq).sum(1) * 4 / L ** 2
        self.Sg, self.xg, self.wq = Sg, xg, wq

    def flux_modes(self, t):
        xc = v * t
        if xc > L:
            return np.zeros(MM * MM)
        Px = (self.Sg * np.exp(-((self.xg - xc) / r0) ** 2) * self.wq).sum(1)
        return (Q / (np.pi * r0 ** 2)) * np.outer(Px, self.Py).ravel()

    def run(self, t_end=None, every=1):
        """returns times and temperature modes (n_t, NZ, MM*MM)."""
        t_end = t_end or L / v + 30
        nt = int(round(t_end / DT)); Th = np.zeros((NZ, MM * MM)); T, H = [], []
        for it in range(nt):
            t = (it + 1) * DT
            rhs = self.rc[:, None] * Th / DT; rhs[-1] += self.flux_modes(t) / self.dz
            dp = np.empty_like(rhs); dp[0] = rhs[0] / self.den[0]
            for i in range(1, NZ):
                dp[i] = (rhs[i] - self.lo[i] * dp[i - 1]) / self.den[i]
            Th = np.empty_like(dp); Th[-1] = dp[-1]
            for i in range(NZ - 2, -1, -1):
                Th[i] = dp[i] - self.cp[i] * Th[i + 1]
            if (it + 1) % every == 0:
                T.append(t); H.append(Th.copy())
        return np.array(T), np.array(H)

    def mechanics(self, Th):
        """modal deflection and membrane displacements for one temperature state."""
        E, a, z, dz = self.E, self.a, self.z, self.dz
        MT = ((E * a) * (z - self.z0) * dz) @ Th
        wm = MT / ((1 - NU) * self.D * self.k2)
        n = ((E * a) * dz / (1 - NU)) @ Th
        A, AL, BE = self.A, self.AL, self.BE
        a11 = A * (AL ** 2 + (1 - NU) / 2 * BE ** 2); a22 = A * (BE ** 2 + (1 - NU) / 2 * AL ** 2)
        a12 = A * AL * BE * (NU + (1 - NU) / 2); det = a11 * a22 - a12 ** 2
        U1 = (a22 * (-AL * n) - a12 * (-BE * n)) / det; U2 = (a11 * (-BE * n) - a12 * (-AL * n)) / det
        return wm, U1, U2

    def fields(self, Th, x, y):
        """temperature (NZ, nx, ny), deflection (nx, ny), stress sigma_xx (NZ, nx, ny) on a grid."""
        sx, cx = np.sin(np.outer(self.al, x)), np.cos(np.outer(self.al, x))
        sy, cy = np.sin(np.outer(self.al, y)), np.cos(np.outer(self.al, y))
        R = lambda c: c.reshape(MM, MM)
        ss = lambda c: sx.T @ R(c) @ sy
        cc = lambda c: cx.T @ R(c) @ cy
        theta = np.array([ss(Th[j]) for j in range(NZ)])
        wm, U1, U2 = self.mechanics(Th)
        AL, BE = self.AL, self.BE
        w = ss(wm)
        e11, e22 = ss(-AL * U1), ss(-BE * U2)
        w11, w22 = ss(-AL ** 2 * wm), ss(-BE ** 2 * wm)
        sig = np.empty_like(theta)
        for j in range(NZ):
            zr = self.z[j] - self.z0
            ex, ey = e11 - zr * w11, e22 - zr * w22
            sig[j] = self.E[j] / (1 - NU ** 2) * (ex + NU * ey) - self.E[j] * self.a[j] * theta[j] / (1 - NU)
        return theta, w, sig


# ----------------------------------------------------------------------------- 3D rendering
def _face(ax, X, Y, Z, C, cmap, norm):
    ax.plot_surface(X, Y, Z, facecolors=cmap(norm(C)), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)


def render_cut(ax, x, y, zc, top, section, side, cmap, norm, zscale, w=None, wscale=0.0, title=""):
    """Half plate y in [L/2, L] (symmetric), cut at y = L/2 to show the through-thickness field.
    top: (nx, ny) field on the heated face; section: (NZ, nx) at y=L/2; side: (NZ, ny) at x=x[-1]."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    wv = np.zeros_like(X) if w is None else w
    zt = Hp / 2 * zscale + wscale * wv
    _face(ax, X * 1e3, Y * 1e3, zt * 1e3, top, cmap, norm)
    Xs, Zs = np.meshgrid(x, zc * zscale, indexing="ij")
    wsec = np.zeros(len(x)) if w is None else w[:, 0]
    _face(ax, Xs * 1e3, np.full_like(Xs, y[0]) * 1e3, (Zs + wscale * wsec[:, None]) * 1e3, section.T, cmap, norm)
    Ys, Zs2 = np.meshgrid(y, zc * zscale, indexing="ij")
    wside = np.zeros(len(y)) if w is None else w[-1, :]
    _face(ax, np.full_like(Ys, x[-1]) * 1e3, Ys * 1e3, (Zs2 + wscale * wside[:, None]) * 1e3, side.T, cmap, norm)
    ax.set_xlabel("x (mm)", fontsize=6, labelpad=-8); ax.set_ylabel("y (mm)", fontsize=6, labelpad=-8)
    ax.set_xticks([0, 100, 200]); ax.set_yticks([100, 200]); ax.set_zticks([])
    ax.tick_params(labelsize=5, pad=-3)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False; pane.set_edgecolor("none")
    ax.grid(False)
    ax.set_box_aspect((1, 0.5, 0.22)); ax.view_init(elev=28, azim=-60); ax.set_title(title, fontsize=7, pad=-2)


def snapshot_figure(sim, T, H, times, fname, label):
    x = np.linspace(0, L, 61); y = np.linspace(L / 2, L, 31)
    zc = sim.z; zscale = 12.0                                         # thickness exaggerated x12
    data = []
    for t in times:
        i = int(np.argmin(abs(T - t)))
        th, w, sg = sim.fields(H[i], x, y)
        data.append((T[i], th, w, sg))
    thmax = max(d[1].max() for d in data); wmax = max(abs(d[2]).max() for d in data)
    smax = max(abs(d[3]).max() for d in data)
    fig = plt.figure(figsize=(7.4, 1.75 * len(times) + 0.5))
    for r, (t, th, w, sg) in enumerate(data):
        nT = colors.PowerNorm(0.5, 0, thmax); nW = colors.Normalize(-wmax, wmax); nS = colors.TwoSlopeNorm(0, -smax, smax)
        ax = fig.add_subplot(len(times), 3, 3 * r + 1, projection="3d")
        render_cut(ax, x, y, zc, th[-1], th[:, :, 0], th[:, -1, :], cm.inferno, nT, zscale, title=f"temperature, t = {t:.0f} s")
        ax = fig.add_subplot(len(times), 3, 3 * r + 2, projection="3d")
        render_cut(ax, x, y, zc, w, np.tile(w[:, 0], (NZ, 1)), np.tile(w[-1, :], (NZ, 1)), cm.RdBu_r, nW, zscale,
                   w=w, wscale=0.4 * Hp * zscale / max(wmax, 1e-12), title="deflection $w$ (deformed, exaggerated)")
        ax = fig.add_subplot(len(times), 3, 3 * r + 3, projection="3d")
        render_cut(ax, x, y, zc, sg[-1], sg[:, :, 0], sg[:, -1, :], cm.coolwarm, nS, zscale, title=r"thermal stress $\sigma_{xx}$")
    for cmap_, norm_, lab, pos in [(cm.inferno, colors.PowerNorm(0.5, 0, thmax), "temperature rise (K)", 0.05),
                                   (cm.RdBu_r, colors.Normalize(-wmax * 1e6, wmax * 1e6), r"$w$ ($\mu$m)", 0.375),
                                   (cm.coolwarm, colors.Normalize(-smax / 1e6, smax / 1e6), r"$\sigma_{xx}$ (MPa)", 0.70)]:
        cax = fig.add_axes([pos, 0.055, 0.25, 0.012])
        fig.colorbar(cm.ScalarMappable(norm_, cmap_), cax=cax, orientation="horizontal").set_label(lab, fontsize=7)
        cax.tick_params(labelsize=6)
    fig.subplots_adjust(left=-0.02, right=1.02, top=0.98, bottom=0.11, wspace=-0.05, hspace=0.0)
    fig.savefig(fname, dpi=200); plt.close(fig)


def animate(sim, T, H, fname, label, stride=4):
    from matplotlib.animation import FuncAnimation
    x = np.linspace(0, L, 41); y = np.linspace(L / 2, L, 21)
    frames = list(range(0, len(T), stride))
    pre = [sim.fields(H[i], x, y) for i in frames]
    thmax = max(p[0].max() for p in pre); wmax = max(abs(p[1]).max() for p in pre)
    fig = plt.figure(figsize=(8, 3.2))
    def draw(k):
        fig.clf(); th, w, sg = pre[k]
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        render_cut(ax, x, y, sim.z, th[-1], th[:, :, 0], th[:, -1, :], cm.inferno, colors.PowerNorm(0.5, 0, thmax), 12.0,
                   title=f"{label}: temperature, t = {T[frames[k]]:.0f} s")
        ax = fig.add_subplot(1, 2, 2, projection="3d")
        render_cut(ax, x, y, sim.z, w, np.tile(w[:, 0], (NZ, 1)), np.tile(w[-1, :], (NZ, 1)), cm.RdBu_r,
                   colors.Normalize(-wmax, wmax), 12.0, w=w, wscale=0.4 * Hp * 12 / wmax, title=f"deflection, max {1e6*abs(w).max():.0f} $\\mu$m")
    FuncAnimation(fig, draw, frames=len(frames)).save(fname, writer="ffmpeg", fps=8, dpi=110)
    plt.close(fig)


def load_design(arg):
    if arg == "plain":
        return {"nb": 12, "phi": {}}
    return json.load(open(arg))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--design", default=os.path.join(here, "designs", "plate_optimal.json"))
    ap.add_argument("--out", default="out_plate")
    ap.add_argument("--animate", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    des = load_design(a.design); name = des.get("name", os.path.basename(a.design))
    sim = PlateSimulation(des)
    T, H = sim.run(every=2)
    x = np.linspace(0, L, 101)
    wmax_t = [np.abs(sim.fields(Hh, x, x)[1]).max() for Hh in H[::4]]
    print(f"{name}: max deflection during and after the transit = {1e6*max(wmax_t):.1f} um")
    np.savez_compressed(os.path.join(a.out, "plate_fields.npz"), times=T, theta_modes=H.astype(np.float32),
                        z=sim.z, E=sim.E, alpha=sim.a, kappa=sim.k, rho_c=sim.rc, wmax_t=np.array(wmax_t), t_wmax=T[::4])
    snapshot_figure(sim, T, H, [25, 50, 75, 110], os.path.join(a.out, "plate_snapshots.png"), name)
    if a.animate:
        animate(sim, T, H, os.path.join(a.out, "plate_animation.mp4"), name)
    print("written to", a.out)
