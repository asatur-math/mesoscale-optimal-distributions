"""Thermal switch: a particle-reinforced beam with immovable hinged ends, mounted on the hot plate, presses
against the cold plate at mid-span (preload delta0). Heating builds axial compression; at the switching
temperature the contact force vanishes and the beam buckles away from the cold plate.

First-order (non-interacting) mesoscale model: each particle type contributes, per unit volume fraction,
the dipole increments of the layer modulus, thermal force, conductivity and heat capacity.
Mechanics: von Karman beam, sine Galerkin basis, unilateral contact at mid-span.
Heat: 1D conduction along the beam (Biot << 1), ends at the hot-plate temperature, contact conductance
h = h_ref (F/F_ref)^0.95 + k_air/(gap + sigma) at the pad, cold plate lumped with a heat sink."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from tensors import iso_C, dipole_tensors

# ------------------------------------------------------------------ materials (SI)
MAT = {"Cu": (120e9, 0.34, 17e-6, 400.0, 8960.0, 385.0),
       "W": (411e9, 0.28, 4.5e-6, 170.0, 19300.0, 134.0),
       "ZrW2O8": (88e9, 0.30, -9e-6, 0.6, 5090.0, 400.0)}
MATRIX = "Cu"
TYPES = ["W", "ZrW2O8"]
Eb, nub, ab, kb, rhob, cb = MAT[MATRIX]
Cb = iso_C(Eb, nub); betab = Cb @ np.r_[ab, ab, ab, 0, 0, 0]
EH = np.array([1.0, -nub, -nub, 0, 0, 0]); FH = np.array([0.0, 1, 1, 0, 0, 0])
COEF = {}
for p in TYPES:
    E, nu, a, k, rho, c = MAT[p]
    Ci = iso_C(E, nu); bi = Ci @ np.r_[a, a, a, 0, 0, 0]
    M, T, _ = dipole_tensors(Cb, Ci, betab, bi)
    COEF[p] = dict(sE=EH @ M @ EH,                                     # layer modulus increment
                   sT=-EH @ (M @ (ab * (1 + nub) * FH) - T),           # thermal force per area per K
                   sK=3 * kb * (k - kb) / (k + 2 * kb),                # conductivity (heat dipole)
                   sC=rho * c - rhob * cb)                             # heat capacity (point capacities)

# ------------------------------------------------------------------ geometry and device data
L, b, H = 0.08, 5e-3, 2e-3
NS, NZ = 8, 3                    # design segments per half length, layer pairs (outer, middle, inner)
PHI_CAP = 0.3
delta0 = 0.1e-3                  # preload: mid-span pushed down by the cold plate at assembly
lpad = 5e-3                      # contact pad length (pad area lpad x b)
h_ref, F_ref, k_air, sigma_r = 1.0e4, 5.0, 0.026, 10e-6
h_side = 10.0                    # convection on the beam surfaces
G_sink = 0.1                     # cold plate to ambient (heat sink), W/K
C_cold = 40.0                    # heat capacity of the cold plate, J/K
T_amb = 20.0
NX = 160; xe = np.linspace(0, L, NX + 1); xc = 0.5 * (xe[1:] + xe[:-1]); dxs = L / NX
seg = np.minimum((np.minimum(xc, L - xc) / (L / 2) * NS).astype(int), NS - 1)   # symmetric segments
zl = np.linspace(0, H / 2, NZ + 1)[::-1]                                        # outer -> inner pair edges
J = 15; kk = np.arange(1, J + 1) * np.pi / L
PAD = np.abs(xc - L / 2) <= lpad / 2 + 1e-12


def section(phi):
    """phi: (len(TYPES), NS, NZ) volume fractions -> per-node A, D, NT, kA, cA (heat cap. per length)."""
    phi = np.asarray(phi).reshape(len(TYPES), NS, NZ)
    El = Eb + sum(phi[i] * COEF[p]["sE"] for i, p in enumerate(TYPES))
    Bl = Eb * ab + sum(phi[i] * COEF[p]["sT"] for i, p in enumerate(TYPES))
    Kl = kb + sum(phi[i] * COEF[p]["sK"] for i, p in enumerate(TYPES))
    Rl = rhob * cb + sum(phi[i] * COEF[p]["sC"] for i, p in enumerate(TYPES))
    h = zl[:-1] - zl[1:]                                  # layer thickness (each of the pair)
    I2 = (zl[:-1] ** 3 - zl[1:] ** 3) / 3
    A = 2 * b * El @ h; D = 2 * b * El @ I2; NT = 2 * b * Bl @ h; kA = 2 * b * Kl @ h; cA = 2 * b * Rl @ h
    return A[seg], D[seg], NT[seg], kA[seg], cA[seg]


class Switch:
    def __init__(self, phi):
        self.phi = np.asarray(phi, float).reshape(len(TYPES), NS, NZ)
        self.A, self.D, self.NT, self.kA, self.cA = section(self.phi)
        S2 = -(kk ** 2) * np.sin(np.outer(xc, kk))
        self.K = (S2 * (self.D * dxs)[:, None]).T @ S2
        self.G = np.diag(kk ** 2 * L / 2)
        lam, V = eigh(self.K, self.G); self.lam, self.V = lam, V       # V^T G V = I
        self.phic = np.sin(kk * L / 2); self.pc = V.T @ self.phic
        self.cA_ = (dxs / self.A).sum()
        self.Sopen = 0.5 * delta0 ** 2 / self.pc[0] ** 2               # membrane term at the onset of opening
        self.shape = np.sin(np.outer(xc, kk))

    def cT(self, Th):
        return (self.NT * Th / self.A * dxs).sum()

    def mech(self, Th):
        """Th: temperature rise along the beam (nodes) -> dict(F, gap, w (nodes), N)."""
        cT = self.cT(Th); lam, pc = self.lam, self.pc
        def parts(N):
            d = lam + N
            S = (pc ** 2 / d).sum(); qq = (pc ** 2 / d ** 2).sum()
            return S, 0.5 * delta0 ** 2 * qq / S ** 2
        def f(N):
            S, memb = parts(N)
            return N - (memb - cT) / self.cA_
        N0 = -lam[0] * (1 - 1e-12)
        if f(N0) >= 0:          # open (postbuckled away from the cold plate)
            a = np.sqrt(max(2 * (cT - self.cA_ * lam[0]), 0.0))
            q = a * self.V[:, 0] * np.sign(self.pc[0])
            w = self.shape @ q; wm = self.phic @ q
            return dict(F=0.0, gap=max(wm - delta0, 0.0), w=w, N=-lam[0], open=True)
        hi = max(1.0, abs(N0))
        while f(hi) < 0:
            hi *= 4
        N = brentq(f, N0, hi, xtol=1e-12 * hi)
        S, _ = parts(N)
        F = delta0 / S
        q = F * self.V @ (self.pc / (lam + N))
        return dict(F=F, gap=0.0, w=self.shape @ q, N=N, open=False)

    @staticmethod
    def hc(F, gap):
        return h_ref * (max(F, 0.0) / F_ref) ** 0.95 + k_air / (gap + sigma_r)

    def thermal_matrix(self, h, dt=None, cold_fixed=None):
        """linear system for nodal temperature rises Th (NX) and the cold plate rise Tc."""
        n = NX + 1
        A = np.zeros((n, n)); r = np.zeros(n)
        g = 1.0 / (0.5 * dxs / self.kA[:-1] + 0.5 * dxs / self.kA[1:])      # internal face conductances
        for i in range(NX - 1):
            A[i, i] += g[i]; A[i + 1, i + 1] += g[i]; A[i, i + 1] -= g[i]; A[i + 1, i] -= g[i]
        gend = 2 * self.kA[0] / dxs, 2 * self.kA[-1] / dxs                   # ends at the hot-plate temperature
        A[0, 0] += gend[0]; A[NX - 1, NX - 1] += gend[1]
        per = 2 * (b + H) * dxs * h_side
        A[np.arange(NX), np.arange(NX)] += per
        gc = h * b * dxs * PAD                                                # contact sink per node
        A[np.arange(NX), np.arange(NX)] += gc; A[np.arange(NX), NX] -= gc
        A[NX, np.arange(NX)] -= gc; A[NX, NX] += gc.sum() + G_sink
        self._gend = gend
        return A

    def steady(self, dTh, h, cold_fixed=None):
        A = self.thermal_matrix(h); r = np.zeros(NX + 1)
        r[0] += self._gend[0] * dTh; r[NX - 1] += self._gend[1] * dTh
        if cold_fixed is not None:
            A[NX, :] = 0; A[NX, NX] = 1; r[NX] = cold_fixed
        z = np.linalg.solve(A, r)
        return z[:NX], z[NX]

    # -------------------------------------------------------------- design quantities
    def T_open(self):
        """hot-plate temperature at which the contact force vanishes on heating (closed branch, F -> 0)."""
        Th1, _ = self.steady(1.0, self.hc(0.0, 0.0))
        return T_amb + (self.cA_ * self.lam[0] + self.Sopen) / self.cT(Th1)

    def F0(self):
        return self.mech(np.zeros(NX))["F"]

    def G_on(self):
        """switch conductance in the closed state at assembly temperature (cold plate held fixed)."""
        Th, _ = self.steady(1.0, self.hc(self.F0(), 0.0), cold_fixed=0.0)
        return float(((self.hc(self.F0(), 0.0) * b * dxs * PAD) * Th).sum())

    def G_off(self, dT_over=10.0):
        """conductance in the open state, dT_over above the switching temperature (open branch)."""
        dTh = self.T_open() - T_amb + dT_over
        Th = np.full(NX, dTh); gap = 0.0
        for _ in range(60):
            m = self.mech(Th); gap = m["gap"]
            Th_new, _ = self.steady(dTh, self.hc(0.0, gap), cold_fixed=0.0)
            if np.abs(Th_new - Th).max() < 1e-9:
                break
            Th = Th_new
        return float(((self.hc(0.0, gap) * b * dxs * PAD) * Th).sum()) / dTh, gap

    def volume_fraction(self):
        h = zl[:-1] - zl[1:]
        return float((self.phi.sum(0) @ h).sum() / (H / 2) / NS)


if __name__ == "__main__":
    s = Switch(np.zeros((len(TYPES), NS, NZ)))
    print({p: {k: (v / 1e9 if k in ('sE',) else v) for k, v in COEF[p].items()} for p in COEF})
    print("plain: Theta_cr uniform %.2f K, T_open %.2f C, F0 %.3f N, G_on %.4f W/K, G_off" % (
        s.cA_ * s.lam[0] / s.cT(np.ones(NX)), s.T_open(), s.F0(), s.G_on()), s.G_off())
    for p in TYPES:
        ph = np.zeros((len(TYPES), NS, NZ)); ph[TYPES.index(p)] = PHI_CAP
        s = Switch(ph); print(p, "30%% everywhere: T_open %.2f C, G_on %.4f, F0 %.3f" % (s.T_open(), s.G_on(), s.F0()))
    ph = np.zeros((len(TYPES), NS, NZ)); ph[0, :, 0] = 0.3; ph[1, :, 1:] = 0.3
    s = Switch(ph); print("W outer + ZrW inner 30%%: T_open %.2f C, G_on %.4f" % (s.T_open(), s.G_on()))
