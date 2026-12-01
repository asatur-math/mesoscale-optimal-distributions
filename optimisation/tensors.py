"""Tensor utilities: Mandel notation, Hill polarization tensor of a sphere in an
anisotropic matrix, elastic/thermal dipole (polarization) tensors.

Mandel ordering: [11, 22, 33, 23, 13, 12], shear entries scaled by sqrt(2), so that
double contraction A:B is the plain matrix/vector product.
"""
import numpy as np

S2 = np.sqrt(2.0)
IDX = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
W = np.array([1, 1, 1, S2, S2, S2])


def iso_C(E, nu):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] += 2 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = 2 * mu  # Mandel
    return C


def ti_C(E, E3, nu12, nu13, G13):
    """Transversely isotropic, symmetry axis x3. Returns Mandel stiffness."""
    G12 = E / (2 * (1 + nu12))
    Sv = np.zeros((6, 6))  # engineering-Voigt compliance
    Sv[0, 0] = Sv[1, 1] = 1 / E
    Sv[2, 2] = 1 / E3
    Sv[0, 1] = Sv[1, 0] = -nu12 / E
    Sv[0, 2] = Sv[2, 0] = Sv[1, 2] = Sv[2, 1] = -nu13 / E
    Sv[3, 3] = Sv[4, 4] = 1 / G13
    Sv[5, 5] = 1 / G12
    Cv = np.linalg.inv(Sv)
    return voigt_to_mandel_C(Cv)


def voigt_to_mandel_C(Cv):
    return Cv * np.outer(W, W)


def mandel_to_voigt_C(Cm):
    return Cm / np.outer(W, W)


def full4(Cm):
    """Mandel 6x6 -> full 3x3x3x3."""
    C = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(IDX):
        for b, (k, l) in enumerate(IDX):
            v = Cm[a, b] / (W[a] * W[b])
            for (p, q) in {(i, j), (j, i)}:
                for (r, s) in {(k, l), (l, k)}:
                    C[p, q, r, s] = v
    return C


def to_mandel4(T):
    M = np.zeros((6, 6))
    for a, (i, j) in enumerate(IDX):
        for b, (k, l) in enumerate(IDX):
            M[a, b] = W[a] * W[b] * 0.25 * (T[i, j, k, l] + T[j, i, k, l] + T[i, j, l, k] + T[j, i, l, k])
    return M


def sphere_quad(n=48):
    """Gauss-Legendre in cos(theta) x trapezoid in phi on the unit sphere."""
    x, w = np.polynomial.legendre.leggauss(n)
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    ct, PH = np.meshgrid(x, ph, indexing="ij")
    st = np.sqrt(1 - ct ** 2)
    xi = np.stack([st * np.cos(PH), st * np.sin(PH), ct], -1).reshape(-1, 3)
    wt = (w[:, None] * np.full(ph.size, 2 * np.pi / ph.size)[None, :]).ravel()
    return xi, wt


def hill_P(Cm, n=48):
    """Hill polarization tensor of a sphere: P = (1/4pi) int sym(xi K^-1 xi) dS,
    so that the Eshelby tensor is S = P C (Mandel)."""
    C = full4(Cm)
    xi, wt = sphere_quad(n)
    K = np.einsum("ijkl,qj,ql->qik", C, xi, xi)
    Ki = np.linalg.inv(K)
    T = np.einsum("q,qi,qjk,ql->ijkl", wt, xi, Ki, xi) / (4 * np.pi)
    return to_mandel4(T)


def hill_P_scalar(kap, n=48):
    """Scalar (conduction) analogue: P = (1/4pi) int xi xi^T/(xi.kap.xi) dS."""
    xi, wt = sphere_quad(n)
    den = np.einsum("qi,ij,qj->q", xi, kap, xi)
    return np.einsum("q,qi,qj->ij", wt / den, xi, xi) / (4 * np.pi)


def dipole_tensors(Cb, Ci, beta_b=None, beta_i=None, P=None):
    """Per-unit-volume elastic dipole tensor Mhat and thermal dipole that,
    for a small sphere at x_n, give the polarization stress
        tau = Mhat eps_b(x_n) - That * theta_b(x_n).
    Mhat = (I + dC P)^-1 dC = dC A,  A = (I + P dC)^-1 (strain concentration)."""
    if P is None:
        P = hill_P(Cb)
    dC = Ci - Cb
    L = np.linalg.inv(np.eye(6) + dC @ P)
    Mhat = L @ dC
    That = None
    if beta_b is not None:
        That = L @ (beta_i - beta_b)
    return Mhat, That, P


if __name__ == "__main__":
    # validate Hill tensor against closed-form isotropic Eshelby tensor for a sphere
    nu = 0.3
    Cb = iso_C(1.0, nu)
    P = hill_P(Cb)
    S = P @ Cb
    a = (1 + nu) / (3 * (1 - nu))
    b = 2 * (4 - 5 * nu) / (15 * (1 - nu))
    J = np.zeros((6, 6)); J[:3, :3] = 1 / 3
    Kd = np.eye(6) - J
    print("Eshelby err:", np.abs(S - (a * J + b * Kd)).max())
    Ci = iso_C(3.0, nu)
    M, _, _ = dipole_tensors(Cb, Ci)
    # closed form: 3 dK/(1+a dK/K) J + 2 dmu/(1+b dmu/mu) Kd
    Kb, mub = 1 / (3 * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    Mcf = 3 * 2 * Kb / (1 + a * 2) * J + 2 * 2 * mub / (1 + b * 2) * Kd
    print("dipole err:", np.abs(M - Mcf).max())
    print("bulk factor", 2 / (1 + 2 * a), "shear factor", 2 / (1 + 2 * b))
    kap = np.eye(3)
    print("scalar P", np.diag(hill_P_scalar(kap)))
