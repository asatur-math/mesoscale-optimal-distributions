"""Resolved unit-cell computations for a simple-cubic array of spheres (step ii).
Cell [0,1]^3, sphere at the centre. Symmetry boundary conditions (exact for a cubic array under
normal loadings): elastic C11*, C12* (uniaxial strain), thermal stress beta* (constrained heating),
conductivity kappa* (unit temperature drop). Compared with dilute (first-order), Mori-Tanaka and
rule-of-mixtures estimates."""
import numpy as np, gmsh, json, sys
import scipy.sparse.linalg as spla
from skfem import MeshTet, Basis, ElementTetP2, ElementVector, BilinearForm, LinearForm, condense, solve
from skfem.helpers import grad, dot
from tensors import iso_C
from fe3d import make_forms, eps_mandel


def amg_solve(A, b, x, D):
    import pyamg
    I = np.setdiff1d(np.arange(A.shape[0]), D)
    rhs = b[I] - A[I][:, D] @ x[D]
    Ar = A[I][:, I].tocsr()
    ml = pyamg.smoothed_aggregation_solver(Ar, max_coarse=1000)
    xi = ml.solve(rhs, tol=1e-11, accel="cg", maxiter=1000)
    out = x.copy(); out[I] = xi
    return out


def cell_mesh(r, hmin=0.025, hmax=0.08):
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    b = occ.addBox(0, 0, 0, 1, 1, 1); s = occ.addSphere(0.5, 0.5, 0.5, r)
    occ.fragment([(3, b)], [(3, s)]); occ.synchronize()
    surf = []
    for (dim, tag) in gmsh.model.getEntities(3):
        if occ.getMass(dim, tag) < 4.2 * r ** 3 + 1e-9 and abs(occ.getMass(dim, tag) - 4 / 3 * np.pi * r ** 3) < 1e-3:
            surf += [t for (_, t) in gmsh.model.getBoundary([(dim, tag)], oriented=False)]
    f1 = gmsh.model.mesh.field.add("Distance"); gmsh.model.mesh.field.setNumbers(f1, "SurfacesList", surf)
    f2 = gmsh.model.mesh.field.add("Threshold"); gmsh.model.mesh.field.setNumber(f2, "InField", f1)
    gmsh.model.mesh.field.setNumber(f2, "SizeMin", hmin); gmsh.model.mesh.field.setNumber(f2, "SizeMax", hmax)
    gmsh.model.mesh.field.setNumber(f2, "DistMin", 0.02); gmsh.model.mesh.field.setNumber(f2, "DistMax", 0.25)
    gmsh.model.mesh.field.setAsBackgroundMesh(f2)
    for o in ["Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"]:
        gmsh.option.setNumber(o, 0)
    gmsh.model.mesh.generate(3)
    nt, xyz, _ = gmsh.model.mesh.getNodes(); X = xyz.reshape(-1, 3)
    mp = np.zeros(nt.max() + 1, int); mp[nt] = np.arange(nt.size)
    T, inc = [], []
    for (dim, tag) in gmsh.model.getEntities(3):
        _, _, en = gmsh.model.mesh.getElements(dim, tag)
        t = mp[en[0].reshape(-1, 4)]; T.append(t)
        inc.append(np.full(len(t), abs(occ.getMass(dim, tag) - 4 / 3 * np.pi * r ** 3) < 1e-3))
    gmsh.finalize()
    T = np.vstack(T); inc = np.concatenate(inc)
    used = np.unique(T); rm = -np.ones(len(X), int); rm[used] = np.arange(used.size)
    return MeshTet(X[used].T.copy(), rm[T].T.copy()), inc


def elastic(mesh, inc, Cb, Ci, bb=None, bi=None):
    e = ElementVector(ElementTetP2())
    full = Basis(mesh, e, intorder=2)
    parts = [(Basis(mesh, e, elements=np.where(~inc)[0], intorder=2), Cb, bb),
             (Basis(mesh, e, elements=np.where(inc)[0], intorder=2), Ci, bi)]
    A = sum(make_forms(C)[0].assemble(b) for b, C, _ in parts).tocsr()
    dl = full.doflocs; comp = np.zeros(full.N, int)
    for c, idx in enumerate(full.split_indices()):
        comp[idx] = c
    on0 = [np.isclose(dl[k], 0) & (comp == k) for k in range(3)]
    on1 = [np.isclose(dl[k], 1) & (comp == k) for k in range(3)]
    D = np.where(on0[0] | on0[1] | on0[2] | on1[0] | on1[1] | on1[2])[0]

    def avg_stress(u, theta=0.0):
        S = np.zeros(6)
        for b, C, be in parts:
            @LinearForm
            def dummy(v, w):
                return 0 * v[0]
            # volume average of stress components via quadrature
            gu = b.interpolate(u)
            E = eps_mandel(grad(gu))
            dx = b.dx
            for a in range(6):
                sa = sum(C[a, j] * E[j] for j in range(6))
                if be is not None and theta:
                    sa = sa - be[a] * theta
                S[a] += (sa * dx).sum()
        return S

    # uniaxial strain e11 = 1
    x = np.zeros(full.N); x[np.where(on1[0])[0]] = 1.0
    u = amg_solve(A, np.zeros(full.N), x, D)
    S = avg_stress(u)
    out = dict(C11=S[0], C12=S[1])
    if bb is not None:
        f = np.zeros(full.N)
        for b, C, be in parts:
            f += make_forms(C, be)[1].assemble(b, theta=1.0)
        u = amg_solve(A, f, np.zeros(full.N), D)
        S = avg_stress(u, 1.0)
        out["beta"] = -S[0]
    return out


def conduction(mesh, inc, kb, ki):
    e = ElementTetP2()
    full = Basis(mesh, e, intorder=2)
    @BilinearForm
    def lap(u, v, w):
        return dot(grad(u), grad(v))
    A = kb * lap.assemble(Basis(mesh, e, elements=np.where(~inc)[0], intorder=2)) + \
        ki * lap.assemble(Basis(mesh, e, elements=np.where(inc)[0], intorder=2))
    dl = full.doflocs
    D0 = np.where(np.isclose(dl[0], 0))[0]; D1 = np.where(np.isclose(dl[0], 1))[0]
    x = np.zeros(full.N); x[D1] = 1.0
    A = A.tocsr(); T = amg_solve(A, np.zeros(full.N), x, np.r_[D0, D1])
    return float(T @ (A @ T))          # = kappa_eff * |grad T|^2 * V with |grad T| = 1, V = 1


MAT = {"epoxy": (3.5, 0.35, 60e-6, 0.2), "W": (411, 0.28, 4.5e-6, 170), "SiC": (410, 0.14, 4e-6, 120),
       "ZrW2O8": (88, 0.30, -9e-6, 0.6), "Cu": (120, 0.34, 17e-6, 400)}


def estimates(part, phi):
    Eb, nub, ab, kb = MAT["epoxy"]; Ei, nui, ai, ki = MAT[part]
    Kb, mub = Eb / (3 * (1 - 2 * nub)), Eb / (2 * (1 + nub)); Ki, mui = Ei / (3 * (1 - 2 * nui)), Ei / (2 * (1 + nui))
    aE = (1 + nub) / (3 * (1 - nub)); bE = 2 * (4 - 5 * nub) / (15 * (1 - nub))
    AK = 1 / (1 + aE * (Ki - Kb) / Kb); Am = 1 / (1 + bE * (mui - mub) / mub); Ak = 3 * kb / (ki + 2 * kb)
    res = {}
    for sch, den in [("dilute", (1, 1, 1)), ("MT", ((1 - phi) + phi * AK, (1 - phi) + phi * Am, (1 - phi) + phi * Ak))]:
        K = Kb + phi * (Ki - Kb) * AK / den[0]; mu = mub + phi * (mui - mub) * Am / den[1]
        kap = kb + phi * (ki - kb) * Ak / den[2]
        KA = Kb * ab + phi * AK * (Ki * ai - Kb * ab) / den[0]
        res[sch] = dict(C11=K + 4 * mu / 3, C12=K - 2 * mu / 3, beta=3 * KA, kappa=kap, alpha=KA / K, E=9 * K * mu / (3 * K + mu))
    Ev = (1 - phi) * Eb + phi * Ei
    res["Voigt"] = dict(E=Ev, kappa=(1 - phi) * kb + phi * ki, alpha=(1 - phi) * ab + phi * ai)
    return res


if __name__ == "__main__":
    cases = [("W", 0.303), ("SiC", 0.303), ("ZrW2O8", 0.20), ("Cu", 0.20)]
    out = {}
    for part, phi in cases:
        r = (3 * phi / (4 * np.pi)) ** (1 / 3)
        mesh, inc = cell_mesh(r)
        Eb, nub, ab, kb = MAT["epoxy"]; Ei, nui, ai, ki = MAT[part]
        Cb, Ci = iso_C(Eb, nub), iso_C(Ei, nui)
        bb = Cb @ np.array([ab] * 3 + [0] * 3); bi = Ci @ np.array([ai] * 3 + [0] * 3)
        el = elastic(mesh, inc, Cb, Ci, bb, bi)
        kap = conduction(mesh, inc, kb, ki)
        C11, C12 = el["C11"], el["C12"]
        rec = dict(phi=phi, tets=int(mesh.t.shape[1]), C11=C11, C12=C12,
                   E=(C11 - C12) * (C11 + 2 * C12) / (C11 + C12), alpha=el["beta"] / (C11 + 2 * C12), kappa=kap,
                   est=estimates(part, phi))
        out[f"{part}_{phi}"] = rec
        e = rec["est"]
        print(f"{part} phi={phi}: tets={rec['tets']}  E/Eb: FE {rec['E']/Eb:.3f} dilute {e['dilute']['E']/Eb:.3f} MT {e['MT']['E']/Eb:.3f} Voigt {e['Voigt']['E']/Eb:.2f} | "
              f"alpha/ab: FE {rec['alpha']/ab:.3f} dil {e['dilute']['alpha']/ab:.3f} MT {e['MT']['alpha']/ab:.3f} V {e['Voigt']['alpha']/ab:.3f} | "
              f"kappa/kb: FE {kap/kb:.3f} dil {e['dilute']['kappa']/kb:.3f} MT {e['MT']['kappa']/kb:.3f} V {e['Voigt']['kappa']/kb:.1f}", flush=True)
    json.dump(out, open("cell_results.json", "w"), indent=1)
