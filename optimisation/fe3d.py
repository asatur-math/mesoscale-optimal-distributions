"""Fully resolved 3D finite-element reference ("microscopic model") for a plate
[0,L]x[0,L]x[-h,h] containing spherical inclusions. gmsh (OCC) + scikit-fem, P2 tets,
pyamg-preconditioned CG. Anisotropic (Mandel) stiffness and thermal stresses supported.
"""
import numpy as np
import gmsh
import scipy.sparse as sp
import pyamg
from skfem import (MeshTet, Basis, FacetBasis, ElementTetP2, ElementVector,
                   BilinearForm, LinearForm, condense, solve)
from skfem.helpers import grad, dot
from tensors import S2
GRADE = 4.0


def build_mesh(L, h, centers, d, patch, size_far=0.35, size_near_fac=0.30, path="/tmp/m.msh"):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("plate")
    occ = gmsh.model.occ
    box = occ.addBox(0, 0, -h, L, L, 2 * h)
    sph = [occ.addSphere(c[0], c[1], c[2], d / 2) for c in centers]
    x0, x1, y0, y1 = patch
    rect = occ.addRectangle(x0, y0, h, x1 - x0, y1 - y0)
    occ.fragment([(3, box)], [(3, s) for s in sph] + [(2, rect)])
    occ.synchronize()
    # field: refine near inclusion surfaces
    if len(centers):
        sph_surfs = []
        for (dim, tag) in gmsh.model.getEntities(3):
            com = np.array(occ.getCenterOfMass(dim, tag))
            mass = occ.getMass(dim, tag)
            if mass < 0.6 * np.pi * d ** 3:
                sph_surfs += [t for (_, t) in gmsh.model.getBoundary([(dim, tag)], oriented=False)]
        f1 = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f1, "SurfacesList", sph_surfs)
        gmsh.model.mesh.field.setNumber(f1, "Sampling", 40)
        f2 = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f2, "InField", f1)
        gmsh.model.mesh.field.setNumber(f2, "SizeMin", size_near_fac * d)
        gmsh.model.mesh.field.setNumber(f2, "SizeMax", size_far)
        gmsh.model.mesh.field.setNumber(f2, "DistMin", 0.15 * d)
        gmsh.model.mesh.field.setNumber(f2, "DistMax", 0.15 * d + GRADE * (size_far - size_near_fac * d))
        gmsh.model.mesh.field.setAsBackgroundMesh(f2)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMax", size_far)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.model.mesh.generate(3)
    # extract tets with volume tag
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    X = coords.reshape(-1, 3)
    tagmap = np.zeros(node_tags.max() + 1, dtype=np.int64)
    tagmap[node_tags] = np.arange(node_tags.size)
    T, incl = [], []
    for (dim, tag) in gmsh.model.getEntities(3):
        et, _, en = gmsh.model.mesh.getElements(dim, tag)
        tets = tagmap[en[0].reshape(-1, 4)]
        T.append(tets)
        is_inc = occ.getMass(dim, tag) < 0.6 * np.pi * d ** 3 if len(centers) else False
        incl.append(np.full(len(tets), is_inc))
    gmsh.finalize()
    T = np.vstack(T)
    incl = np.concatenate(incl)
    used = np.unique(T)
    remap = -np.ones(X.shape[0], dtype=np.int64)
    remap[used] = np.arange(used.size)
    mesh = MeshTet(X[used].T.copy(), remap[T].T.copy())
    return mesh, incl


def eps_mandel(g):
    return [g[0, 0], g[1, 1], g[2, 2],
            S2 * 0.5 * (g[1, 2] + g[2, 1]), S2 * 0.5 * (g[0, 2] + g[2, 0]), S2 * 0.5 * (g[0, 1] + g[1, 0])]


def make_forms(Cm, beta=None):
    @BilinearForm
    def a(u, v, w):
        eu, ev = eps_mandel(grad(u)), eps_mandel(grad(v))
        s = 0.0
        for i in range(6):
            for j in range(6):
                if Cm[i, j] != 0.0:
                    s = s + Cm[i, j] * eu[j] * ev[i]
        return s

    lt = None
    if beta is not None:
        @LinearForm
        def lt(v, w):
            ev = eps_mandel(grad(v))
            return sum(beta[i] * ev[i] for i in range(6)) * w["theta"]
    return a, lt


class Plate3D:
    def __init__(self, L, h, centers, d, patch, bc="clamped", **kw):
        self.L, self.h, self.patch = L, h, patch
        self.mesh, self.incl = build_mesh(L, h, np.asarray(centers).reshape(-1, 3), d, patch, **kw)
        self.e = ElementVector(ElementTetP2())
        self.basis = Basis(self.mesh, self.e, intorder=1)
        m = self.mesh
        p = m.p
        x0, x1, y0, y1 = patch
        tol = 1e-9
        top = m.facets_satisfying(lambda x: (np.abs(x[2] - h) < tol) & (x[0] > x0 - tol) & (x[0] < x1 + tol)
                                  & (x[1] > y0 - tol) & (x[1] < y1 + tol))
        self.fb_top = FacetBasis(m, self.e, facets=top)
        self.patch_area = (x1 - x0) * (y1 - y0)
        # boundary dofs
        dl = self.basis.doflocs
        comp = np.zeros(self.basis.N, dtype=int)
        for c, idx in enumerate(self.basis.split_indices()):
            comp[idx] = c
        self.comp = comp
        onx = (np.abs(dl[0]) < tol) | (np.abs(dl[0] - L) < tol)
        ony = (np.abs(dl[1]) < tol) | (np.abs(dl[1] - L) < tol)
        if bc == "clamped":
            D = np.where(onx | ony)[0]
        elif bc == "ss_quarter":  # SS on x=0, y=0; symmetry on x=L, y=L
            x0f = np.abs(dl[0]) < tol; y0f = np.abs(dl[1]) < tol
            xLf = np.abs(dl[0] - L) < tol; yLf = np.abs(dl[1] - L) < tol
            D = np.where((x0f & ((comp == 2) | (comp == 1))) | (y0f & ((comp == 2) | (comp == 0)))
                         | (xLf & (comp == 0)) | (yLf & (comp == 1)))[0]
        else:  # hard simple support: w=0 and tangential in-plane displacement 0 on lateral faces
            D = np.where((onx & ((comp == 2) | (comp == 1))) | (ony & ((comp == 2) | (comp == 0))))[0]
        self.D = D
        self.vol_incl = self.element_volumes()[self.incl].sum()

    def element_volumes(self):
        p, t = self.mesh.p, self.mesh.t
        a, b, c, d = (p[:, t[i]] for i in range(4))
        return np.abs(np.einsum("ij,ij->j", b - a, np.cross(c - a, d - a, axis=0))) / 6

    def _part(self, mask, C, be, theta, chunk=12000):
        a, lt = make_forms(C, be if theta != 0.0 else None)
        els = np.where(mask)[0]
        A = None
        f = np.zeros(self.basis.N)
        for i in range(0, els.size, chunk):
            b = Basis(self.mesh, self.e, elements=els[i:i + chunk], intorder=2)
            Ak = a.assemble(b).tocsr()
            A = Ak if A is None else A + Ak
            if lt is not None:
                f += lt.assemble(b, theta=theta)
            del b, Ak
        return A, f

    def assemble(self, Cb, Ci, beta_b=None, beta_i=None, theta=0.0):
        """Returns (A_d, f_d, A_b, f_b): with inclusions and matrix-only, sharing the matrix part."""
        vols = self.element_volumes()
        self.vol_incl = vols[self.incl].sum()
        Am, fm = self._part(~self.incl, Cb, beta_b, theta)
        if self.incl.any():
            Ai, fi = self._part(self.incl, Ci, beta_i, theta)
            Aib, fib = self._part(self.incl, Cb, beta_b, theta)
            return Am + Ai, fm + fi, Am + Aib, fm + fib
        return Am, fm, Am, fm

    def pressure_load(self, p):
        @LinearForm
        def lp(v, w):
            return -p * v[2]
        return lp.assemble(self.fb_top)

    def solve(self, A, f, tol=1e-11):
        I = self.basis.complement_dofs(self.D)
        Ar = A[I][:, I].tocsr()
        fr = f[I]
        dl = self.basis.doflocs[:, I]
        c = self.comp[I]
        B = np.zeros((I.size, 6))
        for k in range(3):
            B[c == k, k] = 1.0
        x, y, z = dl
        # rotations
        B[c == 0, 3] = -y[c == 0]; B[c == 1, 3] = x[c == 1]
        B[c == 1, 4] = -z[c == 1]; B[c == 2, 4] = y[c == 2]
        B[c == 2, 5] = -x[c == 2]; B[c == 0, 5] = z[c == 0]
        if getattr(self, "_mlsrc", None) is A:
            ml = self._ml
        else:
            ml = pyamg.smoothed_aggregation_solver(Ar, B=B, max_coarse=2000)
            self._ml, self._mlsrc = ml, A
        res = []
        xr = ml.solve(fr, tol=tol, accel="cg", maxiter=600, residuals=res)
        rel = np.linalg.norm(fr - Ar @ xr) / max(np.linalg.norm(fr), 1e-300)
        if not np.isfinite(rel) or rel > 100 * tol:
            # retry with a fresh hierarchy and GMRES acceleration (robust to loss of definiteness)
            ml = pyamg.smoothed_aggregation_solver(Ar, B=B, max_coarse=2000)
            self._ml, self._mlsrc = ml, A
            res = []
            xr = ml.solve(fr, x0=xr if np.isfinite(rel) else None, tol=tol, accel="gmres", maxiter=2000, residuals=res)
            rel = np.linalg.norm(fr - Ar @ xr) / max(np.linalg.norm(fr), 1e-300)
            if rel > max(1e3 * tol, 1e-7):
                raise RuntimeError(f"linear solve failed, rel. residual {rel:.2e}")
        u = np.zeros(A.shape[0])
        u[I] = xr
        self.last_iters = len(res)
        return u

    def patch_mean_w(self, u):
        @LinearForm
        def lw(v, w):
            return v[2]
        return (lw.assemble(self.fb_top) @ u) / self.patch_area

    def probe(self, u, pts):
        """Evaluate displacement at points (3, n)."""
        P = self.basis.probes(np.asarray(pts, float))
        return np.vstack([(P @ u)]).reshape(-1)

    def strain_at(self, u, pts, hfd=1e-4):
        """Mandel strain of the FE field at points (3,n) by central differences of probes."""
        pts = np.asarray(pts, float)
        n = pts.shape[1]
        G = np.zeros((n, 3, 3))
        for j in range(3):
            dp = np.zeros((3, 1)); dp[j] = hfd
            du = self.basis.probes(pts + dp) @ u - self.basis.probes(pts - dp) @ u
            G[:, :, j] = du.reshape(3, n).T / (2 * hfd)
        return np.array([eps_mandel(G[k]) for k in range(n)])
