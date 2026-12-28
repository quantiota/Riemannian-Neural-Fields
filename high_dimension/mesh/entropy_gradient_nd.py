"""
The scalar field and the spatial entropy gradient on the mesh in dimension D, with GetFEM (Paper III, 7.4.1 to 7.4.4):
scalar_field.py and entropy_gradient.py of ../../scripts/mesh for D > 3, where FEniCS stops.

    h_h(r) = sum_n H_n phi_n(r)          phi_n: the linear shape functions, 1 at node n, 0 at every other node

GetFEM computes grad h_K, constant on each simplex K; |K| = 1 / D!. The gradient at a node (7.4.3) is the
volume-weighted average over the simplices that contain it.

The mesh is that of ../../scripts/mesh/build_mesh.py: each cube is cut into D! simplices (the Kuhn split). In 7D it has 531 billion
simplices. h_h is 0 outside the simplices that contain a node where H is not 0: GetFEM receives these simplices.

    /opt/venv/bin/python entropy_gradient_nd.py 5             # node (7, ..., 7), H = 1
    /opt/venv/bin/python entropy_gradient_nd.py 5 -16.1       # the entropy value

Runs with /opt/venv (getfem 5.6).
"""
import sys
from itertools import permutations
from math import factorial

import getfem as gf
import numpy as np

N, TOL = 15, 1e-12                                               # nodes per axis
gf.util("trace level", 0)


def simplices_of(nodes):
    """The simplices that contain at least one of the nodes: the coordinates of their corners, (n_K, D + 1, D)."""
    D = len(nodes[0])
    eye = np.eye(D, dtype=int)
    steps = np.array([np.vstack([0 * eye[:1], np.cumsum(eye[list(p)], axis=0)]) for p in permutations(range(D))])
    found = []
    for c in np.asarray(nodes, int):
        for a in range(D + 1):                                   # the node is the corner number a of the simplex
            base = c - steps[:, a]                               # the lowest corner of the cube
            ok = np.flatnonzero(((base >= 0) & (base < N - 1)).all(axis=1))
            found.append((base[ok] @ N ** np.arange(D)) * len(steps) + ok)
    found = np.unique(np.concatenate(found))                     # the number of the cube and of the permutation
    cube = np.stack([found // len(steps) // N ** a % N for a in range(D)], axis=1)
    return cube[:, None, :] + steps[found % len(steps)]


class EntropyField:
    """The scalar field h_h in GetFEM. values: {node: entropy}, 0 at every other node."""

    def __init__(self, values):
        self.values = values
        corners = simplices_of(list(values))
        D = corners.shape[2]
        self.V, S = np.unique(corners.reshape(-1, D), axis=0, return_inverse=True)     # the nodes
        self.S = S.reshape(-1, D + 1)                                                  # the simplices
        index = {tuple(p): k for k, p in enumerate(self.V.tolist())}
        self.H = np.zeros(len(self.V))
        for node, value in values.items():
            self.H[index[tuple(node)]] = value
        self.mesh = gf.Mesh("empty", D)
        cv = np.ravel(self.mesh.add_convex(gf.GeoTrans(f"GT_PK({D},1)"), self.V[self.S].transpose(2, 1, 0).astype(float)))
        self.mf = gf.MeshFem(self.mesh, 1)                       # h_h: linear on each simplex
        self.mf.set_fem(gf.Fem(f"FEM_PK({D},1)"))
        self.mg = gf.MeshFem(self.mesh, 1)                       # grad h_K: constant on each simplex
        self.mg.set_fem(gf.Fem(f"FEM_PK({D},0)"))
        self.dof = np.array([index[tuple(p)] for p in np.rint(self.mf.basic_dof_nodes().T).astype(int).tolist()])
        self.cell_dof = np.ravel(self.mg.basic_dof_from_cvid(cv)[0])

    def centers(self):
        """h_h at the centre of each simplex."""
        return gf.compute_interpolate_on(self.mf, self.H[self.dof], self.mg)[self.cell_dof]

    def element_gradients(self, H=None):
        """grad h_K, one vector per simplex, in the order of S."""
        H = self.H if H is None else H
        return gf.compute_gradient(self.mf, H[self.dof], self.mg).T[self.cell_dof]

    def nodal_gradients(self):
        """g_n at every node of V: all the simplices of the mesh that contain the node have |K| = 1 / D!, and grad h_K = 0
        on those that GetFEM did not receive."""
        grad_K, num = self.element_gradients(), np.zeros(self.V.shape)
        for a in range(self.S.shape[1]):
            np.add.at(num, self.S[:, a], grad_K)
        return num / np.array([len(simplices_of([p])) for p in self.V])[:, None]


def paper_gradients(V, S, H):
    """grad h_K from the formula of 7.4.2 directly (independent of GetFEM), and |K|."""
    D = V.shape[1]
    J = np.transpose(V[S[:, 1:]] - V[S[:, :1]], (0, 2, 1)).astype(float)               # columns r_1 - r_0, ..., r_D - r_0
    grad_phi = np.einsum("kij,aj->kai", np.linalg.inv(np.transpose(J, (0, 2, 1))), np.vstack([-np.ones(D), np.eye(D)]))
    return np.einsum("ka,kai->ki", H[S], grad_phi), np.abs(np.linalg.det(J)) / factorial(D)


if __name__ == "__main__":
    D = int(sys.argv[1])
    value = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    node = (7,) * D
    field = EntropyField({node: value})
    V, S, H, checks = field.V, field.S, field.H, []
    grad_K, g = field.element_gradients(), field.nodal_gradients()
    print(f"{D}D: node {node}: H = {value:g}, 0 elsewhere; {len(S)} simplices contain it, of {(N - 1) ** D * factorial(D)}")

    def check(text, ok):
        checks.append(bool(ok))
        print(f"{len(checks)}. {text}: {'ok' if ok else 'FAILED'}")

    p_grad, p_vol = paper_gradients(V, S, H)
    check(f"h_h at the centre of each simplex = H / {D + 1}", np.abs(field.centers() - value / (D + 1)).max() < 1e-10)
    check("grad h_K (GetFEM) = the formula of 7.4.2", np.abs(grad_K - p_grad).max() < 1e-10)
    check(f"|K| = 1/{D}! for every simplex", np.allclose(p_vol, 1 / factorial(D), rtol=1e-9))
    check(f"(D + 1)! = {factorial(D + 1)} simplices contain the node, grad h_K != 0 on each",
          len(S) == factorial(D + 1) and (np.linalg.norm(grad_K, axis=1) > TOL).all())
    at = (V == np.array(node)).all(axis=1)
    check(f"g_n != 0 at its {2 * (2 ** D - 1)} neighbours, g = 0 at the node",
          (~at).sum() == 2 * (2 ** D - 1) and (np.linalg.norm(g[~at], axis=1) > TOL).all() and np.abs(g[at]).max() < 1e-10)
    a = np.linspace(-0.5, 0.5, D)
    check("a linear field H = a . r + 1 gives grad h_K = a", np.abs(field.element_gradients(V @ a + 1) - a).max() < 1e-10)
    R = np.random.default_rng(0).uniform(-160, 0, len(V))
    G = field.element_gradients(R)
    err = max(np.abs((G * (V[S[:, q]] - V[S[:, p]])).sum(axis=1) - (R[S[:, q]] - R[S[:, p]])).max()
              for p in range(D + 1) for q in range(p + 1, D + 1))
    check("grad h_K . dx = H_j - H_i on every edge of every simplex", err < 1e-10)
    print("all checks passed" if all(checks) else "some checks FAILED")
