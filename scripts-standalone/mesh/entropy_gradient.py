"""
The spatial entropy gradient on the mesh (Paper III, 6.4.2 to 6.4.4).

Element-wise gradient (6.4.2), constant on each tetrahedron K:

    grad h_K = sum_a H_I[a] grad phi_a,      grad phi_a = J_K^-T grad_xi phi_a,      |K| = |det J_K| / 6

Nodal gradient recovery (6.4.3), the volume-weighted average over the tetrahedra K containing node n:

    g_n = sum_{K contains n} |K| grad h_K  /  sum_{K contains n} |K|

FEniCS computes grad h_K (the gradient of the P1 field projected onto piecewise-constant vectors, DG0: exact, since
grad h_h is constant on each tetrahedron) and |K|; the recovery uses the tetrahedra of the pydec mesh.

    /usr/bin/python3 entropy_gradient.py                  # node (7, 7, 7), H = 1
    /usr/bin/python3 entropy_gradient.py 7 7 7 -16.1      # node and entropy value

Runs with the system Python (legacy FEniCS, dolfin 2019.2): see NOTE-python-environment.md.
"""
import sys
import numpy as np
import dolfin
from scalar_field import SHAPE, make_field, field_from_values

TOL = 1e-12


def element_gradients(h, mesh):
    """grad h_K (one vector per tetrahedron, in the order of mesh.cells()) and |K|, from FEniCS."""
    W = dolfin.VectorFunctionSpace(mesh, "DG", 0)
    gK = dolfin.project(dolfin.grad(h), W)
    dofs = np.array([W.dofmap().cell_dofs(c) for c in range(mesh.num_cells())])
    grad_K = gK.vector().get_local()[dofs]
    vol_K = np.array([dolfin.Cell(mesh, c).volume() for c in range(mesh.num_cells())])
    return grad_K, vol_K


def nodal_gradients(grad_K, vol_K, cells, n_nodes):
    """g_n: the volume-weighted average of grad h_K over the tetrahedra containing each node."""
    num = np.zeros((n_nodes, grad_K.shape[1])); den = np.zeros(n_nodes)
    for a in range(cells.shape[1]):                                          # each corner of each tetrahedron
        np.add.at(num, cells[:, a], vol_K[:, None] * grad_K)
        np.add.at(den, cells[:, a], vol_K)
    return num / den[:, None]


def paper_gradients(V, cells, H):
    """grad h_K from the formula of 6.4.2 directly (independent of FEniCS): J_K, J_K^-T grad_xi phi_a, sum over a."""
    R = V[cells]                                                             # (n_K, 4, 3): the corners
    J = np.transpose(R[:, 1:] - R[:, :1], (0, 2, 1))                         # columns r_1 - r_0, r_2 - r_0, r_3 - r_0
    grad_xi = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    grad_phi = np.einsum("kij,aj->kai", np.linalg.inv(np.transpose(J, (0, 2, 1))), grad_xi)   # J_K^-T grad_xi phi_a
    grad_K = np.einsum("ka,kai->ki", H[cells], grad_phi)
    vol_K = np.abs(np.linalg.det(J)) / 6
    return grad_K, vol_K


if __name__ == "__main__":
    node = tuple(int(v) for v in sys.argv[1:4]) if len(sys.argv) >= 4 else (7, 7, 7)
    value = float(sys.argv[4]) if len(sys.argv) >= 5 else 1.0

    h, mesh, V, S, n0 = make_field(node, value)
    cells = mesh.cells().astype(np.int64)
    H = np.zeros(len(V)); H[n0] = value
    grad_K, vol_K = element_gradients(h, mesh)
    g = nodal_gradients(grad_K, vol_K, cells, len(V))
    print(f"mesh {' x '.join(map(str, SHAPE))}: {len(V)} nodes, {len(cells)} tetrahedra;  node {node}: H = {value:g}, 0 elsewhere")
    ok = True

    # 1. FEniCS grad h_K = the formula of 6.4.2
    p_grad, p_vol = paper_gradients(V, cells, H)
    err = np.abs(grad_K - p_grad).max()
    print(f"1. grad h_K (FEniCS) = sum_a H_I[a] J_K^-T grad_xi phi_a: max difference {err:.1e}"); ok &= err < 1e-10

    # 2. |K| = 1/6 on the regular mesh, FEniCS and |det J_K| / 6
    v_ok = np.allclose(vol_K, 1 / 6) and np.allclose(p_vol, 1 / 6)
    print(f"2. |K| = 1/6 for every tetrahedron (FEniCS and |det J_K|/6): {'ok' if v_ok else 'FAILED'}"); ok &= v_ok

    # 3. initialization (6.4.4): grad h_K != 0 only on the tetrahedra containing n0; g_n != 0 exactly at its neighbours
    star = np.any(cells == n0, axis=1)
    nzK = np.linalg.norm(grad_K, axis=1) > TOL
    k_ok = np.array_equal(nzK, star)
    print(f"3a. grad h_K != 0 on {nzK.sum()} tetrahedra, exactly those containing the node ({star.sum()}): {'ok' if k_ok else 'FAILED'}")
    neigh = set(cells[star].ravel()) - {n0}
    nzn = set(np.where(np.linalg.norm(g, axis=1) > TOL)[0])
    n_ok = nzn - {n0} == neigh
    print(f"3b. g_n != 0 at {len(nzn - {n0})} nodes other than the node, exactly its immediate neighbours ({len(neigh)}): {'ok' if n_ok else 'FAILED'}")
    print(f"3c. g at the activated node itself: {np.round(g[n0], 12) + 0}  (|g| = {np.linalg.norm(g[n0]):.1e})")
    ok &= k_ok and n_ok

    # 4. exactness: a linear field H_n = a . r_n + b gives grad h_K = a and g_n = a everywhere
    a, b = np.array([0.3, -0.2, 0.5]), 1.0
    hl = field_from_values(mesh, V @ a + b)
    gl_K, vl_K = element_gradients(hl, mesh)
    gl = nodal_gradients(gl_K, vl_K, cells, len(V))
    e_K, e_n = np.abs(gl_K - a).max(), np.abs(gl - a).max()
    print(f"4. linear field, a = {tuple(a.tolist())}: max |grad h_K - a| = {e_K:.1e}, max |g_n - a| = {e_n:.1e}"); ok &= e_K < 1e-10 and e_n < 1e-10

    # the gradient at the neighbours
    print("g_n at the neighbours of the node (offset from the node: g_n):")
    for n in sorted(neigh, key=lambda n: tuple(V[n] - V[n0])):
        print(f"   {tuple(int(x) for x in V[n] - V[n0])!s:14s} {np.round(g[n], 4) + 0}")
    print("all checks passed" if ok else "some checks FAILED")
