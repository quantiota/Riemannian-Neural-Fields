"""
The edge weights of the 3D mesh (Paper III, 7.7): the weight of an edge is its length on the manifold, the line element
on the edge, in bits (The Edge Weights, video 18):

    ds_ij^2 = (grad h . dx)^2 + (grad rho_mid . dx)^2 + |dx|^2        alpha = beta = gamma = 1

    the edges      the edges of the simplicial mesh of ../mesh/build_mesh.py (pydec; the Kuhn split of each cube into
                   6 tetrahedra): 21,014 edges for 15 x 15 x 15 nodes
    entropy part   grad h . dx = H_j - H_i: on an edge, only the shape functions of its two end nodes remain, so the
                   component of the element gradient along the edge is the difference of the entropies (video 18).
                   It is d0 H, the exterior derivative of pydec applied to the node values. The field: H = 1 at the
                   node (7, 7, 7), 0 elsewhere (../mesh/scalar_field.py)
    density part   grad rho . dx at the edge midpoint: the centred difference of the continuous density
                   (../simplex_noise/density_gradient.py, n_at), delta = 1 cell, along each axis
    space part     |dx|^2 = 1, 2 or 3 cells^2 (an edge along an axis, a face diagonal, the main diagonal)

Checks: 1. 21,014 edges; 2. the edge of video 18, from (3, 5, 5) to (4, 5, 5): density part -15.2, weight 15.2 bits;
3. every weight >= |dx|.

    python edge_weights.py        ->  edge_weights_3d.npz (edges, dx, dh, drho, w)

Runs with /opt/venv (noise, for the density); calls /usr/bin/python3 for pydec (the mesh edges and d0).
"""
import os, sys, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.join(HERE, "..", "mesh")
sys.path.insert(0, os.path.join(HERE, "..", "simplex_noise"))               # the density is imported in density_part only

SHAPE = (15, 15, 15)
NODE, VALUE = (7, 7, 7), 1.0                                              # the entropy field of scalar_field.py
DELTA = 1                                                                 # the centred-difference step, in cells


def mesh_edges(shape=SHAPE):
    """The nodes, the edges (as pairs of node indices) and d0 H of the pydec mesh, run with the system Python."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "edges.npz")
        code = f"""
import sys, numpy as np
sys.path.insert(0, {MESH!r})
from build_mesh import build_mesh
sc, V, S = build_mesh({shape!r})
# the edges: pairs of node indices
E = np.asarray(sc[1].simplices)
# the entropy at the nodes: H = 1 at the seed, 0 elsewhere
H = np.zeros(len(V))
H[np.flatnonzero((V == {NODE!r}).all(axis=1))] = {VALUE!r}
# the exterior derivative d0 (edges x nodes): H_j - H_i on every edge
d0 = sc[0].d
dh, dx = d0 @ H, d0 @ V.astype(float)
np.savez({out!r}, V=V, E=E, dh=dh, dE=dx)
"""
        subprocess.run(["/usr/bin/python3", "-c", code], check=True)
        d = np.load(out)
        return d["V"].astype(float), d["E"], d["dh"], d["dE"]


def density_part(xi, dx, delta=DELTA):
    """grad rho at the edge midpoint (centred differences), dotted with dx."""
    from density_gradient import n_at                                     # the continuous density, neurons per cell
    mid = xi + dx / 2
    grad = np.array([(n_at(3, mid + delta * e) - n_at(3, mid - delta * e)) / (2 * delta)
                     for e in np.eye(3)])
    return grad @ dx


def line_element(dh, drho, space):
    """The length of an edge on the manifold, Delta s in bits (Paper III, 7.7; video 18):
    sqrt((grad h . dx)^2 + (grad rho . dx)^2 + |dx|^2), with alpha = beta = gamma = 1.
    The three parts are the entropy (dh = H_j - H_i), the density (drho) and the space (|dx|^2).
    One definition, shared by the static edge weights and the learning run."""
    return np.sqrt(dh ** 2 + drho ** 2 + space)


def edge_weights():
    V, E, dh, dx = mesh_edges()
    drho = np.array([density_part(V[i], d) for (i, _), d in zip(E, dx)])
    space = (dx ** 2).sum(axis=1)
    w = line_element(dh, drho, space)
    return V, E, dx, dh, drho, w


def load_edge_weights(D=3):
    """The field geometry from edge_weights_{D}d.npz (the mesh built upstream by ../mesh/build_mesh.py):
    nodes V, edges E, edge vectors dx, the density part drho and the edge weights w. Numpy only, no noise."""
    d = np.load(os.path.join(HERE, f"edge_weights_{D}d.npz"))
    return d["nodes"], d["edges"], d["dx"], d["drho"], d["w"]


if __name__ == "__main__":
    V, E, dx, dh, drho, w = edge_weights()
    np.savez(os.path.join(HERE, "edge_weights_3d.npz"), nodes=V, edges=E, dx=dx, dh=dh, drho=drho, w=w)

    print(f"1. edges: {len(E)}  (expected 21,014)")
    i = np.flatnonzero((V == [3, 5, 5]).all(axis=1))[0]; j = np.flatnonzero((V == [4, 5, 5]).all(axis=1))[0]
    k = np.flatnonzero(((E[:, 0] == i) & (E[:, 1] == j)) | ((E[:, 0] == j) & (E[:, 1] == i)))[0]
    s = np.sign(dx[k, 0])                                                 # orient the edge from i to j (+X)
    print(f"2. edge (3, 5, 5) -> (4, 5, 5): entropy part {s * dh[k]:.3f}, density part {s * drho[k]:.1f} "
          f"(expected -15.2), weight {w[k]:.1f} bits (expected 15.2)")
    print(f"3. every weight >= |dx|: {bool(np.all(w >= np.sqrt((dx ** 2).sum(axis=1)) - 1e-12))}")
    print(f"   weights: min {w.min():.2f}, max {w.max():.2f}, mean {w.mean():.2f} bits; "
          f"edges with an entropy part: {int(np.count_nonzero(dh))}")
