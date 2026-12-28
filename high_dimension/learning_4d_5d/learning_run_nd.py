"""
The learning run on the Riemannian Neural Field in 4D or 5D (3D: the check): 15 nodes per axis, digit 0.

The algorithm and the settings are those of ../../scripts/learning/learning_run.py: seed 42, dt = 0.005, 400 passes, the start at the density
maximum, the end at the nearest node with at most 60 neurons, fixed at the first pass. The entropy part of an edge is
H_j - H_i, equal to grad h_K . dx for linear elements (../mesh/entropy_gradient_nd.py): in 5D the 64,538,880 simplices are
not stored, only the 19,751,774 edges.

The edges: from each node, one per nonzero vector of {0, 1}^D (the edges of the Kuhn split).

The geodesic, exact, on the part of the field it needs: the entropy only lengthens edges, so the distance to the end with
no entropy, c(r), is a lower bound at every pass. Dijkstra runs on the lengths ds_ij - c(i) + c(j) >= 0, up to the length
of the previous geodesic.

    /opt/venv/bin/python learning_run_nd.py D      ->  learning_{D}d_digit0.npz (paths, lengths, the parts of the metric)
"""
import os
import sys
import time
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "learning"))
import learning_run as L  # noqa: E402

sys.path.insert(0, os.path.join(L.SCRIPTS, "simplex_noise"))
from density_gradient import CONTINUOUS, DX, N  # noqa: E402

D = int(sys.argv[1])
HALF = np.arange(-1, N + 0.25, 0.5)                              # the half-integer positions, one cell beyond the border
M = len(HALF)


def density_block(first):
    return np.array([CONTINUOUS[D](HALF[first] * DX, *p) for p in product((HALF * DX).tolist(), repeat=D - 1)])


def edges(rho):
    """i, j, the density part (centred difference at the midpoint, 1 cell) and |dx|^2 of every edge."""
    stride, h = np.array([N ** a for a in range(D)]), np.array([M ** a for a in range(D - 1, -1, -1)])
    V = np.stack(np.unravel_index(np.arange(N ** D), (N,) * D, order="F"), axis=1).astype(np.int16)   # as pydec
    out = []
    for v in product((0, 1), repeat=D):
        v = np.array(v)
        if v.any():
            i = np.flatnonzero((V + v < N).all(axis=1))
            mid = (2 * (V[i].astype(np.int64) + 1) + v) @ h      # the midpoint, on the half-integer grid
            drho = sum((rho[mid + 2 * h[a]] - rho[mid - 2 * h[a]]) / 2 for a in np.flatnonzero(v))
            out.append((i, i + v @ stride, drho, np.full(len(i), float(v.sum()))))
    return V, *(np.concatenate(c) for c in zip(*out))


class Field(L.Field):
    """The seed of an edge uses the number of nodes of the field, so that every edge has its own."""

    def w_edge(self, sender, receiver):
        key = (sender, receiver)
        if key not in self.W:
            n_send = L.IMAGE_DIM if sender < 0 else self.n[sender]
            self.W[key] = L.randn((self.n[receiver], n_send), L.SEED * 10 ** (7 if D == 3 else 11) + (sender + 1) * len(self.n) + receiver)
        return self.W[key]


if __name__ == "__main__":
    t0 = time.time()
    with Pool(16) as pool:
        rho = np.concatenate(pool.map(density_block, range(M), chunksize=1))
    V, i, j, drho, dx2 = edges(rho)
    n = rho.reshape((M,) * D)[tuple(2 * (V.T + 1))]                     # the density at the nodes
    n_node = np.rint(n).astype(int)
    n_edges = len(i)
    order = csr_matrix((np.arange(2 * n_edges), (np.r_[i, j], np.r_[j, i])), shape=(len(V),) * 2)
    order.sort_indices()
    ptr, col, e = order.indptr, order.indices, order.data.astype(np.int64) % n_edges
    DEN, SP = drho[e] ** 2, dx2[e]                               # the two fixed parts, on the directed edges
    del order, e, i, j, drho, dx2, rho
    row = np.repeat(np.arange(len(V)), np.diff(ptr))
    G = csr_matrix((np.sqrt(DEN + SP), col, ptr), shape=(len(V),) * 2)
    start = int(np.argmax(n))
    ends = np.flatnonzero(n_node <= L.THRESHOLD)
    d0 = dijkstra(G, indices=start)
    end = int(ends[int(np.argmin(d0[ends]))])
    c = dijkstra(G, indices=end)
    G.data = np.maximum(G.data - c[row] + c[col], 1e-13)
    del row
    xyz = lambda p: tuple(int(x) for x in V[p])                  # noqa: E731
    print(f"{D}D: {len(V)} nodes, {n_edges} edges, {n_node.min()} to {n_node.max()} neurons; start {xyz(start)}, "
          f"{n_node[start]} neurons; {len(ends)} nodes with at most {L.THRESHOLD}; end {xyz(end)}; {time.time() - t0:.0f} s", flush=True)

    def at(a, b):
        return ptr[a] + int(np.searchsorted(col[ptr[a]:ptr[a + 1]], b))

    def parts(path):
        """ds, the density part and the entropy part of g(e, e) on each edge of the geodesic."""
        k = np.array([at(a, b) for a, b in zip(path, path[1:])])
        dh2 = np.diff(H[path]) ** 2
        return np.sqrt(dh2 + DEN[k] + SP[k]), DEN[k] / SP[k], dh2 / SP[k]

    image, field, H = L.load_image(0), Field(n_node, start), np.zeros(len(V))
    field.D_prev[start] = torch.sigmoid(field.w_edge(-1, start) @ image + field.bias(start)).detach().clone()
    paths, lengths, gaps, metric, prev = [], [], [], [], None
    for K in range(L.K_PASSES):
        for a in np.flatnonzero(H):                              # the edges of the nodes that hold entropy
            r = slice(ptr[a], ptr[a + 1])
            w = np.sqrt((H[col[r]] - H[a]) ** 2 + DEN[r] + SP[r])
            G.data[r] = np.maximum(w - c[a] + c[col[r]], 1e-13)
            for b, wb in zip(col[r], w):
                G.data[at(b, a)] = max(wb - c[b] + c[a], 1e-13)
        bound = d0[end] if prev is None else parts(prev)[0].sum()
        _, pred = dijkstra(G, indices=start, return_predecessors=True, limit=bound - c[start] + 1e-6)
        path = [end]
        while path[-1] != start:
            path.append(int(pred[path[-1]]))
        path = path[::-1]
        p = parts(path)
        if path != prev:
            gaps.append(bound - p[0].sum())
            print(f"K={K:3d}  {len(path):2d} nodes  {p[0].sum():7.2f} bits  gap {gaps[-1]:.2f}  {time.time() - t0:4.0f} s  "
                  f"{' '.join(str(xyz(q)).replace(' ', '') for q in path)}", flush=True)
        paths.append(path); lengths.append(p[0].sum()); metric.append(p); prev = path
        H = L.forward_and_learn(field, path, image, H, learn=True)
    print(f"digit 0: {len(paths[0])}..{len(path)} nodes, {len(gaps) - 1} re-routes, {lengths[0]:.1f} -> {lengths[-1]:.1f} bits, "
          f"maximum {max(lengths):.1f} at K = {int(np.argmax(lengths))}; {time.time() - t0:.0f} s")
    m = max(map(len, paths))
    pad = lambda x, v: np.array([list(q) + [v] * (m - len(q)) for q in x])   # noqa: E731
    np.savez(os.path.join(HERE, f"learning_{D}d_digit0.npz"),
             coords=V[pad(paths, 0)], nodes=[len(q) for q in paths], paths=pad(paths, -1), lengths=lengths,
             ds=pad([q[0] for q in metric], np.nan), density=pad([q[1] for q in metric], np.nan), entropy=pad([q[2] for q in metric], np.nan))
