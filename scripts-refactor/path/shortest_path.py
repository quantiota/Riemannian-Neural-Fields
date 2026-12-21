"""
The shortest path on the weighted 3D mesh (Paper III, 7.7; Finding the Shortest Path, video 20): Dijkstra's algorithm on
the edge weights of ../metric/edge_weights.py, from the seed to a chosen node.

    the weighted mesh   ../metric/edge_weights_3d.npz: 3,375 nodes, 21,014 edges, each with its length on the
                        manifold, Delta s_ij in bits; the same weight in both directions, i -> j and j -> i
    the end node        the density maximum: the node where the continuous density rho is largest
                        (../simplex_noise/density_gradient.py, n_at)
    Dijkstra            d(seed) = 0; settle the nearest node i not yet settled (its distance is now final);
                        for each neighbour j: if d(i) + Delta s_ij < d(j), then d(j) <- d(i) + Delta s_ij and
                        pred(j) <- i  (scipy.sparse.csgraph.dijkstra)
    the path            read back through pred, from the end node to the seed

Checks: 1. d(seed) = 0 and every node reached; 2. no edge can shorten any distance: d(j) <= d(i) + Delta s_ij on
every edge; 3. the small cube at the seed (video 20): settled 1.83, 2.36, 2.54, 4.53, and (7, 7, 8) at 7.67 through
(8, 8, 8), not 7.72 by the direct edge; 4. the path: 14 nodes, the sum of its edge weights = d(end) = 87.2 bits.

    python shortest_path.py        ->  shortest_path_3d.npz (dist, pred, path)

Runs with /opt/venv (scipy; noise, for the density).
"""
import os, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "simplex_noise"))               # the density is imported in __main__ only

SEED = (7, 7, 7)


def build_graph(E, w, n_nodes):
    """The weighted graph: each edge in both directions, i -> j and j -> i, with the same weight.
    One definition, shared by the static shortest path and the learning run."""
    i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]
    return coo_matrix((np.r_[w, w], (i, j)), shape=(n_nodes, n_nodes)).tocsr()


def weighted_mesh():
    """The nodes, the edges, their weights and the graph."""
    d = np.load(os.path.join(HERE, "..", "metric", "edge_weights_3d.npz"))
    V, E, w = d["nodes"].astype(int), d["edges"], d["w"]
    G = build_graph(E, w, len(V))
    return V, E, w, G


def coords(V, k):
    """The coordinates of node k."""
    return tuple(int(c) for c in V[k])


def node(V, p):
    """The index of the node at coordinates p."""
    return int(np.flatnonzero((V == p).all(axis=1))[0])


def shortest_path(G, seed, end):
    """Dijkstra from the seed; the path read back from the end node."""
    dist, pred = dijkstra(G, indices=seed, return_predecessors=True)
    path = [end]
    while path[-1] != seed:
        path.append(pred[path[-1]])
    return dist, pred, path[::-1]


if __name__ == "__main__":
    from density_gradient import n_at                                     # the continuous density: to pick the end node
    V, E, w, G = weighted_mesh()
    seed = node(V, SEED)
    # the end node: the density maximum
    rho = np.array([n_at(3, p) for p in V])
    end = int(rho.argmax())
    dist, pred, path = shortest_path(G, seed, end)
    np.savez(os.path.join(HERE, "shortest_path_3d.npz"), nodes=V, dist=dist, pred=pred, path=np.array(path))

    print(f"1. d(seed) = {dist[seed]:.2f}; nodes reached: {int(np.isfinite(dist).sum())} of {len(V)}  "
          f"(expected 0.00; 3375)")
    i, j = E[:, 0], E[:, 1]
    ok = np.all(dist[j] <= dist[i] + w + 1e-9) and np.all(dist[i] <= dist[j] + w + 1e-9)
    print(f"2. no edge shortens any distance: {bool(ok)}  (expected True)")
    cube = sorted(dist[node(V, p)] for p in [(8, 8, 7), (7, 8, 8), (7, 8, 7), (8, 8, 8)])
    up = node(V, (7, 7, 8))
    direct = G[seed, up]
    print(f"3. small cube at the seed: {', '.join(f'{x:.2f}' for x in cube)}  (expected 1.83, 2.36, 2.54, 4.53)")
    print(f"   (7, 7, 8): {dist[up]:.2f} through {coords(V, pred[up])}, direct edge {direct:.2f}  "
          f"(expected 7.67 through (8, 8, 8), 7.72)")
    length = sum(G[a, b] for a, b in zip(path, path[1:]))
    print(f"4. path {SEED} -> {coords(V, end)}: {len(path)} nodes, sum of its edge weights {length:.1f} bits, "
          f"d(end) {dist[end]:.1f} bits  (expected 14; 87.2 = 87.2)")
