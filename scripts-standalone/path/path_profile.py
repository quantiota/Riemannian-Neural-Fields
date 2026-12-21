"""
The geodesic at k = 1 and its two profiles: the entropy h and the density rho at each node along the path.

The field at k = 1 (Paper III, Initialization of Entropy Gradients): H = 1 at the seed node (7, 7, 7), H = 0 at every
other node. The density: the continuous simplex-noise density (../simplex_noise, neurons per cell).

The mesh edges: the Kuhn split of each cube along its main diagonal (../mesh/build_mesh.py), so the edges of a node are
its 7 offsets with coordinates in {0, 1} (and their opposites): 14 edges per interior node. The weight of an edge i -> j
(Paper III, 7.7; video 18):
    ds^2 = (H_j - H_i)^2 + (grad rho_mid . dx)^2 + |dx|^2
the entropy part exact on the edge (the P1 shape functions), the density part at the edge midpoint (centred difference,
delta = 1 cell). The geodesic: Dijkstra (scipy) from the seed (7, 7, 7) to the density maximum (13, 12, 12).

    /opt/venv/bin/python path_profile.py      ->  path_profile.png
"""
import os, sys, itertools
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "simplex_noise"))
from density_gradient import n_at                                         # the continuous density, neurons per cell

N, SEED = 15, (7, 7, 7)
idx = lambda p: (p[0] * N + p[1]) * N + p[2]
nodes = list(itertools.product(range(N), repeat=3))
H = np.zeros(N ** 3); H[idx(SEED)] = 1.0                                   # the entropy at k = 1
RHO = np.array([n_at(3, p) for p in nodes])                                # the density at the nodes
END = nodes[int(RHO.argmax())]                                             # the density maximum

OFFSETS = [o for o in itertools.product((0, 1), repeat=3) if any(o)]        # the Kuhn edges: 7 per node
E, W = [], []
for p in nodes:
    for o in OFFSETS:
        q = tuple(a + b for a, b in zip(p, o))
        if max(q) >= N: continue
        mid = (np.array(p) + np.array(q)) / 2; dx = np.array(o, float)
        g = np.array([(n_at(3, mid + e) - n_at(3, mid - e)) / 2 for e in np.eye(3)])   # grad rho at the midpoint
        i, j = idx(p), idx(q)
        W.append(np.sqrt((H[j] - H[i]) ** 2 + (g @ dx) ** 2 + dx @ dx)); E.append((i, j))
E = np.array(E); W = np.array(W)
G = coo_matrix((np.r_[W, W], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(N ** 3,) * 2).tocsr()
dist, pred = dijkstra(G, indices=idx(SEED), return_predecessors=True)
path = [idx(END)]
while path[-1] != idx(SEED): path.append(pred[path[-1]])
path = path[::-1]
print(f"{len(E)} edges; path {SEED} -> {END}: {len(path)} nodes, length {dist[idx(END)]:.1f} bits")
print("nodes", [nodes[i] for i in path])

BG, INK, DIM, CYAN, PINK = "#0a1628", "#ffffff", "#9fb3c8", "#00d4ff", "#ff6b9d"
x = np.arange(1, len(path) + 1)
fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=200); fig.set_facecolor(BG); ax.set_facecolor(BG)
fig.subplots_adjust(left=0.09, right=0.88, top=0.80, bottom=0.17)
ax.plot(x, H[path], "-o", color=CYAN, lw=2.4, ms=6)
ax.set_ylabel("entropy  h  (bits)", color=CYAN, fontsize=11); ax.tick_params(axis="y", colors=CYAN)
ax.set_ylim(-0.05, 1.1)
ax2 = ax.twinx(); ax2.plot(x, RHO[path], "-o", color=PINK, lw=2.4, ms=6)
ax2.set_ylabel(r"density  $\rho$  (neurons per cell)", color=PINK, fontsize=11); ax2.tick_params(axis="y", colors=PINK)
for a in (ax, ax2):
    for s in a.spines.values(): s.set_color(DIM)
ax.tick_params(axis="x", colors=DIM); ax.set_xticks(x)
ax.set_xticklabels([f"{i}\n{nodes[p]}" for i, p in zip(x, path)], fontsize=6.5, color=DIM)
ax.set_xlabel("the nodes along the geodesic, from the seed to the density maximum", color=DIM, fontsize=11)
fig.text(0.09, 0.92, "The geodesic at k = 1: entropy and density along the path", color=INK, fontsize=14)
fig.text(0.09, 0.865, f"seed {SEED} (H = 1)  ->  density maximum {END}   ·   {len(path)} nodes   ·   "
         f"length {dist[idx(END)]:.1f} bits", color=DIM, fontsize=10)
fig.savefig(os.path.join(HERE, "path_profile.png"), facecolor=BG)
