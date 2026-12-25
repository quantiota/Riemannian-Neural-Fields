"""
The learning run on the Riemannian Neural Field.

The field is defined first: 3,375 nodes, each with its neurons from the density, the weights on the edges,
and h = 0 everywhere. Before the first pass, the image activates the first cell: it passes once through the start
node (the density maximum) and its decisions are kept; no entropy yet, so the first geodesic is density and space
only. Then the image travels along the geodesic; each pass the
nodes on the path compute z = W X + b and D = sigma(z), the entropy h = -(1/ln2) z . dD enters the metric,
the edge weights change, and the geodesic is recomputed. One image per learning; ten digits.

When the geodesic re-routes, nothing is reinitialized: every node keeps its neurons (its bias and its decisions),
a weight block is created the first time its edge is used and kept afterwards, and the field entropy accumulates
and persists. The field is built continually. The path settles (K*) once it stops changing. See README.md.

Geometry  : Riemannian-Neural-Fields/scripts (edges, density part drho, space part; entropy part = H_j - H_i).
Algorithm : quantiota/Arxiv (seed 42, W = 0.01 N(0,1), b = 0, update with the dD term);
            learning rate = time step dt = 0.005, 400 passes (the length of the geodesic converges).
Passing   : one W block per edge and direction, receiver x sender.

    /opt/venv/bin/python learning_run.py            # digit 0, pass by pass
    /opt/venv/bin/python learning_run.py --all      # the ten digits
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
LN2 = np.log(2.0)

SEED = 42
K_PASSES = 400                    # how many passes the learning runs: the length converges
LR = 0.005                        # the learning rate, the time step dt (tau = dt K)
START_XYZ = (13, 12, 12)          # the density maximum (Paper III, 8.6)
THRESHOLD = 60                    # the end: the nearest node with at most this many neurons
IMAGE_DIM = 784


# ── the field ────────────────────────────────────────────────────────
def load_field():
    d = np.load(os.path.join(SCRIPTS, "metric", "edge_weights_3d.npz"))
    V = d["nodes"].astype(int)                                   # (3375, 3) node coordinates
    E = d["edges"].astype(int)                                   # (21014, 2) node indices
    dx = d["dx"].astype(float)                                   # (21014, 3) edge vectors
    drho = d["drho"].astype(float)                               # the density part, grad(rho).dx at the midpoint
    space = (dx ** 2).sum(axis=1)                                # the space part, |dx|^2 (1, 2 or 3 cells^2)
    n_grid = np.load(os.path.join(SCRIPTS, "simplex_noise", "density_gradient_3d.npz"))["n"]
    n_node = np.rint(n_grid[tuple(V.T)]).astype(int)             # the neurons of each node, rounded
    return V, E, drho, space, n_node


def node_index(V, xyz):
    return int(np.flatnonzero((V == np.array(xyz)).all(axis=1))[0])


# ── the edge weights and the geodesic ────────────────────────────────
def edge_weight(H, E, drho, space):
    dh = H[E[:, 1]] - H[E[:, 0]]                                 # the entropy part = H_j - H_i (d0 H)
    return np.sqrt(dh ** 2 + drho ** 2 + space)                  # Delta s, in bits


def geodesic(H, E, drho, space, start, ends, n_nodes, end=None):
    w = edge_weight(H, E, drho, space)
    i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]      # both directions, same weight
    G = coo_matrix((np.r_[w, w], (i, j)), shape=(n_nodes, n_nodes)).tocsr()
    dist, pred = dijkstra(G, indices=start, return_predecessors=True)
    if end is None:                                             # the endpoint is set once, in the first instance
        end = int(ends[int(np.argmin(dist[ends]))])             # the nearest node under the threshold (Paper III, 8.6)
    path = [end]
    while path[-1] != start:
        path.append(int(pred[path[-1]]))
    path = path[::-1]
    cum = [float(dist[p]) for p in path]                        # the accumulated length to each node, in bits
    return path, float(dist[end]), end, cum


# ── the neurons on the path (PyTorch) ────────────────────────────────
def randn(shape, key):
    g = torch.Generator().manual_seed(int(key))
    return 0.01 * torch.randn(int(shape[0]), int(shape[1]), generator=g, dtype=torch.float64)


class Field:
    """The weights on the edges, the biases of the nodes, and the last decisions of each node."""

    def __init__(self, n_node, start):
        self.n = n_node
        self.start = start
        self.W = {}                                             # (sender, receiver) -> matrix n_recv x n_send
        self.b = {}                                             # node -> bias, n values
        self.D_prev = {}                                       # node -> the decisions at the last pass over it

    def w_edge(self, sender, receiver):
        key = (sender, receiver)
        if key not in self.W:
            n_send = IMAGE_DIM if sender < 0 else self.n[sender]
            # a distinct, reproducible seed per edge: 3375 = node count, sender+1 maps the image input (-1) to 0
            self.W[key] = randn((self.n[receiver], n_send), SEED * 10_000_000 + (sender + 1) * 3375 + receiver)
        return self.W[key]

    def bias(self, node):
        if node not in self.b:
            self.b[node] = torch.zeros(self.n[node], dtype=torch.float64)
        return self.b[node]


def forward_and_learn(field, path, image, H, learn):
    """One forward pass along the path: z, D node by node; D passes on; entropy and update where there is a dD."""
    prev_pass = dict(field.D_prev)                             # the decisions from the previous pass (Arxiv: D_prev)
    X = image                                                  # what enters the start node
    sender = -1                                                # -1 marks the image input at the start node
    for node in path:
        W, b = field.w_edge(sender, node), field.bias(node)
        z = W @ X + b
        D = torch.sigmoid(z)
        if learn and node in field.D_prev:                     # the entropy needs the node's previous decisions
            dD = D - field.D_prev[node]                        # the change over that node (any edge)
            H[node] += float(-(1.0 / LN2) * torch.dot(z, dD))  # accumulate the per-step entropy into the field (it persists)
            grad = -(1.0 / LN2) * (z * D * (1 - D) + dD)       # the entropy gradient (Arxiv, with the dD term)
            Xu = image if sender < 0 else prev_pass.get(sender, X)  # Arxiv: the update input is D_prev of the sender
            field.W[(sender, node)] = W - LR * torch.outer(grad, Xu)
            field.b[node] = b - LR * grad
        field.D_prev[node] = D.detach().clone()                # the node's decisions, for the next pass over it
        X = D                                                  # the decisions enter the next node
        sender = node
    return H


# ── the run ──────────────────────────────────────────────────────────
def load_image(digit):
    data = torch.load(os.path.join(SCRIPTS, "..", "..", "Arxiv", "data", "mnist_subset_100_per_class.pt"))
    for img, label in data:                                    # the first image of the digit
        if int(label) == digit:
            return torch.as_tensor(np.asarray(img), dtype=torch.float64).reshape(-1)
    raise ValueError(f"digit {digit} not found")


def run(digit, verbose=True):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    V, E, drho, space, n_node = load_field()
    start = node_index(V, START_XYZ)
    ends = np.flatnonzero(n_node <= THRESHOLD)
    image = load_image(digit)
    field = Field(n_node, start)
    H = np.zeros(len(V))

    # The activation of the first cell: the image passes once through the start node; its decisions are kept as
    # the first D of that cell. No entropy yet (no previous D), so the first geodesic is density and space only.
    W0, b0 = field.w_edge(-1, start), field.bias(start)
    field.D_prev[start] = torch.sigmoid(W0 @ image + b0).detach().clone()

    # The RNF: at every pass the entropy field builds the metric, the metric gives the geodesic, the learning
    # runs along it, and the new entropy reshapes the field (Paper III 8.6). The architecture is the path. When
    # the path changes, nothing is reinitialized: a node keeps its bias and its decisions, an edge keeps its
    # weights, and a new edge or a new node is created the first time the path uses it (Field.w_edge, Field.bias).
    # The field H accumulates and persists; the geodesic settles at K* once the path stops changing and the
    # entropy along it has reached stasis.
    end, prev_path, k_star, n_reroute = None, None, None, 0
    history, sizes, per_pass, paths_idx, H_hist = [], [], [], [], []
    for K in range(K_PASSES):
        path, bits, end, cum = geodesic(H, E, drho, space, start, ends, len(V), end)
        same = path == prev_path
        if not same and K > 0:                                  # the architecture changed: the field is kept
            n_reroute += 1
        H = forward_and_learn(field, path, image, H, learn=True)  # a node new to the path only records D
        h_path = float(sum(H[p] for p in path))
        if same and k_star is None:
            k_star = K
        elif not same:
            k_star = None
        history.append((K, h_path)); sizes.append(len(path)); paths_idx.append(list(path))
        per_pass.append((np.array([V[p] for p in path]), bits, same, cum)); H_hist.append(H.copy())
        if verbose:
            tag = "  (unchanged)" if same else "  (re-routed)"
            print(f"K={K:2d}  {len(path):2d} nodes  {bits:7.2f} bits  H_path {h_path:10.2f}{tag}")
        prev_path = path
    end_xyz = tuple(int(c) for c in V[path[-1]])
    msg = f"geodesic settled from K={k_star}" if k_star is not None else "geodesic still moving at the last pass"
    print(f"digit {digit}: {START_XYZ} -> {end_xyz}, {len(path)} nodes, {bits:.1f} bits; "
          f"node counts {sizes[0]}..{sizes[-1]}; {n_reroute} re-routes; {msg}")
    xyz = np.array([V[p] for p in path])
    run.per_pass = per_pass                                     # the geodesic at each pass, for the evolution figure
    run.final_H, run.paths_idx, run.H_hist = H, paths_idx, H_hist                  # the final field and the node-index paths, for minimality
    run.E, run.drho, run.space, run.V = E, drho, space, V
    return history, xyz, n_node[path], float(bits)


def passes_figure(digit):
    """The 100 geodesics, one per pass: the path wandering and settling (K* ringed)."""
    run(digit, verbose=False)
    per = run.per_pass
    rows, cols = 10, 10
    fig = plt.figure(figsize=(26, 26))
    for K, (xyz, bits, same, cum) in enumerate(per):
        ax = fig.add_subplot(rows, cols, K + 1, projection="3d")
        col = "#7f8ca0" if same else "#ff6b9d"                 # grey once unchanged, pink while still re-routing
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=col, lw=1.0)
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=6, c="#00d4ff")
        ax.set_title(f"K={K}  {len(xyz)}n", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_xlim(7, 14); ax.set_ylim(6, 13); ax.set_zlim(5, 13)
    fig.suptitle(f"digit {digit}: the geodesic at each of the {len(per)} passes "
                 f"(pink = still re-routing, grey = unchanged)", fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = os.path.join(HERE, f"learning_passes_digit{digit}.png")
    fig.savefig(out, dpi=70); plt.close(fig)
    print("wrote", out)


def plot_entropy_vs_pass(digit, k0=105, k1=199):
    """Each node's entropy H over the passes k0..k1 on the stable geodesic (one curve per node)."""
    run(digit, verbose=False)
    H_hist, V = run.H_hist, run.V
    path = run.paths_idx[-1]
    Ks = list(range(k0, min(k1 + 1, len(H_hist))))
    cmap = plt.get_cmap("turbo")
    fig, ax = plt.subplots(figsize=(12, 7))
    for i, p in enumerate(path):
        hvals = [float(H_hist[k][p]) for p_, k in [(p, k) for k in Ks]]
        ax.plot(Ks, hvals, lw=1.8, color=cmap(i / (len(path) - 1)),
                label=str(tuple(int(c) for c in V[p])))
    ax.set_xlabel("pass K"); ax.set_ylabel("entropy  H  at the node (bits)")
    ax.set_title(f"digit {digit}: each node's entropy over the stable path, passes {k0}-{k1}")
    ax.grid(alpha=0.3); ax.legend(title="node", fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(HERE, f"learning_entropy_vs_pass_digit{digit}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)


def plot_entropy_per_node(digit, k0=105, k1=199):
    """The entropy value H at each node of the stable geodesic, at several passes in [k0, k1]."""
    run(digit, verbose=False)
    H_hist, V = run.H_hist, run.V
    path = run.paths_idx[-1]
    labels = [str(tuple(int(c) for c in V[p])) for p in path]
    x = range(1, len(path) + 1)
    sample = sorted(set([k0, (k0 + k1) // 2, k1] + list(range(k0, k1 + 1, (k1 - k0) // 4 or 1))))
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(12, 7))
    for i, k in enumerate(sample):
        hvals = [float(H_hist[k][p]) for p in path]
        ax.plot(x, hvals, "o-", color=cmap(i / max(len(sample) - 1, 1)), lw=1.8, label=f"K={k}")
    ax.set_xlabel("node along the path"); ax.set_ylabel("entropy  H  at the node (bits)")
    ax.set_title(f"digit {digit}: the entropy at each node of the stable geodesic, passes {k0}-{k1}")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.grid(alpha=0.3); ax.legend(title="pass", fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, f"learning_entropy_per_node_digit{digit}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)


def animate_paths(digit, max_frames=60):
    """One animation per distinct geodesic: on its own fixed nodes, the entropy evolving per node over the
    passes that path is active. The path is fixed within each animation, so the x-axis is well defined."""
    import matplotlib.animation as animation
    run(digit, verbose=False)
    H_hist, V, paths = run.H_hist, run.V, run.paths_idx
    # the distinct geodesics with their pass range
    rows = []
    for k in range(len(paths)):
        key = tuple(paths[k])
        if rows and rows[-1][0] == key:
            rows[-1][2] = k
        else:
            rows.append([key, k, k])
    # one frame size and one entropy scale for all the geodesics, so the animations compare
    nmax = max(len(key) for key, _, _ in rows)
    ymin = min(float(H_hist[k][p]) for key, k0, k1 in rows for k in range(k0, k1 + 1) for p in key)
    ymin = ymin * 1.05 if ymin < 0 else -1.0
    for i, (key, k0, k1) in enumerate(rows):
        path = list(key)
        labels = [str(tuple(int(c) for c in V[p])) for p in path]
        x = list(range(1, len(path) + 1))
        allk = list(range(k0, k1 + 1))
        frames = allk if len(allk) <= max_frames else allk[:: max(1, len(allk) // max_frames)]
        fig, ax = plt.subplots(figsize=(max(7, 0.7 * nmax), 6))
        bars = ax.bar(x, [0.0] * len(path), color="#ff6b9d", width=0.7)
        ax.set_xlim(0.5, nmax + 0.5); ax.set_ylim(ymin, 0)                 # the entropy is never positive
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_ylabel("accumulated entropy  H  at the node (bits)"); ax.set_xlabel("node of this architecture")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.grid(alpha=0.3, axis="y")
        title = ax.set_title(f"digit {digit}: architecture {i+1} ({len(path)} nodes, passes {k0}-{k1})  —  K={k1}")

        def update(k, path=path, bars=bars, i=i, k0=k0, k1=k1):
            for b, p in zip(bars, path):
                b.set_height(float(H_hist[k][p]))
            title.set_text(f"digit {digit}: architecture {i+1} ({len(path)} nodes, passes {k0}-{k1})  —  K={k}")
            return list(bars) + [title]

        anim = animation.FuncAnimation(fig, update, frames=frames, interval=350, blit=False)
        fig.tight_layout()
        out = os.path.join(HERE, f"learning_anim_architecture{i+1}_K{k0}-{k1}_digit{digit}.gif")
        anim.save(out, writer=animation.PillowWriter(fps=3)); plt.close(fig)
        print(f"wrote {out}  (architecture {i+1}: {len(path)} nodes, passes {k0}-{k1})")


def animate_entropy(digit, k0=0, k1=199, step=2):
    """Animate the entropy at each node of the geodesic OF THAT PASS (the RNF: path and entropy evolve together)."""
    import matplotlib.animation as animation
    run(digit, verbose=False)
    H_hist, V, paths = run.H_hist, run.V, run.paths_idx
    frames = list(range(k0, min(k1 + 1, len(H_hist)), step))
    nmax = max(len(paths[k]) for k in frames)
    ymin = min(min(float(H_hist[k][p]) for p in paths[k]) for k in frames) * 1.05
    fig, ax = plt.subplots(figsize=(12, 7))
    line, = ax.plot([], [], "o-", color="#ff6b9d", lw=2, ms=6)
    ax.set_xlim(0.5, nmax + 0.5); ax.set_ylim(ymin, 5)
    ax.set_ylabel("entropy  H  at the node (bits)"); ax.set_xlabel("node along the geodesic")
    ax.grid(alpha=0.3)
    title = ax.set_title("")

    def update(k):
        path = paths[k]
        x = list(range(1, len(path) + 1))
        line.set_data(x, [float(H_hist[k][p]) for p in path])
        start = tuple(int(c) for c in V[path[0]]); endn = tuple(int(c) for c in V[path[-1]])
        title.set_text(f"digit {digit}: entropy along the geodesic  —  K={k}   ({len(path)} nodes, {start}->{endn})")
        return line, title

    anim = animation.FuncAnimation(fig, update, frames=frames, interval=100, blit=False)
    out = os.path.join(HERE, f"learning_anim_entropy_digit{digit}.gif")
    anim.save(out, writer=animation.PillowWriter(fps=10)); plt.close(fig)
    print("wrote", out)


def animate(digit, k0=105, k1=199):
    """Animate the balance plot (entropy and density gradients per edge) over passes k0..k1 on the fixed geodesic."""
    import matplotlib.animation as animation
    run(digit, verbose=False)
    H_hist, E, drho, V = run.H_hist, run.E, run.drho, run.V
    path = run.paths_idx[-1]
    idx = {}
    for k, (a, b) in enumerate(E):
        idx[(int(a), int(b))] = idx[(int(b), int(a))] = k
    edges = list(zip(path[:-1], path[1:]))
    den = [abs(float(drho[idx[(a, b)]])) for a, b in edges]           # the density gradient is fixed
    labels = [f"{tuple(int(c) for c in V[a])}\n{tuple(int(c) for c in V[b])}" for a, b in edges]
    frames = list(range(k0, min(k1 + 1, len(H_hist))))
    ent_max = max(max(abs(H_hist[k][b] - H_hist[k][a]) for a, b in edges) for k in frames)
    ymax = max(ent_max, max(den)) * 1.1
    x = np.arange(1, len(edges) + 1); bw = 0.4
    fig, ax = plt.subplots(figsize=(13, 7))
    be = ax.bar(x - bw / 2, [0] * len(edges), bw, color="#ff6b9d", label="entropy gradient  |H_j - H_i|")
    bd = ax.bar(x + bw / 2, den, bw, color="#00516a", label="density gradient  |grad rho . dx|")
    ax.set_ylim(0, ymax); ax.set_ylabel("gradient (bits)")
    ax.set_xlabel("edge along the path (node pair)")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=6)
    ax.grid(alpha=0.3, axis="y"); ax.legend(loc="upper left")
    title = ax.set_title("")

    def update(k):
        ent = [abs(float(H_hist[k][b] - H_hist[k][a])) for a, b in edges]
        for r, e in zip(be, ent):
            r.set_height(e)
        title.set_text(f"digit {digit}: the entropy vs density gradient building on the fixed geodesic  —  K={k}")
        return list(be) + [title]

    anim = animation.FuncAnimation(fig, update, frames=frames, interval=80, blit=False)
    out = os.path.join(HERE, f"learning_anim_balance_digit{digit}_{k0}_{k1}.gif")
    anim.save(out, writer=animation.PillowWriter(fps=12))
    plt.close(fig)
    print("wrote", out)


def plot_balance(digit):
    """Along the final geodesic, the entropy gradient |H_j-H_i| and the density gradient |grad rho . dx| per edge."""
    run(digit, verbose=False)
    H, E, drho, V = run.final_H, run.E, run.drho, run.V
    path = run.paths_idx[-1]
    idx = {}
    for k, (a, b) in enumerate(E):
        idx[(int(a), int(b))] = idx[(int(b), int(a))] = k
    ent, den, labels = [], [], []
    for a, b in zip(path[:-1], path[1:]):
        k = idx[(a, b)]
        ent.append(abs(float(H[b] - H[a]))); den.append(abs(float(drho[k])))
        labels.append(f"{tuple(int(c) for c in V[a])}\n{tuple(int(c) for c in V[b])}")
    x = np.arange(1, len(ent) + 1)
    bw = 0.4
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.bar(x - bw / 2, ent, bw, color="#ff6b9d", label="entropy gradient  |H_j - H_i|")
    ax.bar(x + bw / 2, den, bw, color="#00516a", label="density gradient  |grad rho . dx|")
    ax.set_ylabel("gradient (bits)")
    ax.set_xlabel("edge along the path (node pair)")
    ax.set_title(f"digit {digit}: the entropy and density gradients, two columns per edge")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=6)
    ax.grid(alpha=0.3, axis="y", which="both"); ax.legend()
    fig.tight_layout()
    out = os.path.join(HERE, f"learning_balance_digit{digit}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)


def plot_minimality(digit):
    """In the FINAL field, the accumulated length of each distinct geodesic the learning tried.
    The discovered (final) geodesic is the shortest: it sits lowest. The cost is the final edge weight."""
    run(digit, verbose=False)
    H, E, drho, space, V = run.final_H, run.E, run.drho, run.space, run.V
    w = edge_weight(H, E, drho, space)
    wd = {}                                                    # edge weight by node pair, both directions
    for (a, b), ww in zip(E, w):
        wd[(int(a), int(b))] = wd[(int(b), int(a))] = float(ww)
    # the distinct paths the learning tried (node indices), collapsed
    distinct = []
    for p in run.paths_idx:
        if not distinct or distinct[-1] != p:
            distinct.append(p)
    final = distinct[-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    labelled = False
    for p in distinct:
        cum = [0.0]
        for a, b in zip(p[:-1], p[1:]):
            cum.append(cum[-1] + wd[(a, b)])
        is_final = p == final
        lab = None
        if p == final and not labelled:
            lab = f"discovered geodesic ({len(p)} nodes, {cum[-1]:.0f} bits)"; labelled = True
        elif p != final and not hasattr(ax, "_tried"):
            lab = "paths the learning tried"; ax._tried = True
        ax.plot(range(1, len(cum) + 1), cum, marker="o", ms=4 if is_final else 2,
                lw=2.4 if is_final else 0.8,
                color="#ff6b9d" if is_final else "#9fb0c3", alpha=1 if is_final else 0.6,
                label=lab, zorder=3 if is_final else 1)
    ax.set_xlabel("node along the path"); ax.set_ylabel("accumulated length in the final field  (bits)")
    ax.set_title(f"digit {digit}: in the final field, the discovered geodesic is the shortest\n"
                 f"(every path the learning tried, evaluated in the same field)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    out = os.path.join(HERE, f"learning_minimality_digit{digit}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)


def plot_accumulated(digit):
    """For each distinct geodesic: the accumulated length, node after node, from the start to the end (bits)."""
    run(digit, verbose=False)
    per = run.per_pass
    rows = []
    for K, (xyz, bits, same, cum) in enumerate(per):
        key = tuple(map(tuple, xyz))
        if rows and rows[-1][0] == key:
            rows[-1][2], rows[-1][3] = K, cum
        else:
            rows.append([key, K, K, cum])
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(10, 7))
    for r, (key, k0, k1, cum) in enumerate(rows):
        label = f"K {k0}-{k1}" if k1 > k0 else f"K {k0}"
        ax.plot(range(1, len(cum) + 1), cum, marker="o", ms=4, lw=1.6,
                color=cmap(r / max(len(rows) - 1, 1)), label=f"{label}  ({len(cum)} nodes, {cum[-1]:.0f} bits)")
    ax.set_xlabel("node along the path"); ax.set_ylabel("accumulated length  (bits)")
    ax.set_title(f"digit {digit}: the length accumulating node after node, for each geodesic")
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(HERE, f"learning_accumulated_digit{digit}.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("wrote", out)


def table(digit, neurons=False):
    """A table: one row per distinct geodesic (with its pass range); each cell a node of the path,
    as its coordinate (x,y,z) or, with neurons=True, its number of neurons from the density."""
    n_grid = np.load(os.path.join(SCRIPTS, "simplex_noise", "density_gradient_3d.npz"))["n"]
    run(digit, verbose=False)
    per = run.per_pass
    # collapse consecutive identical geodesics into distinct ones, with their pass range
    rows = []
    for K, (xyz, bits, same, cum) in enumerate(per):
        key = tuple(map(tuple, xyz))
        if rows and rows[-1][0] == key:
            rows[-1][2] = K                                    # extend the pass range
            rows[-1][3] = bits                                 # the length at the last pass on this path
        else:
            rows.append([key, K, K, bits])
    ncol = max(len(k) for k, _, _, _ in rows)
    header = ["passes K", "nodes"] + [f"node {i+1}" for i in range(ncol)] + ["length at the\nlast pass (bits)"]
    cells = []
    for key, k0, k1, bits in rows:
        line = [f"{k0}-{k1}" if k1 > k0 else f"{k0}", str(len(key))]
        if neurons:
            line += [str(int(round(n_grid[x, y, z]))) for (x, y, z) in key]
        else:
            line += [f"({x},{y},{z})" for (x, y, z) in key]
        line += [""] * (ncol - len(key)) + [f"{bits:.1f}"]
        cells.append(line)
    # print it
    print(f"\ndigit {digit}: {len(rows)} distinct geodesics over {len(per)} passes")
    print("  " + " | ".join(header))
    for line in cells:
        print("  " + " | ".join(c for c in line if True))
    # render it
    fig, ax = plt.subplots(figsize=(1.3 + 1.6 * ncol, 0.8 + 0.75 * len(rows)))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(13); t.scale(1, 2.2)
    for c in range(len(header)):
        t[0, c].set_facecolor("#0a1628"); t[0, c].set_text_props(color="white"); t[0, c].set_height(1.7 * t[0, c].get_height())
    for r, row in enumerate(rows, start=1):
        t[r, 0].set_facecolor("#e9f3f7")
    end_node = tuple(int(c) for c in rows[-1][0][-1])
    what = "the neurons of each node" if neurons else "the node coordinates"
    ax.set_title(f"digit {digit}: the architectures discovered over the {len(per)} passes, {what} "
                 f"(start {START_XYZ} -> end {end_node})", fontsize=16, pad=14)
    fig.tight_layout()
    out = os.path.join(HERE, f"learning_table_digit{digit}{'_neurons' if neurons else ''}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def all_figure(data):
    """The twenty figures: for each digit, its entropy trajectory and its geodesic through the field."""
    cmap = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(22, 13))
    for d in range(10):
        hist, xyz, n_path, bits = data[d]
        col = d % 5
        trow, grow = (0, 1) if d < 5 else (2, 3)
        # the entropy trajectory
        ax = fig.add_subplot(4, 5, trow * 5 + col + 1)
        ax.plot([k for k, _ in hist], [h for _, h in hist], color=cmap(d), lw=1.8)
        ax.axhline(0, color="#aaaaaa", lw=0.7)
        ax.set_title(f"digit {d}: entropy  (final {hist[-1][1]:.1f} bits)", fontsize=10)
        ax.set_xlabel("K", fontsize=8); ax.grid(alpha=0.3)
        # the geodesic through the field
        ax = fig.add_subplot(4, 5, grow * 5 + col + 1, projection="3d")
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color="#ff6b9d", lw=1.3)
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=n_path * 0.6, c=n_path, cmap="viridis")
        ax.scatter(*xyz[0], s=70, color="#00d4ff", marker="o")
        ax.scatter(*xyz[-1], s=70, color="#ff6b9d", marker="s")
        ax.set_title(f"digit {d}: path  {len(xyz)} nodes, {bits:.0f} bits", fontsize=10)
        ax.tick_params(labelsize=6)
    fig.suptitle("The ten digits: entropy trajectory (rows 1, 3) and geodesic (rows 2, 4)", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = os.path.join(HERE, "learning_all.png")
    fig.savefig(out, dpi=110); plt.close(fig)
    print("wrote", out)


def compare(histories):
    """The ten entropy trajectories on one axis."""
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 6))
    for d, hist in histories.items():
        Ks = [k for k, _ in hist]
        Hs = [h for _, h in hist]
        ax.plot(Ks, Hs, color=cmap(d), lw=2, label=f"digit {d}")
    ax.axhline(0, color="#aaaaaa", lw=0.8)
    ax.set_xlabel("pass K"); ax.set_ylabel("entropy along the path  H  (bits)")
    ax.set_title("The entropy trajectory of each digit (one image per learning)")
    ax.legend(ncol=2, fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(HERE, "learning_compare.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("\nwrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run the ten digits")
    ap.add_argument("--digit", type=int, default=0)
    args = ap.parse_args()
    digits = range(10) if args.all else [args.digit]
    data = {}
    for d in digits:
        print(f"\n=== digit {d} ===")
        data[d] = run(d, verbose=(not args.all))
    if args.all:
        compare({d: data[d][0] for d in data})
        all_figure(data)
