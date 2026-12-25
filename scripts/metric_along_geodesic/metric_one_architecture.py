"""The metric along the geodesic at every pass between two re-routes, on the learning run of video 22
(scripts/learning, digit 0, image 1). The passes are those of architecture N (N = 1..7, in the order found).

One row per pass K of the architecture. As in metric_along_geodesic.py, on each edge:

    g(e, e) = ds^2 / |dx|^2 = 1 + (H_j - H_i)^2 / |dx|^2 + (grad rho . dx)^2 / |dx|^2
              space          entropy part                 density part

with e = dx / |dx| the Euclidean unit vector of the edge, and the field before the update of pass K: H_hist[K-1]
(0 at K = 0). The x-axis is the length along the geodesic, in bits.

    /opt/venv/bin/python metric_one_architecture.py N pages   (every pass of architecture N, pages of 8, in the folder metric_architecture{N}_K{a}-{b}/)
    /opt/venv/bin/python metric_one_architecture.py [architecture] [first pass] [last pass]   (default 1, all its passes)
        ->  metric_architecture{N}_K{a}-{b}_digit0.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "learning"))                 # scripts/learning
import learning_run as L  # noqa: E402

ARCH = int(sys.argv[1]) if len(sys.argv) > 1 else 1

L.run(0, verbose=False)
V, E, drho, space = L.run.V, L.run.E, L.run.drho, L.run.space
P, Hh, per = L.run.paths_idx, L.run.H_hist, L.run.per_pass
edge = {}
for e, (i, j) in enumerate(E):
    edge[(int(i), int(j))] = e; edge[(int(j), int(i))] = e

changes = [k for k in range(1, len(P)) if P[k] != P[k - 1]]
k0 = ([0] + changes)[ARCH - 1]
k1 = ([c - 1 for c in changes] + [len(P) - 1])[ARCH - 1]
PAGES = len(sys.argv) > 2 and sys.argv[2] == "pages"                  # every pass, in pages of 8, in one run
if PAGES:
    passes = list(range(k0, k1 + 1)); a_, b_ = k0, k1
else:
    a_, b_ = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (k0, k1)
    passes = list(range(a_, b_ + 1))
assert all(k0 <= k <= k1 for k in passes)
assert all(P[k] == P[k0] for k in passes)

rows, worst = [], 0.0
for k in passes:
    H = Hh[k - 1] if k > 0 else np.zeros(len(V))
    s, sb, ent, den = 0.0, [0.0], [], []
    for a, b in zip(P[k][:-1], P[k][1:]):
        e = edge[(a, b)]
        dx2 = space[e]; dh = H[b] - H[a]
        s += np.sqrt(dh ** 2 + drho[e] ** 2 + dx2)
        sb.append(s); ent.append(dh ** 2 / dx2); den.append(drho[e] ** 2 / dx2)
    worst = max(worst, abs(s - per[k][1]))
    rows.append((k, np.array(sb), np.array(den), np.array(ent)))
print(f"architecture {ARCH}: passes K = {k0}-{k1} | largest difference with the run's length: {worst:.1e} bits")

def draw(rows, a_, b_, passes, outdir_name):
    fig, axs = plt.subplots(len(rows), 1, figsize=(16, 2.6 * len(rows) + 2.4), sharex=True, squeeze=False)
    axs = axs[:, 0]
    for n, (ax, (k, sb, den, ent)) in enumerate(zip(axs, rows)):
        one = np.ones_like(den); tot = one + den + ent
        ax.stairs(one, sb, baseline=0, fill=True, color="#9aa7b8", label="space: 1")
        ax.stairs(one + den, sb, baseline=one, fill=True, color="#00d4ff", label="density part")
        ax.stairs(tot, sb, baseline=one + den, fill=True, color="#ff6b9d", label="entropy part")
        ax.stairs(tot, sb, color="#444", lw=1.4)
        top = float(tot.max())
        ax.set_ylim(0, top * 1.25); ax.set_yticks([0, round(top)]); ax.tick_params(labelsize=10)
        ax.grid(alpha=0.3)
        # the architecture: node coordinates in 3D space at their position along the length axis, spread so they never overlap
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        gap = 2.4
        lx = list(map(float, sb))
        for i in range(1, len(lx)):
            lx[i] = max(lx[i], lx[i - 1] + gap)
        shift = max(0.0, lx[-1] - float(sb[-1]))
        lx = [x - shift / 2 for x in lx]
        for i in range(len(lx) - 2, -1, -1):
            lx[i] = min(lx[i], lx[i + 1] - gap)
        for x, x2, p in zip(sb, lx, P[k]):
            ax.plot([x, x, x2], [0, -0.05, -0.12], transform=tr, color="#444", lw=0.7, clip_on=False)
            ax.text(x2, -0.14, "(%d,%d,%d)" % tuple(int(c) for c in V[p]), transform=tr, rotation=90, ha="center", va="top",
                    fontsize=7.5, color="#444")
        ax.text(0.006, 0.86, f"{n + 1}", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", color="#444")
        ent_share = ent.sum() / (den.sum() + ent.sum())
        ax.text(1.005, 0.5, f"{n + 1}. pass K = {k}\n{len(P[k])} nodes, {sb[-1]:.1f} bits\nentropy share: {100 * ent_share:.1f}%",
                transform=ax.transAxes, fontsize=10.5, va="center", color="#444")
    for ax in axs:
        ax.tick_params(axis="x", labelbottom=False)
    axs[0].tick_params(axis="x", labeltop=True, top=True, labelsize=11)
    axs[0].xaxis.set_label_position("top")
    axs[0].set_xlabel("length along the geodesic (bits)", fontsize=13)
    axs[0].legend(loc="upper right", fontsize=11, ncol=3, framealpha=0.95)
    fig.text(0.01, 0.5, "g(ê, ê) = Δs²/|dx|² on each edge (each row on its own scale: 0 and its maximum). Under each row: its nodes in 3D space",
             rotation=90, va="center", fontsize=12)
    part = "" if (a_, b_) == (k0, k1) else f" (shown here: K = {a_}-{b_})"
    fig.suptitle(f"digit 0, image 1: architecture {ARCH}, passes K = {k0}-{k1}{part}\n"
                 + "The metric along the geodesic at every pass. "
                 + "g(ê, ê) = Δs²/|dx|², ê = dx/|dx| the Euclidean unit vector of each edge; field before the update of pass K",
                 fontsize=14)
    fig.subplots_adjust(left=0.06, right=0.82, top=1 - 1.75 / (2.6 * len(rows) + 2.4), bottom=0.9 / (2.6 * len(rows) + 2.4), hspace=0.95)
    out = outdir_name(a_, b_)
    fig.savefig(out, dpi=120); plt.close(fig)
    print("wrote", out)


if PAGES:
    d = os.path.join(HERE, f"metric_architecture{ARCH}_K{k0}-{k1}")
    os.makedirs(d, exist_ok=True)
    for i in range(0, len(rows), 8):
        r = rows[i:i + 8]
        draw(r, r[0][0], r[-1][0], [x[0] for x in r],
             lambda a, b: os.path.join(d, f"metric_architecture{ARCH}_K{a:03d}-{b:03d}_digit0.png"))
else:
    draw(rows, a_, b_, passes, lambda a, b: os.path.join(HERE, f"metric_architecture{ARCH}_K{a}-{b}_digit0.png"))
