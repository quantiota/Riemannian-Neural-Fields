"""The metric along the geodesic, pass by pass, on the learning run of video 22 (scripts/learning, digit 0, image 1).

On each edge of the geodesic of pass K, the metric along the edge is known from its weight. With e = dx / |dx| the
Euclidean unit vector of the edge (not normalized in g: a unit tangent T normalized in g has g(T, T) = 1):

    g(e, e) = ds^2 / |dx|^2 = 1 + (H_j - H_i)^2 / |dx|^2 + (grad rho . dx)^2 / |dx|^2
              space          entropy part                 density part

The geodesic of pass K is chosen under the entropy field before the update of that pass: H_hist[K-1] (0 at K = 0),
the same field whose edge weights Dijkstra used. The x-axis is the length along the geodesic, in bits (each edge
spans the stretch it contributes).

    /opt/venv/bin/python metric_along_geodesic.py     ->  metric_along_geodesic_digit0.png, metric_along_geodesic_total_digit0.png,
                                                      metric_along_geodesic_parts_digit0.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "learning"))                 # scripts/learning
import learning_run as L  # noqa: E402

L.run(0, verbose=False)
V, E, drho, space = L.run.V, L.run.E, L.run.drho, L.run.space
P, Hh, per = L.run.paths_idx, L.run.H_hist, L.run.per_pass
edge = {}
for e, (i, j) in enumerate(E):
    edge[(int(i), int(j))] = e; edge[(int(j), int(i))] = e

changes = [k for k in range(1, len(P)) if P[k] != P[k - 1]]
changes_end = [c - 1 for c in changes]
passes = [0] + changes + [len(P) - 1]
fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharey=True)
check, lines = [], []
for ax, k in zip(axes.flat, passes):
    H = Hh[k - 1] if k > 0 else np.zeros(len(V))
    path = P[k]
    s0, ent, den, wid = [], [], [], []
    s = 0.0
    for a, b in zip(path[:-1], path[1:]):
        e = edge[(a, b)]
        dx2 = space[e]; dh = H[b] - H[a]
        ds = np.sqrt(dh ** 2 + drho[e] ** 2 + dx2)
        s0.append(s); wid.append(ds); ent.append(dh ** 2 / dx2); den.append(drho[e] ** 2 / dx2); s += ds
    check.append(abs(s - per[k][1]))
    lines.append((k, np.r_[s0, s], np.array(den) + np.array(ent) + 1, np.array(den), np.array(ent)))                                   # the same length as the run reports
    s0, wid, ent, den = map(np.array, (s0, wid, ent, den))
    ax.bar(s0, np.ones_like(s0), width=wid, align="edge", color="#9aa7b8", edgecolor="#0a1628", lw=0.6, label="space: 1")
    ax.bar(s0, den, width=wid, bottom=1, align="edge", color="#00d4ff", edgecolor="#0a1628", lw=0.6, label="density part")
    ax.bar(s0, ent, width=wid, bottom=1 + den, align="edge", color="#ff6b9d", edgecolor="#0a1628", lw=0.6, label="entropy part")
    ax.set_yscale("log")
    tag = "before any entropy" if k == 0 else ("the last pass" if k == len(P) - 1 else "architecture change")
    ax.set_title(f"K = {k}: {len(path)} nodes, {s:.1f} bits\n({tag})", fontsize=12)
    ax.set_xlabel("length along the geodesic (bits)"); ax.grid(alpha=0.3, axis="y")
for ax in axes[:, 0]:
    ax.set_ylabel("g(ê, ê) on each edge (log scale)")
axes.flat[0].legend(fontsize=10, loc="upper left")
fig.suptitle("digit 0, image 1: the metric along the geodesic, g(ê, ê) = Δs²/|dx|² = 1 + entropy part + density part   (ê = dx/|dx|, the Euclidean unit vector of the edge)", fontsize=13)
fig.tight_layout()
out = os.path.join(HERE, "metric_along_geodesic_digit0.png")
fig.savefig(out, dpi=120); plt.close(fig)
# the total g(ê, ê) of the 8 geodesics: one row each, the same length axis, so the lines do not overlap
COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf", "#e6c200"]
def eight_rows(parts, name):
    fig, axs = plt.subplots(len(lines), 1, figsize=(16, 20), sharex=True)
    from matplotlib.transforms import blended_transform_factory  # noqa: E402
    for n, (ax, (k, sb, tot, den_, ent_)) in enumerate(zip(axs, lines)):
        arch = min(n + 1, len(lines) - 1)                                  # architecture 1..7; the last pass is architecture 7
        what = "before any entropy" if k == 0 else ("the last pass" if n == len(lines) - 1 else "architecture change")
        if parts:                                                          # the three parts, stacked
            one = np.ones_like(tot)
            ax.stairs(one, sb, baseline=0, fill=True, color="#9aa7b8", label="space: 1")
            ax.stairs(one + den_, sb, baseline=one, fill=True, color="#00d4ff", label="density part")
            ax.stairs(tot, sb, baseline=one + den_, fill=True, color="#ff6b9d", label="entropy part")
            ax.stairs(tot, sb, color=COLORS[n] if n else "#444", lw=1.6)
        else:
            ax.stairs(tot, sb, color=COLORS[n], lw=2.5, fill=True, alpha=0.35)
            ax.stairs(tot, sb, color=COLORS[n], lw=2.5)
        top = float(tot.max())
        ax.set_ylim(0, top * 1.25); ax.set_yticks([0, round(top)]); ax.tick_params(labelsize=10)
        # its architecture: the node coordinates in 3D space, at their position along the length axis
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        gap = 2.4                                                          # bits between two labels, so they never overlap
        lx = list(map(float, sb))
        for i in range(1, len(lx)):
            lx[i] = max(lx[i], lx[i - 1] + gap)
        shift = max(0.0, lx[-1] - max(float(sb[-1]), 0.0) - 0.0)
        for i in range(len(lx)):                                           # spread around the true positions, not only to the right
            lx[i] -= shift / 2
        for i in range(len(lx) - 2, -1, -1):
            lx[i] = min(lx[i], lx[i + 1] - gap)
        col = COLORS[n] if n else "#444"
        for x, x2, p in zip(sb, lx, P[k]):
            ax.plot([x, x, x2], [0, -0.05, -0.12], transform=tr, color=col, lw=0.7, clip_on=False)
            ax.text(x2, -0.14, "(%d,%d,%d)" % tuple(int(c) for c in V[p]), transform=tr, rotation=90, ha="center", va="top",
                    fontsize=7.5, color=col)
        ax.text(0.006, 0.86, f"{n + 1}", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", color=COLORS[n] if n else "#444")
        ax.grid(alpha=0.3)
        k0 = ([0] + changes)[arch - 1]; k1 = (changes_end + [len(P) - 1])[arch - 1]   # the passes of this architecture
        ax.text(1.005, 0.5, f"{n + 1}. architecture {arch}, passes K = {k0}-{k1}\nshown: K = {k} ({what})\n{len(P[k])} nodes, {sb[-1]:.1f} bits",
                transform=ax.transAxes, fontsize=10.5, va="center", color=COLORS[n] if n else "#444")
    for ax in axs:
        ax.tick_params(axis="x", labelbottom=False)
    axs[0].tick_params(axis="x", labeltop=True, top=True, labelsize=11)        # the length axis, once, at the top
    axs[0].xaxis.set_label_position("top")
    axs[0].set_xlabel("length along the geodesic (bits)", fontsize=13)
    fig.text(0.01, 0.5, "g(ê, ê) = Δs²/|dx|² on each edge, ê = dx/|dx| the Euclidean unit vector (each row on its own scale: 0 and its maximum). Under each row: its nodes in 3D space", rotation=90, va="center", fontsize=12)
    if parts:
        axs[0].legend(loc="upper right", fontsize=11, ncol=3, framealpha=0.95)
    fig.suptitle("digit 0, image 1: the metric along the geodesic at 8 passes (K = 0, the six re-routes, K = 399)"
                 + (": its density and entropy parts" if parts else "") + "\n"
                 "g(ê, ê) = Δs²/|dx|²: the metric along the Euclidean unit vector ê = dx/|dx| of each edge, the stretch of a unit Euclidean step along the edge", fontsize=14)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.93, bottom=0.07, hspace=0.95)
    out2 = os.path.join(HERE, name)
    fig.savefig(out2, dpi=120); plt.close(fig)


eight_rows(False, "metric_along_geodesic_total_digit0.png")
eight_rows(True, "metric_along_geodesic_parts_digit0.png")
print("wrote", os.path.join(HERE, "metric_along_geodesic_parts_digit0.png"))
print("wrote", os.path.join(HERE, "metric_along_geodesic_total_digit0.png"))
print("passes", passes, "| largest difference with the run's length:", f"{max(check):.1e} bits")
print("wrote", out)
