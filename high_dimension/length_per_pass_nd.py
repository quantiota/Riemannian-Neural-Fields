"""The length of the geodesic at each pass K of the 4D to 7D learning run (digit 0), as
../scripts/learning/length_per_pass.py does in 3D. Run the learning first.

    /opt/venv/bin/python length_per_pass_nd.py D      ->  learning_length_{D}d_digit0.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D, DIGIT = int(sys.argv[1]), 0
HERE = os.path.join(HERE, {6: "learning_6d", 7: "learning_7d"}.get(D, "learning_4d_5d"))   # the folder of the run
run = np.load(os.path.join(HERE, f"learning_{D}d_digit0.npz"))
P, LEN = [tuple(p[p >= 0].tolist()) for p in run["paths"]], run["lengths"].tolist()

rows = []                                                              # the ranges of passes between re-routes
for k, p in enumerate(P):
    if rows and rows[-1]["path"] == p:
        rows[-1]["k1"] = k
    else:
        rows.append({"path": p, "k0": k, "k1": k})

COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf", "#e6c200",
          "#8c564b", "#e377c2", "#bcbd22", "#393b79", "#111111"]
fig, ax = plt.subplots(figsize=(16, 8))
for g, r in enumerate(rows):
    col = COLORS[g % len(COLORS)]
    xs = list(range(r["k0"], r["k1"] + 1))
    ax.plot(xs, [LEN[k] for k in xs], color=col, lw=2.6)
    if len(xs) == 1:
        ax.scatter(xs, [LEN[xs[0]]], s=25, color=col)
    if g > 0:
        ax.axvline(r["k0"] - 0.5, color=col, lw=1, ls="--", alpha=0.7)
    span = f"{r['k0']}-{r['k1']}" if r["k1"] > r["k0"] else f"{r['k0']}"
    fig.text(0.835, 0.86 - 0.045 * g, f"architecture {g + 1}", color=col, fontsize=13, fontweight="bold")
    fig.text(0.935, 0.86 - 0.045 * g, f"K {span}", color="#444", fontsize=12)
ax.set_xlim(-5, len(P) + 4)
ax.set_xlabel("pass K", fontsize=14)
ax.set_ylabel("length (bits)", fontsize=14)
ax.tick_params(labelsize=12)
ax.grid(alpha=0.3)
fig.text(0.835, 0.86 - 0.045 * len(rows) - 0.03,
         "dashed: a re-route\nlength: from the start node\nto the end node, in bits",
         color="#444", fontsize=11.5, va="top", linespacing=1.6)
fig.suptitle(f"{D}D, digit {DIGIT}, image 1: the length of the geodesic at each of the {len(P)} passes "
             f"({LEN[0]:.1f} bits at K = 0, {LEN[-1]:.1f} bits at K = {len(P) - 1})", fontsize=16)
fig.subplots_adjust(left=0.06, right=0.82, top=0.92, bottom=0.09)
out = os.path.join(HERE, f"learning_length_{D}d_digit{DIGIT}.png")
fig.savefig(out, dpi=150); plt.close(fig)
print(f"wrote {out}: {len(rows)} ranges, lengths from the run (K = 0: {LEN[0]:.1f}, max {max(LEN):.1f} "
      f"at K = {LEN.index(max(LEN))}, K = {len(P) - 1}: {LEN[-1]:.1f} bits)")
