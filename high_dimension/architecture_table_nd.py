"""The table of the architectures discovered in the 4D to 7D learning run (digit 0), as table() of
../scripts/learning/learning_run.py does in 3D: one row per architecture, with its passes, its nodes and the length of
its geodesic at the last of these passes. Run the learning first.

    /opt/venv/bin/python architecture_table_nd.py D      ->  learning_table_{D}d_digit0.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

D, DIGIT = int(sys.argv[1]), 0
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), {6: "learning_6d", 7: "learning_7d"}.get(D, "learning_4d_5d"))
run = np.load(os.path.join(HERE, f"learning_{D}d_digit0.npz"))
lengths, rows = run["lengths"], []                              # rows: the nodes, the first and the last pass
for K, (coords, count) in enumerate(zip(run["coords"], run["nodes"])):
    nodes = [tuple(p) for p in coords[:count].tolist()]
    if rows and rows[-1][0] == nodes:
        rows[-1][2] = K
    else:
        rows.append([nodes, K, K])

name = lambda p: "(" + ",".join(map(str, p)) + ")"               # noqa: E731
ncol = max(len(nodes) for nodes, _, _ in rows)
header = ["passes K", "nodes"] + [f"node {i + 1}" for i in range(ncol)] + ["length at the\nlast pass (bits)"]
cells = [[f"{a}-{b}" if b > a else f"{a}", str(len(nodes))] + [name(p) for p in nodes] + [""] * (ncol - len(nodes))
         + [f"{lengths[b]:.1f}"] for nodes, a, b in rows]
for line in [header] + cells:
    print(" | ".join(c.replace("\n", " ") for c in line))

wide = [1.3, 0.9] + [0.55 + 0.33 * D] * ncol + [2.0]            # inches: the coordinates need more room when D grows
fig, ax = plt.subplots(figsize=(sum(wide), 0.44 * (len(rows) + 1.7)))
ax.axis("off")
t = ax.table(cellText=cells, colLabels=header, cellLoc="center", colWidths=[w / sum(wide) for w in wide], bbox=[0, 0, 1, 1])
t.auto_set_font_size(False)
t.set_fontsize(13)
for c in range(len(header)):
    t[0, c].set_facecolor("#0a1628")
    t[0, c].set_text_props(color="white")
    t[0, c].set_height(1.7 * t[0, c].get_height())
for r in range(1, len(rows) + 1):
    t[r, 0].set_facecolor("#e9f3f7")
ax.set_title(f"{D}D, digit {DIGIT}: the architectures discovered over the {len(lengths)} passes, the node coordinates "
             f"(start {name(rows[0][0][0])} -> end {name(rows[0][0][-1])})", fontsize=16, pad=14)
out = os.path.join(HERE, f"learning_table_{D}d_digit{DIGIT}.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
