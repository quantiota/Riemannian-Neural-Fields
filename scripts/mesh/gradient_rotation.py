"""
The nodal entropy gradient around the activated node, rotating (illustration).

With H at one node and H = 0 at all others, g_n is nonzero only at the immediate neighbours of the node (14 in 3D) and
g = 0 at the node itself (Paper III, 6.4.4). Shown: the edges of the outer faces of the 24 tetrahedra around the node,
the node, and one arrow g_n at each neighbour (length proportional to |g_n|).

    /usr/bin/python3 gradient_rotation.py            ->  gradient_rotation.mp4   (node (7, 7, 7), H = 1)

The values of g_n come from entropy_gradient.py (FEniCS element gradients, volume-weighted recovery).
"""
import os, subprocess
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scalar_field import make_field
from entropy_gradient import element_gradients, nodal_gradients

NODE, VALUE = (7, 7, 7), 1.0
BG, INK, PINK, CYAN = "#0a1628", "#ffffff", "#ff6b9d", "#00d4ff"
SCALE = 2.0                                                              # arrow length = SCALE * |g_n|

h, mesh, V, S, n0 = make_field(NODE, VALUE)
cells = mesh.cells().astype(np.int64)
grad_K, vol_K = element_gradients(h, mesh)
g = nodal_gradients(grad_K, vol_K, cells, len(V))
support = cells[np.any(cells == n0, axis=1)]                             # the tetrahedra containing the node
outer = [[V[i] for i in s if i != n0] for s in support]                  # the face opposite the node
neigh = sorted({i for s in support for i in s if i != n0})               # the immediate neighbours
edges = {tuple(sorted((a, b))) for f in support for a in f for b in f if a < b and n0 not in (a, b)}
c = np.array(NODE, float)

from mpl_toolkits.mplot3d.art3d import Line3DCollection
out = "frames_gradient"; os.makedirs(out, exist_ok=True)
fig = plt.figure(figsize=(9.6, 5.4), dpi=200); fig.set_facecolor(BG)
NF = 240
for k in range(NF):
    fig.clf(); fig.set_facecolor(BG)
    ax = fig.add_axes([0.02, 0.18, 0.72, 0.68], projection="3d", computed_zorder=False); ax.set_facecolor(BG)   # above the text lines
    for a, lo in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), c - 1.1): a(lo, lo + 2.2)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
    ax.view_init(elev=22, azim=-60 + 360 * k / NF)
    ax.add_collection3d(Line3DCollection([(V[a], V[b]) for a, b in edges], colors=[(1, 1, 1, 0.25)], linewidths=0.6))
    for i in neigh:
        ax.plot(*zip(c, V[i]), color=(1, 1, 1, 0.12), lw=0.6)
    P = V[neigh]; G = g[neigh] * SCALE
    ax.quiver(*P.T, *G.T, color=CYAN, lw=1.6, arrow_length_ratio=0.25)
    ax.scatter(*P.T, s=14, color=INK, depthshade=False)
    ax.scatter(*c, s=90, color=PINK, edgecolor=INK, linewidth=0.6, depthshade=False, zorder=50)
    fig.text(0.04, 0.93, rf"$\mathbf{{g}}_{{\mathfrak{{n}}}} \neq 0$ only at the {len(neigh)} neighbours of the node {NODE};"
             r"  $\mathbf{g} = 0$ at the node", color=INK, fontsize=13)
    fig.text(0.04, 0.88, "3D spatial dimension", color=CYAN, fontsize=12)
    fig.text(0.76, 0.50, r"arrow length $\propto |\mathbf{g}_{\mathfrak{n}}|$", color=INK, fontsize=11)
    fig.text(0.04, 0.14, "Mesh: pydec  (nodes, edges, tetrahedra)", color=INK, fontsize=11)
    fig.text(0.04, 0.10, r"Element gradients $\nabla h_K$ and volumes $|K|$: FEniCS", color=INK, fontsize=11)
    fig.text(0.04, 0.06, r"Nodal gradients $\mathbf{g}_{\mathfrak{n}}$: volume-weighted average over the tetrahedra around each node", color=INK, fontsize=11)
    fig.savefig(f"{out}/f_{k:04d}.png", facecolor=BG)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", f"{out}/f_%04d.png", "-pix_fmt", "yuv420p",
                "-vf", "scale=1920:1080", "gradient_rotation.mp4"], check=True)
for f in os.listdir(out): os.remove(os.path.join(out, f))
os.rmdir(out)
print(f"gradient_rotation.mp4: {len(support)} tetrahedra, {len(neigh)} neighbours with g != 0, |g| at the node = {np.linalg.norm(g[n0]):.1e}")
