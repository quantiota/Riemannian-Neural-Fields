"""
The region where the entropy is not null, isolated and rotating.

With H at one node and H = 0 at all others, h_h is nonzero only on the simplices that contain the node (24 tetrahedra
in 3D). Shown: the edges of their outer faces (the face opposite the node, where h_h = 0), the 14 edges from the
node to its neighbours (mesh lines), and points inside coloured by h_h, with opacity growing with h_h: the null entropy
is transparent.

    /usr/bin/python3 support_rotation.py            ->  support_rotation.mp4   (node (7, 7, 7), H = 1)

The values of h_h come from FEniCS (scalar_field.make_field).
"""
import os, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import dolfin
from scalar_field import SHAPE, make_field                              # the FEniCS field on the pydec mesh

NODE, VALUE = (7, 7, 7), 1.0
BG, INK, PINK = "#0a1628", "#ffffff", "#ff6b9d"
vir = plt.get_cmap("viridis")
CMAP = LinearSegmentedColormap.from_list("null_dark_blue", [BG] + [vir(t) for t in np.linspace(0.25, 1, 8)])

h, mesh, V, S, _ = make_field(NODE, VALUE)
index = {tuple(int(x) for x in v): i for i, v in enumerate(V)}
n0 = index[NODE]
support = S[np.any(S == n0, axis=1)]                                    # the simplices containing the node
outer = [[V[i] for i in s if i != n0] for s in support]                  # the face opposite the node (h_h = 0)
neigh = sorted({i for s in support for i in s if i != n0})               # the neighbours of the node

rng = np.random.default_rng(1)                                           # points inside the support, coloured by h_h
pts = []
for s in support:
    w = rng.dirichlet(np.ones(4), size=500)
    pts.append(w @ V[s])
pts = np.concatenate(pts); vals = np.array([h(dolfin.Point(*p)) for p in pts])      # h_h from FEniCS
RGBA = CMAP(vals / VALUE); RGBA[:, 3] = vals / VALUE                    # opacity = h_h / H: transparent where h_h = 0
order = np.argsort(vals); pts, vals, RGBA = pts[order], vals[order], RGBA[order]   # the brightest drawn last
c = np.array(NODE, float)
t = np.linspace(0, 1, 256)[:, None]
BAR = CMAP(np.repeat(t, 4, axis=1)); BAR[..., 3] = np.repeat(t, 4, axis=1)          # opacity = h_h / H, as the points
CHECK = np.ones((32, 4, 3)) * 0.55; CHECK[(np.add.outer(np.arange(32), np.arange(4)) % 2) == 1] = 0.85   # light checkerboard

out = "frames_support"; os.makedirs(out, exist_ok=True)
fig = plt.figure(figsize=(9.6, 5.4), dpi=200); fig.set_facecolor(BG)
NF = 240
for k in range(NF):
    fig.clf(); fig.set_facecolor(BG)
    ax = fig.add_axes([0.02, 0.02, 0.72, 0.9], projection="3d", computed_zorder=False); ax.set_facecolor(BG)
    for a, lo in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), c - 1.1): a(lo, lo + 2.2)
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
    ax.view_init(elev=22, azim=-60 + 360 * k / NF)
    ax.add_collection3d(Poly3DCollection(outer, facecolor=(0, 0, 0, 0), edgecolor=(1, 1, 1, 0.25), linewidth=0.6))
    for i in neigh:
        ax.plot(*zip(c, V[i]), color=(1, 1, 1, 0.2), lw=0.6)
    ax.scatter(*pts.T, c=RGBA, s=6, depthshade=False)
    ax.scatter(*c, s=90, color=PINK, edgecolor=INK, linewidth=0.6, depthshade=False, zorder=50)
    fig.text(0.04, 0.93, rf"$h_h(\mathbf{{r}}) \neq 0$ only on the {len(support)} tetrahedra around the node {NODE}", color=INK, fontsize=13)
    fig.text(0.04, 0.88, "3D spatial dimension", color="#00d4ff", fontsize=12)
    fig.text(0.04, 0.10, "Mesh: pydec  (nodes, edges, tetrahedra)", color=INK, fontsize=11)
    fig.text(0.04, 0.06, r"Scalar field $h_h(\mathbf{r})$: FEniCS  (linear shape functions on the same tetrahedra)", color=INK, fontsize=11)
    cax = fig.add_axes([0.80, 0.2, 0.02, 0.6])                          # the colour bar: colour and opacity of h_h,
    cax.imshow(CHECK, extent=(0, 1, 0, VALUE), aspect="auto", origin="lower", interpolation="nearest")   # over a
    cax.imshow(BAR, extent=(0, 1, 0, VALUE), aspect="auto", origin="lower")                             # checkerboard
    cax.set_xticks([]); cax.yaxis.tick_right(); cax.yaxis.set_label_position("right")
    cax.set_ylabel(r"$h_h(\mathbf{r})$   (transparent at 0)", color=INK); cax.tick_params(colors=INK)
    for sp in cax.spines.values(): sp.set_edgecolor(INK)
    fig.savefig(f"{out}/f_{k:04d}.png", facecolor=BG)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", f"{out}/f_%04d.png", "-pix_fmt", "yuv420p",
                "-vf", "scale=1920:1080", "support_rotation.mp4"], check=True)
for f in os.listdir(out): os.remove(os.path.join(out, f))
os.rmdir(out)
print(f"support_rotation.mp4: {len(support)} tetrahedra, {len(neigh)} neighbours, {len(pts)} points")
