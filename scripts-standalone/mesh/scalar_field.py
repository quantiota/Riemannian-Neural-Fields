"""
The scalar field on the mesh from one node with an entropy value, built with FEniCS (Paper III, 6.4.4 and 7.7: H at one
node, H = 0 at all others; the scalar field h_h is assembled with the FEM shape functions).

    h_h(r) = sum_n H_n phi_n(r) = H_n0 phi_n0(r)

pydec builds the mesh (build_mesh.py); FEniCS receives the same nodes and tetrahedra and completes it with the field:
phi_n are the linear Lagrange shape functions (P1): 1 at node n, 0 at every other node, linear on each tetrahedron.

3D only: FEniCS cells stop at tetrahedra.

    /usr/bin/python3 scalar_field.py                  # node (7, 7, 7), H = 1
    /usr/bin/python3 scalar_field.py 7 7 7 -16.1      # node and entropy value

Runs with the system Python (legacy FEniCS, dolfin 2019.2): see NOTE-python-environment.md.
"""
import sys
from math import factorial
import numpy as np
import dolfin
from build_mesh import build_mesh

SHAPE = (15, 15, 15)
dolfin.set_log_level(dolfin.LogLevel.WARNING)


def fenics_mesh(V, S):
    """The pydec nodes and tetrahedra, as a FEniCS mesh (same nodes, same numbering, same tetrahedra)."""
    mesh = dolfin.Mesh()
    ed = dolfin.MeshEditor()
    ed.open(mesh, "tetrahedron", 3, 3)
    ed.init_vertices(len(V))
    for i, v in enumerate(V):
        ed.add_vertex(i, dolfin.Point(*v))
    ed.init_cells(len(S))
    for c, s in enumerate(S):
        ed.add_cell(c, np.asarray(s, dtype=np.uintp))
    ed.close()
    return mesh


def make_field(node, value, shape=SHAPE):
    """The FEniCS field h_h with H = value at `node` and H = 0 at every other node.

    Returns (h, mesh, V, S, n0): h the FEniCS Function, mesh the FEniCS mesh, V, S the pydec nodes and tetrahedra,
    n0 the index of the node.
    """
    sc, V, S = build_mesh(shape)
    mesh = fenics_mesh(V, S)
    P1 = dolfin.FunctionSpace(mesh, "P", 1)                                # linear Lagrange: the shape functions phi_n
    h = dolfin.Function(P1)
    n0 = int(np.where(np.all(V == np.array(node, float), axis=1))[0][0])
    values = np.zeros(len(V)); values[n0] = value                          # H_n: value at the node, 0 elsewhere
    h.vector()[dolfin.vertex_to_dof_map(P1)] = values                      # node values -> FEniCS degrees of freedom
    return h, mesh, V, S, n0


def field_from_values(mesh, values):
    """The FEniCS field h_h on `mesh` with the value H_n at every node n (values in the pydec node order)."""
    P1 = dolfin.FunctionSpace(mesh, "P", 1)
    h = dolfin.Function(P1)
    h.vector()[dolfin.vertex_to_dof_map(P1)] = np.asarray(values, float)
    return h


if __name__ == "__main__":
    node = tuple(int(v) for v in sys.argv[1:4]) if len(sys.argv) >= 4 else (7, 7, 7)
    value = float(sys.argv[4]) if len(sys.argv) >= 5 else 1.0
    D = len(SHAPE)

    h, mesh, V, S, n0 = make_field(node, value)
    cells = mesh.cells()
    support = np.where(np.any(cells == n0, axis=1))[0]                       # the tetrahedra containing the node
    print(f"mesh {' x '.join(map(str, SHAPE))}: {mesh.num_vertices()} nodes, {mesh.num_cells()} tetrahedra (pydec -> FEniCS)")
    print(f"node {node}: H = {value:g}; all other {len(V) - 1} nodes: H = 0")
    print(f"tetrahedra containing the node (where h_h is nonzero): {len(support)}  (an interior node: (D + 1)! = {factorial(D + 1)})")
    ok = True

    # 0. FEniCS kept the pydec mesh: same nodes, same tetrahedra
    same = np.allclose(mesh.coordinates(), V) and {tuple(sorted(c)) for c in cells.tolist()} == {tuple(sorted(s)) for s in S.tolist()}
    print(f"0. FEniCS mesh = pydec mesh (nodes and tetrahedra): {'ok' if same else 'FAILED'}"); ok &= same

    # 1. at the nodes, the field equals the node values
    Hv = np.zeros(len(V)); Hv[n0] = value
    err = np.abs(h.compute_vertex_values(mesh) - Hv).max()
    print(f"1. h_h at the nodes = H_n: max error {err:.1e}"); ok &= err < 1e-12

    # 2. outside the tetrahedra containing the node, the field is zero
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, np.array(SHAPE) - 1, size=(20000, D))
    tree = mesh.bounding_box_tree()
    vals = np.array([h(dolfin.Point(*p)) for p in pts])
    inside = np.isin([tree.compute_first_entity_collision(dolfin.Point(*p)) for p in pts], support)
    zero_out = np.all(np.abs(vals[~inside]) < 1e-14)
    print(f"2. h_h = 0 outside those tetrahedra ({(~inside).sum()} of {len(pts)} points): {'ok' if zero_out else 'FAILED'}")
    ok &= bool(zero_out)

    # 3. continuity: the field changes by about the step over a step of 1e-9 (no jump across faces)
    eps = 1e-9; jump = 0.0
    for p in pts[inside][:2000]:
        d = rng.normal(size=D); d /= np.linalg.norm(d)
        jump = max(jump, abs(h(dolfin.Point(*(p + eps * d))) - h(dolfin.Point(*p))))
    print(f"3. h_h is continuous: largest change over a step of 1e-9: {jump:.1e}"); ok &= jump < 1e-6

    # 4. along an edge from the node, the field decreases linearly from H to 0
    q = np.array(node, float) + np.array([1.0, 0.0, 0.0]) * (1 if node[0] < SHAPE[0] - 1 else -1)
    ts = (0, 0.25, 0.5, 0.75, 1)
    line = [round(float(h(dolfin.Point(*(np.array(node) + t * (q - np.array(node)))))), 6) for t in ts]
    lin_ok = np.allclose(line, [value * (1 - t) for t in ts])
    print(f"4. along an edge from the node, at t = 0, 1/4, 1/2, 3/4, 1: {line}: {'ok' if lin_ok else 'FAILED'}"); ok &= lin_ok

    # 5. the integral (FEniCS assembly): int h_h dV = H * (volume of the tetrahedra containing the node) / (D + 1)
    integral = dolfin.assemble(h * dolfin.dx)
    star = sum(dolfin.Cell(mesh, int(c)).volume() for c in support)
    expect = value * star / (D + 1)
    print(f"5. integral of h_h = {integral:.6f}  (H x {star:g} / {D + 1} = {expect:.6f}): {'ok' if abs(integral - expect) < 1e-10 else 'FAILED'}")
    ok &= abs(integral - expect) < 1e-10

    print(f"h_h: min {vals.min():.4f}, max {max(vals.max(), value):.4f}")
    print("all checks passed" if ok else "some checks FAILED")

    # the slice through the node: the plane z = node[2], the FEniCS field and the mesh lines of the plane
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    zc = node[2]; nx, ny = SHAPE[0], SHAPE[1]
    xs = np.linspace(0, nx - 1, 281); ys = np.linspace(0, ny - 1, 281)
    F = np.array([[h(dolfin.Point(x, y, zc)) for x in xs] for y in ys])
    fig, ax = plt.subplots(figsize=(8, 7))
    vir = plt.get_cmap("viridis")
    cmap = LinearSegmentedColormap.from_list("null_dark_blue", ["#0a1628"] + [vir(t) for t in np.linspace(0.25, 1, 8)])  # 0: dark blue
    im = ax.imshow(F, origin="lower", extent=(0, nx - 1, 0, ny - 1), cmap=cmap)
    for i in range(nx): ax.plot([i, i], [0, ny - 1], color="white", lw=0.4, alpha=0.5)
    for j in range(ny): ax.plot([0, nx - 1], [j, j], color="white", lw=0.4, alpha=0.5)
    for i in range(nx - 1):                                           # the diagonals of the Kuhn split in this plane
        for j in range(ny - 1): ax.plot([i, i + 1], [j, j + 1], color="white", lw=0.4, alpha=0.5)
    ax.plot(node[0], node[1], "o", color="#ff6b9d", ms=7)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(rf"$h_h(\mathbf{{r}})$ on the plane $z = {zc}$: $H = {value:g}$ at node {node}, 0 at all other nodes")
    fig.colorbar(im, ax=ax, label=r"$h_h(\mathbf{r})$")
    fig.savefig("scalar_field_slice.png", dpi=120, bbox_inches="tight")
    print("slice: scalar_field_slice.png")
