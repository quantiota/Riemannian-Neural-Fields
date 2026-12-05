# The mesh and the scalar field (3D)

The mesh-and-field step of the Riemannian Neural Field (Paper III, §6.4.4 and §7.7):

- **pydec** builds the mesh: one node per density cell, the simplices, the edges (on which Dijkstra computes the discrete
  geodesics) and the exterior derivative d₀.
- **FEniCS** completes it with the scalar field on the same tetrahedra:

$$h_h(\mathbf r) = \sum_{\mathfrak n} H_{\mathfrak n}\,\varphi_{\mathfrak n}(\mathbf r)$$

where $\varphi_{\mathfrak n}$ are the linear (P1) shape functions: 1 at node $\mathfrak n$, 0 at every other node, linear on
each tetrahedron.

The start follows the paper: learning begins with a single activated node, the node where the entropy is defined;
$H = 0$ at every other node.

## Files, in order

| File | What it does |
|---|---|
| `build_mesh.py` | `build_mesh(shape)`: the nodes and cubes (`pydec.mesh.generation.cube_grid`), each cube cut into 𝔻! simplices along its main diagonal (the Kuhn split: pydec cuts cubes only up to 2D), and the simplicial complex (`pydec.simplicial_complex`): nodes, edges, …, simplices, and d₀. Works in any dimension 𝔻. |
| `scalar_field.py` | `make_field(node, value)`: the pydec mesh passed to FEniCS (`MeshEditor`, same nodes and tetrahedra), the P1 function space, and the field with $H$ = `value` at `node`, 0 elsewhere. Writes `scalar_field_slice.png`, the plane through the node. 3D. |
| `support_rotation.py` | Illustration only: the region where $h_h \neq 0$, rotating (`support_rotation.mp4`); the null entropy is transparent. |
| `NOTE-python-environment.md` | Why these scripts run with the system Python, and the Dockerfile setup. |

## Running

```bash
/usr/bin/python3 build_mesh.py                     # checks: 15³ (3D), 15⁴ (4D), 5⁵ (5D)
/usr/bin/python3 scalar_field.py                   # node (7, 7, 7), H = 1
/usr/bin/python3 scalar_field.py 7 7 7 -16.1       # another node and entropy value
/usr/bin/python3 support_rotation.py
```

Requires legacy FEniCS (dolfin 2019.2, Debian package `fenics`) and the original pydec
(`git+https://github.com/hirani/pydec`), both in the system Python: see `NOTE-python-environment.md`.

## Checks

**`build_mesh.py`** (each dimension):

| Check | 3D, 15³ | 4D, 15⁴ | 5D, 5⁵ |
|---|---|---|---|
| nodes / edges / 𝔻-simplices | 3,375 / 21,014 / 16,464 | 50,625 / 656,656 / 921,984 | 3,125 / 55,924 / 122,880 |
| Euler characteristic = 1 (the mesh fills the cube, no hole, no overlap) | ✓ | ✓ | ✓ |
| edges at an interior node, 2(2^𝔻 − 1) | 14 ✓ | 30 ✓ | 62 ✓ |
| simplices around an interior node, (𝔻 + 1)! | 24 ✓ | 120 ✓ | 720 ✓ |
| d₀ gives the differences of node values along the edges | ✓ | ✓ | ✓ |

**`scalar_field.py`** (node (7, 7, 7), H = 1):

| # | Check | Result |
|---|---|---|
| 0 | FEniCS uses the pydec mesh unchanged (nodes and tetrahedra) | ✓ |
| — | tetrahedra where $h_h \neq 0$ | 24 |
| 1 | $h_h = H_{\mathfrak n}$ at every node | exact |
| 2 | $h_h = 0$ outside those 24 tetrahedra (20,000 random points) | ✓ |
| 3 | $h_h$ is continuous (no jump across faces) | ✓ |
| 4 | along an edge from the node, $h_h$ falls linearly: 1, 0.75, 0.5, 0.25, 0 | ✓ |
| 5 | FEniCS integral $\int h_h\,dV = H \times 4 / 4$ (volume of the 24 tetrahedra / 4) | 1.000000 ✓ |

## Results

**The slice** through the node (`scalar_field.py`): $h_h$ on the plane $z = 7$, with the mesh lines and the Kuhn
diagonals of the plane; the null entropy in dark blue.

<img src="https://quantiota.github.io/Riemannian-Neural-Fields/scripts/mesh/scalar_field_slice.png" alt="The scalar field on the plane z = 7" width="560">

**The rotation** (`support_rotation.py`): the region where $h_h \neq 0$, the 24 tetrahedra around the node; the null
entropy is transparent. Click to play.

<a href="https://quantiota.github.io/Riemannian-Neural-Fields/scripts/mesh/support_rotation.mp4"><img src="https://quantiota.github.io/Riemannian-Neural-Fields/scripts/mesh/support_rotation.jpg" alt="The region where the entropy is not null, rotating" width="640"></a>

## Limits

- **The field is 3D only:** FEniCS cells stop at tetrahedra. The mesh itself is built in 4D and 5D.
- **5D at full size (15⁵):** pydec stores every face of every simplex (4D at 15⁴ already takes 1.26 GB); 5D is checked on
  a 5⁵ grid.
- **`make_field` sets one activated node,** the start of learning. Later steps define $H$ at more nodes.
