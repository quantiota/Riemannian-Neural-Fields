# The metric and the edge weights (3D)

The Riemannian metric of the field (Paper III, §7.1, Eq. 19) and the length of each edge of the mesh (§7.7), with
$\alpha = \beta = \gamma = 1$: everything in bits.

## The metric: a matrix at every point

At each point the metric is a symmetric $D \times D$ matrix, $3 \times 3$ in the mesh:

$$g = \nabla h\,\nabla h^{\mathsf T} + \nabla\rho\,\nabla\rho^{\mathsf T} + I, \qquad g_{ij} = \partial_i h\,\partial_j h + \partial_i \rho\,\partial_j \rho + \delta_{ij}$$

- $\nabla h\,\nabla h^{\mathsf T}$, the entropy part: the outer product of the entropy gradient with itself;
- $\nabla\rho\,\nabla\rho^{\mathsf T}$, the density part: the same for the density gradient;
- $I$, the space part.

The rows and the columns are the coordinate directions $x, y, z$: row $i$ and column $j$ belong to the directions $i$
and $j$. With $h_x = \partial h/\partial x$, and so on:

$$g = \begin{pmatrix}
h_x h_x + \rho_x \rho_x + 1 & h_x h_y + \rho_x \rho_y & h_x h_z + \rho_x \rho_z \\
h_y h_x + \rho_y \rho_x & h_y h_y + \rho_y \rho_y + 1 & h_y h_z + \rho_y \rho_z \\
h_z h_x + \rho_z \rho_x & h_z h_y + \rho_z \rho_y & h_z h_z + \rho_z \rho_z + 1
\end{pmatrix}$$

- the diagonal ($g_{xx}, g_{yy}, g_{zz}$): the cost of a step along one axis;
- off the diagonal: how two directions are coupled;
- symmetric: $g_{ij} = g_{ji}$.

Each gradient part has rank one: it lengthens a step only along its own gradient. In a direction perpendicular to both
gradients, $g$ acts as the identity.

On each tetrahedron $\nabla h$ is constant (FEniCS, one gradient per element); the density is continuous. In
`metric.py` the matrix is built at every node, from the volume-weighted average of the element gradients around it
(`../mesh/entropy_gradient.py`) and the density gradient (`../simplex_noise/density_gradient_3d.npz`).

## The edge weights

The weight of an edge $\Delta x$ is its length on the manifold, in bits:

$$\Delta s^2 = \Delta x^{\mathsf T} g\, \Delta x = (\nabla h\cdot\Delta x)^2 + (\nabla\rho\cdot\Delta x)^2 + |\Delta x|^2$$

- entropy part: $\nabla h\cdot\Delta x = H_j - H_i$, exact on the edge (only the shape functions of its two end nodes
  remain); it is $d_0 H$, the exterior derivative of pydec;
- density part: $\nabla\rho\cdot\Delta x$ at the edge midpoint (centred difference of the continuous density);
- space part: $|\Delta x|^2$ = 1, 2 or 3 cells² (along an axis, a face diagonal, the main diagonal).

## Files

| File | What it does |
|---|---|
| `metric.py` | The metric at every node, with PyTorch. Check: symmetric and positive definite at every node. Writes `metric_3d.npz`: `grad_h`, `grad_rho` and `g`, of shape 15 × 15 × 15 × 3 × 3; `g[x, y, z]` is the matrix at the node $(x, y, z)$, its last two indices the row and the column. Runs with `/opt/venv`; calls `/usr/bin/python3` for FEniCS. |
| `edge_weights.py` | The weight of each of the 21,014 edges. Checks: 1. 21,014 edges; 2. the edge (3, 5, 5) → (4, 5, 5) of video 18: 15.2 bits; 3. every weight ≥ $\lvert\Delta x\rvert$. Writes `edge_weights_3d.npz`: `edges`, `dx`, `dh`, `drho`, `w`. Runs with `/opt/venv`; calls `/usr/bin/python3` for pydec. |
