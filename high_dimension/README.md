# The RNF implementation in high dimension (4D to 7D)

The 3D implementation is in [`../scripts/`](../scripts/). This folder extends it to 4D, 5D, 6D and 7D. The learning is the same: every run calls `forward_and_learn` of [`../scripts/learning/learning_run.py`](../scripts/learning/learning_run.py).

| Folder | Step |
|---|---|
| `mesh/` | the scalar field and the entropy gradient, with GetFEM (FEniCS stops at 3D) |
| `learning_4d_5d/` | the learning run in 4D and 5D (Python) |
| `learning_6d/` | the learning run in 6D (Python and C) |
| `learning_7d/` | the learning run in 7D (Python and C) |

```bash
/opt/venv/bin/python mesh/entropy_gradient_nd.py 5       # the scalar field and its gradient in 5D, with the checks
```

## The output

Each learning run prints the field, then the geodesic each time the architecture changes (its nodes and its length in bits), and saves `learning_{D}d_digit0.npz` beside the script. For each of the 400 passes, the file holds the nodes of the architecture, the length of the geodesic, and the density and entropy parts of the metric on each edge.

Two images are drawn from this file, after the run: the table of the architectures (their passes, their nodes, the length of the geodesic), and the length of the geodesic at each pass, one colour per architecture.

```bash
/opt/venv/bin/python architecture_table_nd.py 7   # -> learning_7d/learning_table_7d_digit0.png
/opt/venv/bin/python length_per_pass_nd.py 7      # -> learning_7d/learning_length_7d_digit0.png
```

## The entropy gradient in the learning run

The learning scripts use the entropy difference $H_j - H_i$ between two neighbouring nodes, as in 3D. The entropy field is linear on each simplex, so this difference is exactly the entropy gradient along the edge:

$$\nabla h_K \cdot dx = H_j - H_i$$

The gradient $\nabla h_K$ itself is computed with GetFEM in `mesh/entropy_gradient_nd.py`, on an example: the entropy at one node, 0 elsewhere. The learning scripts do not call it.

The script checks the equality on every edge of the simplices that contain the node, with a random entropy between −160 and 0 bits at each of their corners:

| | Simplices | Largest difference between $\nabla h_K \cdot dx$ and $H_j - H_i$ |
|---|---|---|
| 4D | 120 | 3·10⁻¹⁴ bits |
| 5D | 720 | 3·10⁻¹⁴ bits |
| 6D | 5,040 | 6·10⁻¹⁴ bits |
| 7D | 40,320 | 9·10⁻¹⁴ bits |

The difference is only the rounding of the computer.

## Environment

That of [`../scripts/README.md`](../scripts/README.md), and one more line in `docker/vscode/requirements.txt`:

```
# RNF: the scalar field and the entropy gradient in 4D to 7D
getfem==5.6
```

The 6D and 7D runs also need `gcc`: the command is in the README of each folder.

**Hardware used:** an Ubuntu workstation with 44 vCPU and 64 GB of memory.
