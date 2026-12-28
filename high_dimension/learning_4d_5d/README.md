# The learning run in 4D and 5D

The learning is that of the 3D run: the script calls `forward_and_learn` of [`../../scripts/learning/learning_run.py`](../../scripts/learning/learning_run.py), with the same settings (15 nodes per axis, seed 42, Δt = 0.005, 400 passes).

The entropy part of an edge is $H_j - H_i$, as in 3D. It equals $\nabla h_K \cdot dx$, the gradient that GetFEM computes in [`../mesh/entropy_gradient_nd.py`](../mesh/entropy_gradient_nd.py).

`learning_run_nd.py D` is the learning run in dimension D: the density (`snoise4`, `snoise5`), the edges, the geodesic (SciPy) and the learning.

```bash
/opt/venv/bin/python learning_run_nd.py 4
/opt/venv/bin/python learning_run_nd.py 5
```

**Requires:** `quantiota/Arxiv` cloned beside `Riemannian-Neural-Fields`, as for the 3D run.
