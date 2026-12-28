# The learning run in 7D

The learning is that of the 3D run: the script calls `forward_and_learn` of [`../../scripts/learning/learning_run.py`](../../scripts/learning/learning_run.py), with the same settings (15 nodes per axis, seed 42, Δt = 0.005, 400 passes).

The entropy part of an edge is $H_j - H_i$, as in 3D. It equals $\nabla h_K \cdot dx$, the gradient that GetFEM computes in [`../mesh/entropy_gradient_nd.py`](../mesh/entropy_gradient_nd.py).

The density and the geodesic are computed in C (`field_nd.c`). The exact lengths of the 17 billion edges do not fit in memory: one byte per edge gives a lower bound of its length, and the exact lengths are computed at the nodes the search reaches, so the geodesic is exact. The 7D simplex noise follows the construction of `snoise5`, with two more coordinates.

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp -DDIM=7 -shared -fPIC field_nd.c -o libfield_7.so -lm
/opt/venv/bin/python learning_run_7d.py 7          # about 30 GB of memory
```

**Requires:** `quantiota/Arxiv` cloned beside `Riemannian-Neural-Fields`, as for the 3D run.
