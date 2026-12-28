# The learning run in 6D

The learning is that of the 3D run: the script calls `forward_and_learn` of [`../../scripts/learning/learning_run.py`](../../scripts/learning/learning_run.py), with the same settings (15 nodes per axis, seed 42, Δt = 0.005, 400 passes).

The entropy part of an edge is $H_j - H_i$, as in 3D. It equals $\nabla h_K \cdot dx$, the gradient that GetFEM computes in [`../mesh/entropy_gradient_nd.py`](../mesh/entropy_gradient_nd.py).

The density and the geodesic are computed in C (`field.c`): the edges are too many for the graph of SciPy. The 6D simplex noise follows the construction of `snoise5`, with one more coordinate.

```bash
gcc -O3 -march=native -fopenmp -shared -fPIC field.c -o libfield.so -lm
/opt/venv/bin/python learning_run_6d.py 6
```

**Requires:** `quantiota/Arxiv` cloned beside `Riemannian-Neural-Fields`, as for the 3D run.
