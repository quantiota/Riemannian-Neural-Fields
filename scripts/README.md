# The RNF implementation scripts

The numerical pipeline of the Riemannian Neural Field (Paper III), one folder per step. Each stage
writes its result (an `.npz`) that the next stage reads; the learning run reads the saved geometry.

| Folder | Step |
|---|---|
| `simplex_noise/` | the neuron density ρ(r) over the whole field and its gradient ∇ρ |
| `mesh/` | the simplicial mesh (pydec), the scalar field and the entropy gradient (FEniCS) |
| `metric/` | the Riemannian metric at each node and the length Δs of every edge, in bits |
| `path/` | the geodesic: Dijkstra on the edge weights |
| `learning/` | the learning run — the entropy field builds the metric, the geodesic re-routes, and the architecture is discovered |
| `metric_along_geodesic/` | the metric along the geodesic at every pass of the learning run: its space, density and entropy parts |

## Environment — the AI Agent Lab

The scripts run in the AI Agent Lab (code-server container), with two Pythons: the **system Python**
(`/usr/bin/python3`) for `FEniCS` + `pydec` (the `mesh/` scripts), and **`/opt/venv`** for `noise`,
PyTorch, NumPy, SciPy and matplotlib (`simplex_noise/`, `metric/`, `path/`, `learning/`, `metric_along_geodesic/`; `metric/`
also calls the system Python for pydec).

**What you must do** — a freshly recreated lab stack does **not** yet carry the RNF additions (see the top [`README.md`](../README.md) § Environment). Add to `docker/vscode/Dockerfile`, before the Python virtual environment:

```dockerfile
# Install FEniCS
RUN apt-get update && apt-get install -y fenics \
    && rm -rf /var/lib/apt/lists/*

# RNF: the original pydec, for the system Python (legacy FEniCS runs only there, not in /opt/venv)
RUN /usr/bin/pip3 install --break-system-packages git+https://github.com/hirani/pydec
```

and to `docker/vscode/requirements.txt` (`torch`, `numpy` and `scipy` are already there):

```
# RNF: Simplex noise with the 5D extension (snoise5)
noise @ git+https://github.com/quantiota/noise.git@simplex5d
```
