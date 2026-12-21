# The RNF implementation scripts

The numerical pipeline of the Riemannian Neural Field (Paper III), one folder per step. Each stage
writes its result (an `.npz`) that the next stage reads; the learning run reads the saved geometry.

| Folder | Step |
|---|---|
| `simplex_noise/` | the neuron density ρ(r) at every node and its gradient ∇ρ |
| `mesh/` | the simplicial mesh (pydec), the scalar field and the entropy gradient (FEniCS) |
| `metric/` | the Riemannian metric at each node and the length Δs of every edge, in bits |
| `path/` | the geodesic: Dijkstra on the edge weights |
| `learning/` | the learning run — the entropy field builds the metric, the geodesic re-routes, and the architecture is discovered |

## Environment

The scripts run in the **AI Agent Lab** (its code-server container), with two Pythons:

- **system Python** (`/usr/bin/python3`) — `FEniCS` + `pydec` (legacy FEniCS, dolfin 2019.2, runs only there): the `mesh/` scripts.
- **`/opt/venv`** — `noise`, PyTorch, NumPy, SciPy, matplotlib: `simplex_noise/`, `metric/`, `path/`, `learning/` (`metric/` also calls the system Python for pydec).

The Dockerfile and `requirements.txt` additions the lab needs (`fenics`, `pydec`, the `noise` fork) are
in the top [`README.md`](../README.md) (§ Environment) and in [`mesh/NOTE-python-environment.md`](mesh/NOTE-python-environment.md).
The learning run also needs `quantiota/Arxiv` cloned beside this repo for the MNIST subset (see
[`learning/README.md`](learning/README.md)).
