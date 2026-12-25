# The learning run on the Riemannian Neural Field

**MNIST revisited:** one image, one learning.

`learning_run.py`. One image enters the field and goes through the architecture given by the
geodesic; the neurons of that architecture learn. The geodesic is recomputed from the entropy the
learning deposits, so the architecture is **discovered**, not given. One image per learning; ten digits (MNIST).

Run: `/opt/venv/bin/python learning_run.py` (digit 0) or `--all` (ten digits).

**Data:** needs `quantiota/Arxiv` cloned beside `Riemannian-Neural-Fields` (both under `project/`),
which provides the MNIST subset `Arxiv/data/mnist_subset_100_per_class.pt`.

---

## What the code does, part by part

### 1. The field — `load_field()`
Loads the 15×15×15 grid: 3,375 nodes `V`, 21,014 edges `E`, each edge's vector `dx`, the
density-gradient part `drho = ∇ρ·dx`, and the space part `space = |dx|²`. Each node's neuron
count `n_node` is the density `ρ` rounded (52–149). The entropy field `H` starts at 0 everywhere.

### 2. The edge weight (length in bits) — `edge_weight()`
Every edge has a length `Δs` with three gradient terms:
```
Δs² = (H_j − H_i)²  +  drho²  +  space
      entropy grad     density grad   space
```
Only *changes* across the edge enter — a node's `H` value never does, only its difference to
the neighbour. With `H = 0` the first length is pure geometry.

### 3. The geodesic — `geodesic()`
Dijkstra shortest path (in bits) from the **start** `(13,12,12)` (density maximum) to the
**end**: the candidate nodes are all with `n ≤ 60`, and the nearest in information distance is
chosen, fixing the endpoint on the first pass (`(8,8,6)`). Recomputed every pass from the
current `H`.

### 4. The neurons and the passing — `Field`, `forward_and_learn()`
- `Field` holds the weights `W` (one block per directed edge `(sender→receiver)`, shape
  `n_recv × n_send`), biases `b`, and each node's last decision `D_prev`. Weights are created
  lazily, seeded (seed 42, `0.01·N(0,1)`); `b = 0`.
- `forward_and_learn()` runs one pass through the architecture: at each node `z = WX + b`, `D = σ(z)`;
  the decision `D` is the input of the next node (the image is the input at the start). Where a
  node has a previous decision, `ΔD = D − D_prev`, and (Arxiv update):
  ```
  H[node] += −(1/ln2) z·ΔD                    accumulate the per-step entropy into the field
  grad     = −(1/ln2)(z⊙D' + ΔD)              D' = D(1−D)
  W       -= lr · grad ⊗ X_update             X_update = the sender's D_prev (image at the start)
  b       -= lr · grad
  ```

### 5. The run — `run()`
```
define the field (H = 0)
activate the first cell (the image through the start node: its D is kept; no entropy yet)
for K in 0 … K_PASSES-1:
    path ← geodesic under the current H
    forward_and_learn along the path  (accumulate H, update W, b;
                                        a node new to the architecture only records its first decision)
```
Two rules make the architecture discovery work:
- **Nothing is reinitialized on a re-route.** Every node keeps its neurons — its weights `W`,
  bias `b` and last decision `D_prev`; a weight block is created the first time its edge is used
  and kept afterward. The field is built continually, never reset.
- **The field accumulates and persists.** `H[node] += …` each pass; a node the architecture
  leaves keeps its `H`. The accumulated field is what re-routes the geodesic and holds the discovered
  architecture in place.

`K*` is the first pass whose architecture is the same as at the pass before (`geodesic settled from K=…`).

## What it produces (digit 0)
From the start `(13,12,12)` to the end `(8,8,6)`, the architecture changes 6 times; the last one,
**11 nodes**, is reached at `K=75` and is unchanged from `K*=76` to `K=399` (table row 75–399); the length of its geodesic
converges to **129.5 bits** at `K=399` (the node count goes 18 → 11 as the learning concentrates the architecture).

## Settings
seed 42 · `W = 0.01·N(0,1)` · `b = 0` (from quantiota/Arxiv) · learning rate = time step `Δt = 0.005` · 400 passes.

## Figures (functions in the file)
- `table(digit)` — the distinct architectures discovered, with pass range, nodes and the length of their geodesic
  at the last pass of the range (`learning_table_digit0.png`).
- `length_per_pass.py` (separate script) — the length of the geodesic at each of the 400 passes, each range of passes
  in its colour, a dashed line at each re-route (`learning_length_digit0.png`).
- `animate_paths(digit)` — one animation per architecture: the entropy per node (columns) over the
  passes it is held.
