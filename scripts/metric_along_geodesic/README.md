# The metric along the geodesic

**The learning run, read through the metric.** The curvature of the manifold depends only on the metric, so the
metric along the geodesic is studied first, pass by pass, on the learning run of `scripts/learning` (digit 0,
image 1).

Run (in `/opt/venv`, after `scripts/learning` runs; each script reruns the learning of digit 0):

```
/opt/venv/bin/python metric_along_geodesic.py                               # the 3 figures of the 8 geodesics
/opt/venv/bin/python metric_one_architecture.py 4                           # every pass of architecture 4
/opt/venv/bin/python metric_one_architecture.py 3 44 51                     # passes 44-51 of architecture 3
/opt/venv/bin/python metric_one_architecture.py 7 pages                     # every pass of architecture 7, pages of 8, in metric_architecture7_K75-399/
```

---

## The quantity

On each edge of the geodesic of pass $K$, the metric along the edge is known from the edge weight. With
$\hat e = dx/|dx|$ the Euclidean unit vector of the edge:

$$g(\hat e,\hat e) = \frac{\Delta s^2}{|dx|^2} = 1 + \frac{(H_j - H_i)^2}{|dx|^2} + \frac{(\nabla\rho\cdot dx)^2}{|dx|^2}$$

space, entropy part, density part. $\hat e$ is not normalized in $g$: a unit tangent $T$ normalized in $g$ has
$g(T,T) = 1$. $g(\hat e,\hat e)$ is the stretch the metric gives a unit Euclidean step along the edge.

- **The field of pass $K$:** the geodesic of pass $K$ is chosen under the entropy field before the update of that
  pass, `H_hist[K-1]` (0 at $K = 0$), the field whose edge weights Dijkstra used.
- **The x-axis:** the length along the geodesic, in bits. Each edge spans its own
  $\Delta s = |dx|\sqrt{g(\hat e,\hat e)}$, so a stretched edge is also wide.
- **Check:** the summed $\Delta s$ equal the lengths of the learning run at every pass (difference 0.0 bits).

## The figures

| File | What it shows |
|---|---|
| `metric_along_geodesic_digit0.png` | 8 passes ($K = 0$, the six re-routes, $K = 399$), the three parts stacked, log scale |
| `metric_along_geodesic_total_digit0.png` | the same 8 passes, one row each on the same length axis. Under each row, its nodes in 3D space |
| `metric_along_geodesic_parts_digit0.png` | the same 8 rows, the density part and the entropy part coloured |
| `metric_architecture{N}_K{a}-{b}_digit0.png` | one row per pass of architecture $N$: 1 ($K$ = 0–6), 2 (7–11), 3 (12–58, six pages of 8 passes), 4 (59–62), 5 (63–64), 6 (65–74) |
| `metric_architecture7_K75-399/` | every pass of architecture 7, 41 pages of 8 passes (`…_K075-082_digit0.png` to `…_K395-399_digit0.png`) |

Each row has its own vertical scale (0 and its maximum). Its label gives the pass, the nodes, the length and the
entropy share (entropy part as a share of density part + entropy part).

## The entropy front

The entropy fills the nodes from the start node outward. The start node fills first and levels off near
−154 bits; each node further along starts later. At $K = 399$:

| node | (13,12,12) | (13,13,13) | (12,13,13) | (11,13,12) | (10,11,9) | (10,11,8) |
|---|---|---|---|---|---|---|
| $H$ (bits) | −154.5 | −138.7 | −130.4 | −129.2 | −106.2 | −89.9 |

A node deposits entropy only while its decisions change ($dD \neq 0$), and the decisions of a node change only while
the node before it is still learning. The metric sees only differences between neighbouring nodes, so the most
stretched edge marks where the front is, not where the most entropy is.

| Architecture | Passes | What the metric shows |
|---|---|---|
| 1 | 0–6 | density only; entropy share 0 → 0.3%; length 81.8 → 82.3 bits |
| 2 | 7–11 | entropy on the first edge only, (13,12,12) → (12,12,11); share 0.4 → 7.2%; length 82.8 → 88.2 bits |
| 3 | 12–58 | the front at the start node: first edge (13,12,12) → (13,13,13) up to 6,229 ($K = 34$); share 15 → 93%; then the front crosses (13,13,13) and the second edge takes over |
| 4–6 | 59–74 | the front on (13,13,13) → (12,13,13), falling from 4,271 to 2,036; share 92 → 83%; length 200.0 → 188.4 bits |
| 7 | 75–399 | the stretch leaves that edge (1,906 at $K = 75$, under 200 at $K = 399$); the front crosses the last nodes ($K$ ≈ 100–250); then the density is about half of each edge again; 129.5 bits |

## Architecture 3

| Observable | Pass |
|---|---|
| maximum on the first edge (6,229) | 34 |
| maximum length (202.3 bits) | 52 |
| maximum on the second edge (4,353) | 57 |
| architecture change | 59 |

**Same length, different geometry.** At $K = 48$ and $K = 56$ the architecture is the same, the length is the same
(201.6 bits) and the entropy share almost the same (92.1%, 92.3%), but the stretch has moved:

| $K$ | first edge | second edge |
|---|---|---|
| 48 | 3,175 | 2,749 |
| 56 | 1,590 | 4,335 |

Neither the length nor the entropy share separates the two passes. The metric profile does. Different metric profiles do not by themselves imply different curvatures. Whether the
curvature separates $K = 48$ from $K = 56$ is a question for the curvature computation.

## Architecture 7

The front reaches the end nodes. Entropy at the nodes (bits):

| $K$ | (13,12,12) … (10,11,8) | (9,10,7) | (9,9,7) | (8,8,6) |
|---|---|---|---|---|
| 100 | −150.2 … −52.0 | −0.3 | −0.8 | −4.8 |
| 150 | −152.3 … −81.0 | −26.8 | −2.5 | −23.1 |
| 200 | −153.3 … −86.5 | −54.9 | −29.0 | −47.8 |
| 250 | −153.8 … −88.2 | −60.7 | −51.8 | −55.3 |

| $K$ | length (bits) | largest $g(\hat e,\hat e)$ | edge |
|---|---|---|---|
| 75 | 187.6 | 1,906 | (13,13,13) → (12,13,13) |
| 100 | 179.8 | 1,098 | (10,11,8) → (9,10,7) |
| 125 | 185.4 | 1,745 | (10,11,8) → (9,10,7) |
| 150 | 196.5 | 1,185 | (10,11,8) → (9,10,7) |
| 200 | 173.4 | 676 | (9,10,7) → (9,9,7) |
| 250 – 399 | 137.8 → 129.5 | 470 | (10,11,9) → (10,11,8), (10,11,8) → (9,10,7) |

**A second rise of the length** (the length at each pass: `../learning/learning_length_digit0.png`). The length
falls to 179.6 bits at $K = 95$, rises again to 199.2 bits at
$K = 163$ while the front crosses the last three nodes, then settles to 129.5 bits. Around $K$ = 155–162 the stretch
passes from (10,11,8) → (9,10,7) to (9,10,7) → (9,9,7): the front crossing (9,10,7), as it crossed (13,13,13) in
architecture 3 at $K$ ≈ 49. From $K$ ≈ 250 the profile hardly changes and the entropy share falls to 56%: the entropy
is nearly level between neighbouring nodes, and the density shows through.
