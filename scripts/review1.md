# RNF — Pre-beta code review

**Recommendation: hold the beta release until the reproducibility and reporting issues are corrected.** The numerical foundation passed my independent checks.

I cloned [Riemannian-Neural-Fields](https://github.com/quantiota/Riemannian-Neural-Fields/tree/bd001f7a714e80294c3aa2201c804c4c215ed277/scripts) at commit `bd001f7` and reviewed all 17 Python scripts, covering 2,063 lines of code.

## 1. Numerical validation

| Component | Result |
|---|---|
| Python compilation | ✅ 17/17 |
| 3D, 4D and 5D density | ✅ Passed |
| Density gradients | ✅ Passed |
| PyDEC simplicial meshes | ✅ Passed |
| Entropy gradient, independent calculation | ✅ Exact match |
| Riemannian metric | ✅ Exact match |
| All 21,014 edge weights | ✅ Exact match |
| Dijkstra shortest path | ✅ Passed |
| MNIST learning, ten digits | ✅ Executed |
| Extended learning, 1,000 passes | ✅ Stable paths |
| Native FEniCS execution | ⚠️ Unverified |

The independently reconstructed metric is positive definite at every node, with a minimum eigenvalue of approximately **1.000000**.

The original shortest path is reproduced exactly, with **14 nodes and 87.2 bits**.

## 2. Learning experiment

I reproduced the documented digit 0 result and extended every digit from 200 to 1,000 passes.

| Digit | Final nodes | Re-routes | Reported K* | Bits at 200 | Bits at 1,000 |
|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 8 | 44 | 134.4 | 134.1 |
| 1 | 11 | 16 | 106 | 314.9 | 315.3 |
| 2 | 11 | 8 | 44 | 133.6 | 133.3 |
| 3 | 11 | 6 | 40 | 139.4 | 138.5 |
| 4 | 11 | 10 | 68 | 168.0 | 167.3 |
| 5 | 19 | 3 | 23 | 140.2 | 139.2 |
| 6 | 11 | 8 | 44 | 132.7 | 132.5 |
| 7 | 11 | 9 | 45 | 131.5 | 131.4 |
| 8 | 11 | 8 | 44 | 132.1 | 132.0 |
| 9 | 11 | 6 | 43 | 132.0 | 131.6 |

**None of the ten geodesics changed between passes 200 and 1,000.**

This is an encouraging experimental result for architecture stabilization.

## 3. Important scientific finding

I compared the complete sequences of node coordinates, beyond simply comparing path lengths.

The ten images produce **three distinct final architectures**.

| Architecture | Digits sharing exactly the same path |
|---|---|
| A | 0, 2, 3, 6, 7, 8, 9 |
| B | 1, 4 |
| C | 5 |

Even more interestingly, digits **0, 2, 6 and 8 follow exactly the same sequence of geodesics throughout all 200 passes**, while accumulating different entropy values.

This deserves investigation before making claims about architecture specificity.

The experiment distinguishes three quantities:

- The discovered architecture.
- The accumulated entropy field.
- The information length of the geodesic.

Different images can share the same architecture while producing different entropy fields. This is compatible with architecture discovery, but the current experiment cannot establish a unique architectural signature for each digit.

## 4. Issues to correct before beta

### 🔴 Critical — Missing dataset dependency

[learning_run.py, line 135](https://github.com/quantiota/Riemannian-Neural-Fields/blob/bd001f7a714e80294c3aa2201c804c4c215ed277/scripts/learning/learning_run.py#L135)

The script requires a sibling repository containing:

```text
Arxiv/data/mnist_subset_100_per_class.pt
```

A user cloning RNF alone cannot execute the learning experiment.

I retrieved the second repository to complete the tests.

**Correction:** document the dependency or distribute the dataset through a reproducible installation procedure.

### 🔴 Critical — Premature convergence declaration

[learning_run.py, lines 167–180](https://github.com/quantiota/Riemannian-Neural-Fields/blob/bd001f7a714e80294c3aa2201c804c4c215ed277/scripts/learning/learning_run.py#L167-L180)

Two consecutive identical paths are sufficient to declare settlement.

I reproduced a counterexample by running digit 0 for six passes.

The program reports:

```text
geodesic settled from K=1
```

Yet the next pass changes the architecture.

Furthermore, the entropy continues evolving after the architecture stabilizes.

**Correction:** distinguish architectural stabilization from entropy convergence and explicitly define the observation window for K*.

### 🔴 Critical — Final metric and reported geodesic are temporally inconsistent

[learning_run.py, lines 160–185](https://github.com/quantiota/Riemannian-Neural-Fields/blob/bd001f7a714e80294c3aa2201c804c4c215ed277/scripts/learning/learning_run.py#L160-L185)

The algorithm calculates the geodesic before updating the entropy field. It then returns that geodesic with the updated field.

My six-pass experiment demonstrates the consequence.

| Quantity | Length |
|---|---:|
| Reported geodesic before update | 82.75 bits |
| Same path evaluated in the updated field | 85.14 bits |
| Actual shortest path in the updated field | 84.40 bits |

At 200 passes, all ten final paths remained minimal when independently recomputed. Nevertheless, the implementation does not guarantee this property.

**Correction:** recompute Dijkstra once after the final entropy update and verify minimality against the final field.

### 🔴 Critical — Unsafe animation cleanup

Both rotation scripts delete every file in their working frame directories.

- [gradient_rotation.py](https://github.com/quantiota/Riemannian-Neural-Fields/blob/bd001f7a714e80294c3aa2201c804c4c215ed277/scripts/mesh/gradient_rotation.py#L60)
- [support_rotation.py](https://github.com/quantiota/Riemannian-Neural-Fields/blob/bd001f7a714e80294c3aa2201c804c4c215ed277/scripts/mesh/support_rotation.py#L74)

Existing unrelated files in those directories could be deleted.

**Correction:** use `tempfile.TemporaryDirectory()`.

## 5. Other confirmed defects

| Priority | Issue | Location |
|---|---|---|
| High | Plotting crashes at pass 101 because the grid accommodates only 100 passes | `learning_run.py:192` |
| High | 3D and 4D density visualizations fail when launched from their own directory | `3D_density.py:9`, `4D_density.py:9` |
| High | Failed numerical checks print `FAILED` without returning a failing process exit code | Multiple scripts |
| Medium | Nine consecutive path intervals are described as nine distinct geodesics, although digit 0 has eight unique paths | `learning_run.py:489` |
| Medium | Heatmap X and Y labels are reversed relative to the tensor indexing | All three density visualization scripts |
| Medium | Several visualization functions assume fixed pass ranges | `learning_run.py` |
| Medium | Dependency versions differ between the standalone requirements and AI Agent Lab documentation | `simplex_noise/requirements.txt` |
| Medium | Main scripts documentation is completely empty | `scripts/README.md` |

## 6. What I would preserve

The following implementation choices are internally consistent with the documented RNF algorithm.

- Persistent entropy across re-routes.
- Persistent neuronal biases and decisions.
- Direction-specific weight matrices created on demand.
- Fixed neuron density throughout learning.
- Exact entropy differences along edges.
- Density gradients evaluated at edge midpoints.
- Deterministic initialization.
- Recalculation of the geodesic at every learning pass.

I found no numerical reason to change the metric or the fundamental learning equation during this review.

## 7. Beta readiness

| Area | Assessment |
|---|---|
| Mathematical implementation | 🟢 Good |
| Numerical reproducibility | 🟢 Good |
| Architecture stabilization | 🟢 Observed |
| Scientific interpretation | 🟠 Requires clarification |
| Installation reproducibility | 🔴 Requires correction |
| Visualization reliability | 🔴 Requires correction |
| Automated testing | 🔴 Requires improvement |
| Documentation | 🟠 Incomplete |

**My conclusion:** the computational core is sufficiently mature for a research beta once the identified defects are addressed.

The strongest result of this audit is the persistence of the discovered architectures over 1,000 passes, alongside the continued evolution of their entropy fields.

I tested with CPU PyTorch 2.16, the project's Simplex noise fork and PyDEC. Native legacy FEniCS was unavailable, so I independently verified its stored gradient results using the analytical tetrahedral calculation.

The original repository remains unchanged. No commits or pushes were made.