# Why Simplex Noise for Neuron Density Fields

## Overview

The Riemannian SKA Neural Fields framework requires spatially coherent density fields ρ(r) in arbitrary dimensions. Simplex noise is the only known practical procedural noise function that enables this.

## The Problem

Building a density substrate that:
- Has smooth gradients ∇ρ for metric tensor construction
- Shows no directional artifacts
- Scales computationally to higher dimensions
- Maintains spatial coherence in 4D and 5D

## Why Simplex Noise?

Ken Perlin invented Simplex noise specifically because **Perlin noise fails in high dimensions**.

| Property | Perlin Noise | Simplex Noise |
|----------|--------------|---------------|
| Grid structure | Hypercube | Simplex |
| Complexity | O(2ⁿ) | O(n²) |
| Directional artifacts | Yes (worsens with D) | No |
| Gradient continuity | Degrades | Preserved |

## Simplex Geometry

| Dimension | Simplex | Vertices |
|-----------|---------|----------|
| 2D | Triangle | 3 |
| 3D | Tetrahedron | 4 |
| 4D | 5-cell (pentachoron) | 5 |
| 5D | 5-simplex | 6 |
| nD | n-simplex | n+1 |

Vertices grow **linearly** with dimension (n+1).

Hypercube vertices grow **exponentially** (2ⁿ).

## Alternatives Considered

| Alternative | Why It Fails |
|-------------|--------------|
| Perlin noise | Exponential cost, artifacts above 3D |
| Random field | No spatial coherence → meaningless ∇ρ |
| Gaussian random field | No bounded, artifact-free gradient control |
| Uniform density | No structure to drive geodesics |

## Implications for RNF

The density field ρ(r) must provide:
- Smooth gradients ∇ρ for metric tensor g_ij
- Artifact-free structure for geodesic computation
- Dimensional scalability for 4D/5D experiments
- Biological plausibility (30,000–180,000 neurons/mm³)

**Only Simplex noise satisfies all requirements.**

## Result

Coherent density fields in 3D, 4D, and 5D — while most high-dimensional constructs collapse.

This is not a trivial choice. It **enables** the framework's dimensional generality.

## Dependency: the simplex-noise fork

The density scripts need the **simplex-noise fork** `quantiota/noise@simplex5d` (it adds `snoise4`
and `snoise5` to the standard `noise` package). The AI Agent Lab installs it into `/opt/venv` from
the **vscode image requirements** (`docker/vscode/requirements.txt`). Make sure that file contains:

    noise @ git+https://github.com/quantiota/noise.git@simplex5d

so the fork is rebuilt into `/opt/venv` every time the stack is recreated. If
`from noise import snoise3` fails, this line is missing from the vscode requirements — **add it
there** (a one-off `pip install` would be lost on the next rebuild). Everything else — torch,
numpy, scipy, matplotlib — comes from the same image.

## The Scripts

| File | Provides |
|------|----------|
| `3D_density.py`, `4D_density.py`, `5D_density.py` | The neuron density at the nodes: 15 nodes per axis, neurons per cell, with figures in `density_xd_results/` |
| `3D_density_continuous.py`, `4D_density_continuous.py`, `5D_density_continuous.py` | The same density at any point r (in mm): `continuous_density(x, y, z, ...)` |
| `density_gradient.py` | The density gradient ∇ρ at every node, in 3D, 4D or 5D |

All densities: n(r) = base · (1 + 0.5 · snoise(r)) · s^D neurons per cell, s = 0.1 mm, 1 octave (finest structure about 1 mm, 9.3 cells: the mesh resolves it), persistence 0.5, lacunarity 2.

## The Density Gradient

The derivative of the continuous density, a centred difference with a step δ = 1 cell, the neighbouring nodes:

(∇ρ)_i = [ n(r + δ e_i) − n(r − δ e_i) ] / 2δ

e_i is the unit vector along the axis i. At the border nodes, the continuous density one cell outside the cube keeps the difference centred. Smaller steps give the same derivative and add spikes at the small jumps of the `noise` library. Positions and the step are in cells (node spacings, 1.5/14 mm), so ∇ρ is in neurons per cell, per cell.

    python density_gradient.py 3    # density_gradient_3d.npz (n, grad): a few seconds
    python density_gradient.py 4    # density_gradient_4d.npz: about 10 seconds
    python density_gradient.py 5    # density_gradient_5d.npz: about 2 minutes

Checks printed by the script:

| | 3D | 4D | 5D |
|---|---|---|---|
| 1. the continuous density at the nodes = the node script | 2.0e-5 | 1.7e-5 | 1.6e-5 |
| 2. at the interior nodes, the gradient = `np.gradient` of the node values (method A) | 1.0e-5 | 1.2e-5 | 1.2e-5 |

Differences in neurons per cell (1) and neurons per cell, per cell (2): float32 rounding of the node scripts.

The choice of the step and of the number of octaves is explained in the video *The Density Gradient*:
https://quantiota.github.io/Riemannian-Neural-Fields/rnf_manim/RNFDensityGradient_with_music.mp4

## Reference

Perlin, K. (2002). "Improving Noise." SIGGRAPH 2002.