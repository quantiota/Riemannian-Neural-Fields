I'll take a fresh clone and go through every script in `scripts/`: read it, run it where the environment allows, and compare its output with its README and its stored data files.

I re-cloned the repo (commit `bd001f7`, 21 December) and ran every script in `scripts/`. The numerics are sound and reproducible, but four things will stop another user from running it, and one numerical effect in the learning deserves a decision before release.

I rebuilt your two-Python layout to run it: a system Python with legacy FEniCS and pydec, and a second one with torch and the noise fork.

## What passes

| Folder | Result |
|---|---|
| `mesh/` | All checks pass in 3D, 4D and 5D, with the counts in the README; both rotation videos render |
| `simplex_noise/` | Gradient checks pass in 3D, 4D and 5D; the three `.npz` files regenerate bit for bit |
| `metric/` | `metric_3d.npz` and `edge_weights_3d.npz` regenerate bit for bit; all checks pass |
| `path/` | 14 nodes, 87.2 bits, as documented; the `.npz` regenerates bit for bit |
| `learning/` | Digit 0 matches the README (8 re-routes, 11 nodes from K=44, 134.4 bits); `--all` runs; all ten digits settle and stay settled to 1,000 passes |

## Blocking for other users

1. **Hard-coded path.** `3D_density.py` and `4D_density.py` (line 9) create `/home/coder/density_xd_results` on import. `density_gradient.py` imports them, so it fails with `PermissionError` for an ordinary user. They also save figures to a relative folder, so they only run from `scripts/`.
2. **`requirements.txt` cannot be installed.** `torch==1.13.1` does not exist for Python 3.12 or 3.13, and it contradicts the environment note (torch 2.11). `scipy`, needed by `path/` and `learning/`, is missing.
3. **Undocumented data dependency.** `learning_run.py` needs `quantiota/Arxiv` checked out beside the repo for the MNIST subset; the README does not say so.
4. **`passes_figure` crashes.** It uses a 10 × 10 grid with 200 passes.

## Numerical point in the learning

When a re-route gives a node a new sender, the jump in its decisions is counted as entropy, although nothing was learned.

- **Digit 0:** negligible, −4 bits of −1,226.
- **Digit 1:** −364 bits of −1,858, with −148.7 and −121.4 bits deposited in single passes. Its end node finishes at −3.74 bits per neuron and its geodesic at 314.9 bits, against 131 to 140 for most digits.

Keeping the previous decisions per incoming edge removes the effect: digit 1 ends at 154.5 bits with every node between −1.0 and −1.3 bits per neuron. Weights, biases and entropy stay persistent in that variant.

Two other observations: at pass 199 the entropy is still moving by 0.15 to 0.32 bits per pass, and seven of the ten digits end on the same path.

## Documentation

- **Section numbers:** `mesh/`, `metric/`, `path/` and `simplex_noise/` cite 6.4.x, 7.1, 7.7 and 3.2; the PDF in the repo has these as 7.4.x, 8.1, 8.7 and 4.2. `learning_run.py` cites 8.6, which matches.
- **Missing references:** `learning_run.py` cites `notes/dirac-notation`, "Part IV, Chapter 8" and the video *The Learning on the Field*; none is in the repo.
- **Gaps:** `scripts/README.md` is empty, `path/` has no README, and the main README's contents list omits `scripts/learning/`.
- **Direction:** `path/` goes from a seed at (7,7,7) to the density maximum; the learning and the paper start at the density maximum.
- **Density note:** `neuron_density.pdf` gives 59–138 neurons and multi-octave noise; the scripts give 52–149 with one octave.

## Minor

- `5D_density.py` prints the wrong folder name (`density_3d_results`).
- `scalar_field.py` prints a wrong min and max for a negative entropy value.
- Ten plotting functions in `learning_run.py` have no command-line access; the README lists two.
- `.gitignore` does not exclude `__pycache__`.
- Pass 0 is tagged "(re-routed)".

I changed nothing upstream. I can prepare patches for the four blockers and the documentation items, and a version of the per-edge variant for you to judge.