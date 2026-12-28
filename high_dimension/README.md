# The RNF implementation in high dimension (4D to 7D)

The 3D implementation is in [`../scripts/`](../scripts/). This folder extends it to 4D, 5D, 6D and 7D. The learning is the same: every run calls `forward_and_learn` of [`../scripts/learning/learning_run.py`](../scripts/learning/learning_run.py).

| Folder | Step |
|---|---|
| `mesh/` | the scalar field and the entropy gradient, with GetFEM (FEniCS stops at 3D) |
| `learning_4d_5d/` | the learning run in 4D and 5D (Python) |
| `learning_6d/` | the learning run in 6D (Python and C) |
| `learning_7d/` | the learning run in 7D (Python and C) |

```bash
/opt/venv/bin/python mesh/entropy_gradient_nd.py 5       # the scalar field and its gradient in 5D, with the checks
```

## Environment

That of [`../scripts/README.md`](../scripts/README.md), and one more line in `docker/vscode/requirements.txt`:

```
# RNF: the scalar field and the entropy gradient in 4D to 7D
getfem==5.6
```

The 6D and 7D runs also need `gcc`: the command is in the README of each folder.
