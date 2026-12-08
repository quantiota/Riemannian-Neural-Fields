"""
The Riemannian metric at every node of the 3D mesh (Paper III, 7.1, Eq. 19), computed with PyTorch:

    g_ij = alpha (grad h)_i (grad h)_j + beta (grad rho)_i (grad rho)_j + gamma delta_ij        alpha = beta = gamma = 1

    grad h    the entropy gradient g_n at every node: ../mesh/entropy_gradient.py (FEniCS, legacy dolfin: run with the
              system Python), for the field of ../mesh/scalar_field.py: H = 1 at the node (7, 7, 7), 0 elsewhere
    grad rho  the density gradient at every node: ../simplex_noise/density_gradient_3d.npz (density_gradient.py 3)

Check: the metric is symmetric and positive definite at every node.

    python metric.py        ->  metric_3d.npz (grad_h, grad_rho, g: 15 x 15 x 15 x 3 x 3)

Runs with /opt/venv (torch); calls /usr/bin/python3 for FEniCS.
"""
import os, subprocess, tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MESH = os.path.join(HERE, "..", "mesh")
DENSITY = os.path.join(HERE, "..", "simplex_noise", "density_gradient_3d.npz")
ALPHA, BETA, GAMMA = 1.0, 1.0, 1.0
NODE, VALUE = (7, 7, 7), 1.0


def entropy_gradient(node=NODE, value=VALUE):
    """g_n at every node, as a 15 x 15 x 15 x 3 array: element_gradients and nodal_gradients of entropy_gradient.py."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "grad_h.npy")
        code = f"""
import sys, numpy as np
sys.path.insert(0, {MESH!r})
from scalar_field import SHAPE, make_field
from entropy_gradient import element_gradients, nodal_gradients
h, mesh, V, S, n0 = make_field({node!r}, {value!r})
grad_K, vol_K = element_gradients(h, mesh)
g = nodal_gradients(grad_K, vol_K, mesh.cells().astype(np.int64), len(V))
out = np.zeros(tuple(SHAPE) + (3,)); out[tuple(V.astype(int).T)] = g
np.save({out!r}, out)
"""
        subprocess.run(["/usr/bin/python3", "-c", code], check=True, capture_output=True)
        return np.load(out)


def metric(grad_h, grad_rho, alpha=ALPHA, beta=BETA, gamma=GAMMA):
    """g_ij = alpha (grad h)_i (grad h)_j + beta (grad rho)_i (grad rho)_j + gamma delta_ij, at every node."""
    gh, gr = torch.as_tensor(grad_h), torch.as_tensor(grad_rho)
    return (alpha * torch.einsum("...i,...j->...ij", gh, gh) + beta * torch.einsum("...i,...j->...ij", gr, gr)
            + gamma * torch.eye(gh.shape[-1], dtype=gh.dtype))


if __name__ == "__main__":
    grad_h = entropy_gradient()
    grad_rho = np.load(DENSITY)["grad"]
    g = metric(grad_h, grad_rho)
    print(f"3D: {g.shape[0] ** 3} nodes; grad h: H = {VALUE:g} at the node {NODE}, 0 elsewhere; "
          f"alpha = {ALPHA:g}, beta = {BETA:g}, gamma = {GAMMA:g}")

    # check: symmetric and positive definite at every node
    sym = (g - g.transpose(-1, -2)).abs().max().item()
    lam = torch.linalg.eigvalsh(g)
    ok = sym == 0 and lam.min().item() > 0
    print(f"symmetric: max |g_ij - g_ji| = {sym:.1e};  positive definite: smallest eigenvalue {lam.min().item():.6f}")

    out = os.path.join(HERE, "metric_3d.npz")
    np.savez(out, grad_h=grad_h, grad_rho=grad_rho, g=g.numpy(), alpha=ALPHA, beta=BETA, gamma=GAMMA)
    print(f"saved {os.path.basename(out)}: g {tuple(g.shape)}")
    print("check passed" if ok else "check FAILED")
