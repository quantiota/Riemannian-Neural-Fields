"""
The density gradient at every node, in 3D, 4D or 5D: the numerical derivative of the continuous density
(3D_density_continuous.py, 4D_density_continuous.py, 5D_density_continuous.py: the formula of 3D_density.py,
4D_density.py, 5D_density.py at any point) (Paper III, 3.2; 7.7: "density gradients from the noise-generated field").

    n(r) = base * (1 + variation * snoise(r)) * s^D                          the continuous density, neurons per cell
    (grad rho)_i = [ n(r + delta e_i) - n(r - delta e_i) ] / (2 delta)        centred difference, delta = 1 cell

e_i is the unit vector along the axis i. With delta = 1 cell the two points are the neighbouring nodes; at the border
nodes the continuous density one cell outside the cube is used, so the difference stays centred. The nodes are those of the density scripts: 15 per axis at
linspace(0, 15 * s, 15) mm (a spacing of 1.5/14 mm), s = 0.1 mm; the default parameters of the continuous files are
theirs. The step is counted in cells (node spacings), so the gradient is in neurons per cell, per cell.

    python density_gradient.py 3        ->  density_gradient_3d.npz   (n: 15x15x15, grad: 15x15x15x3)
    python density_gradient.py 4        ->  density_gradient_4d.npz
    python density_gradient.py 5        ->  density_gradient_5d.npz   (about 2 minutes)

Checks: 1. n(r) at the nodes = the values of the density script; 2. at the interior nodes, the gradient = the
neighbouring-node difference of the node values (np.gradient, method A).

Runs with /opt/venv (noise: the fork quantiota/noise@simplex5d, for snoise5).
"""
import os, sys, itertools, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, SCALE = 15, 0.1                                                         # nodes per axis, cell side (mm)
DX = N * SCALE / (N - 1)                                                  # node spacing of linspace(0, N * s, N), mm
DELTA = 1                                                                 # the step, in cells


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


_CONTINUOUS = {}


def _continuous(D):
    """The continuous-density function for dimension D, loaded on first use (it imports noise)."""
    if D not in _CONTINUOUS:
        _CONTINUOUS[D] = load(f"{D}D_density_continuous").continuous_density
    return _CONTINUOUS[D]


def n_at(D, r):
    """The continuous density at r (in cells: node indices), neurons per cell."""
    return _continuous(D)(*(np.asarray(r, float) * DX))


def load_density(D=3):
    """The density grid n (neurons per cell at every node) from density_gradient_{D}d.npz.
    Reading the saved grid needs only numpy, not noise: the grid is the artifact of this stage."""
    return np.load(os.path.join(HERE, f"density_gradient_{D}d.npz"))["n"]


def neurons_at_nodes(V, D=3):
    """The neuron count at each node of V (integer coordinates), rounded from the density grid."""
    return np.rint(load_density(D)[tuple(np.asarray(V).T)]).astype(int)


def density_gradient(D, delta=DELTA):
    """(grad rho)_i at every node: shape (15,) * D + (D,), neurons per cell per cell."""
    grad = np.zeros((N,) * D + (D,))
    for node in itertools.product(range(N), repeat=D):
        r = np.array(node, float)
        for i in range(D):
            e = np.zeros(D); e[i] = delta
            grad[node + (i,)] = (n_at(D, r + e) - n_at(D, r - e)) / (2 * delta)
    return grad


def script_density(D):
    """The node values of the density script itself (its default parameters)."""
    return getattr(load(f"{D}D_density"), f"generate_{D}d_density_field")().numpy().astype(float)


if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    assert D in (3, 4, 5), "the dimension is 3, 4 or 5"
    print(f"{D}D: {N ** D} nodes, step delta = {DELTA:g} cell")
    n = script_density(D)
    grad = density_gradient(D)
    ok = True

    # 1. the same density: n(r) at the nodes = the values of the density script
    n_nodes = np.array([n_at(D, node) for node in itertools.product(range(N), repeat=D)]).reshape((N,) * D)
    err = np.abs(n_nodes - n).max()
    print(f"1. {D}D_density_continuous.py at the nodes = {D}D_density.py: max difference {err:.1e} neurons per cell (of {n.min():.0f} to {n.max():.0f})")
    ok &= err < 1e-3

    # 2. at the interior nodes, the gradient = the neighbouring-node difference of the node values (np.gradient)
    inner = (slice(1, -1),) * D
    err2 = np.abs(grad[inner] - np.stack(np.gradient(n), axis=-1)[inner]).max()
    print(f"2. the gradient at the {(N - 2) ** D} interior nodes = np.gradient of the node values: max difference {err2:.1e}")
    ok &= err2 < 1e-3

    out = os.path.join(HERE, f"density_gradient_{D}d.npz")
    np.savez(out, n=n, grad=grad, delta=DELTA, spacing_mm=DX)
    print(f"|grad rho|: from {np.linalg.norm(grad, axis=-1).min():.2f} to {np.linalg.norm(grad, axis=-1).max():.2f} neurons per cell per cell")
    print(f"saved {os.path.basename(out)}: n {n.shape}, grad {grad.shape}")
    print("all checks passed" if ok else "some checks FAILED")
