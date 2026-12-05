"""
Simplicial mesh of the neural field (Paper III, 7.7: pydec builds the simplicial mesh and the edges for Dijkstra).

One node per density cell. The regular grid of cubes comes from pydec (cube_grid); each cube is cut into D! simplices
along its main diagonal (the Kuhn split); pydec then builds the simplicial complex: nodes, edges, ..., simplices, and the
exterior derivative d0, which maps node values to edge differences.

The mesh carries no entropy: the density module attaches the neuron count n to each node, and the entropy module
computes H at each node from the neurons' z and dD at each learning step.

    python build_mesh.py            # checks in 3D and 4D (15 nodes per axis) and 5D (small grid)

Requires: numpy, scipy, pydec (the original: pip install git+https://github.com/hirani/pydec).
"""
import sys, time, resource
from itertools import permutations
from math import factorial
import numpy as np
from pydec import simplicial_complex
from pydec.mesh.generation import cube_grid


def kuhn_simplices(cubes, D):
    """Cut each cube into D! simplices along its main diagonal.

    cubes: array (n_cubes, 2, ..., 2) of node indices, cubes[c][b_1, ..., b_D] = the corner with bits b (pydec cube_grid).
    A simplex follows one path from corner (0, ..., 0) to corner (1, ..., 1), adding one axis at a time in the order of a
    permutation of the D axes: D + 1 corners, D! permutations.
    """
    paths = []
    for perm in permutations(range(D)):
        corner = [0] * D; path = [tuple(corner)]
        for axis in perm:
            corner[axis] = 1; path.append(tuple(corner))
        paths.append(path)
    simplices = np.concatenate([np.stack([cubes[(slice(None),) + c] for c in path], axis=1) for path in paths])
    return simplices.astype(np.int64)


def build_mesh(shape):
    """The simplicial mesh of a regular grid with `shape` nodes per axis, in dimension D = len(shape).

    Returns (sc, vertices, simplices): sc[k].simplices are the k-simplices (sc[0]: nodes, sc[1]: edges, sc[D]: the
    D-simplices), and sc[0].d is the exterior derivative d0 (edges x nodes).
    """
    D = len(shape)
    vertices, cubes = cube_grid(tuple(s - 1 for s in shape))          # nodes: one per cell; cubes: (s - 1) per axis
    simplices = kuhn_simplices(cubes, D)
    sc = simplicial_complex((vertices.astype(float), simplices))
    return sc, vertices, simplices


# ---- checks
def check(shape):
    D = len(shape)
    t0 = time.time()
    sc, V, S = build_mesh(shape)
    counts = [len(sc[k].simplices) for k in range(D + 1)]                       # pydec builds the complex here (lazily)
    _ = sc[0].d
    t = time.time() - t0
    euler = sum((-1) ** k * c for k, c in enumerate(counts))

    # an interior node: the middle of the grid
    mid = tuple(s // 2 for s in shape)
    node = int(np.where(np.all(V == np.array(mid, float), axis=1))[0][0])
    edges = sc[1].simplices
    deg = int(np.sum(np.any(edges == node, axis=1)))
    around = int(np.sum(np.any(S == node, axis=1)))

    # d0 maps node values to edge differences: on the edge (a, b), (d0 x) = x_b - x_a (up to the edge orientation)
    x = np.random.default_rng(0).normal(size=len(V))
    dx = sc[0].d @ x
    diffs = np.abs(x[edges[:, 1]] - x[edges[:, 0]])
    d_ok = np.allclose(np.abs(dx), diffs)

    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024             # MB (peak of the process so far)
    print(f"{D}D, {' x '.join(map(str, shape))} nodes")
    print(f"  simplices per cube D! = {factorial(D)}  |  counts (nodes, edges, ..., {D}-simplices) = {counts}")
    print(f"  Euler characteristic = {euler}  (1 for a solid cube: {'ok' if euler == 1 else 'FAILED'})")
    print(f"  interior node {mid}: {deg} edges (expected 2(2^D - 1) = {2 * (2 ** D - 1)}), "
          f"{around} simplices around it (expected (D + 1)! = {factorial(D + 1)})")
    print(f"  d0: {sc[0].d.shape[0]} x {sc[0].d.shape[1]}, gives the edge differences: {'ok' if d_ok else 'FAILED'}")
    print(f"  time {t:.1f} s  |  peak memory {mem:.0f} MB")
    return euler == 1 and deg == 2 * (2 ** D - 1) and around == factorial(D + 1) and d_ok


if __name__ == "__main__":
    shapes = [(15, 15, 15), (15, 15, 15, 15), (5, 5, 5, 5, 5)]
    if len(sys.argv) > 1:
        shapes = [tuple(int(v) for v in a.split("x")) for a in sys.argv[1:]]
    ok = all([check(s) for s in shapes])
    print("all checks passed" if ok else "some checks FAILED")
