"""
The learning run in 7D: 15 nodes per axis, digit 0, as learning_run_6d.py. The density (7D simplex noise) and the
geodesic are in field_nd.c: the 17 billion edges do not fit in memory.

    gcc -O3 -march=native -ffp-contract=off -fopenmp -DDIM=7 -shared -fPIC field_nd.c -o libfield_7.so -lm
    /opt/venv/bin/python learning_run_7d.py 7      ->  learning_7d_digit0.npz      (5, 6: the checks)
"""
import ctypes as ct
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "learning"))
import learning_run as L  # noqa: E402

D, N, PAD = int(sys.argv[1]), 15, 60                            # PAD: quarter bits
lib, dbl = ct.CDLL(os.path.join(HERE, f"libfield_{D}.so")), ct.c_double
lib.build.restype = dbl
ptr = lambda a: a.ctypes.data_as(ct.c_void_p)                     # noqa: E731


class Field(L.Field):
    def w_edge(self, sender, receiver):
        key = (sender, receiver)
        if key not in self.W:
            n_send = L.IMAGE_DIM if sender < 0 else self.n[sender]
            self.W[key] = L.randn((self.n[receiver], n_send), L.SEED * 10 ** 11 + (sender + 1) * len(self.n) + receiver)
        return self.W[key]


def search(start, end, H, thr=0.0, limit=1e9):
    path, ln, length, cnt = np.empty(4096, np.int32), ct.c_int(), dbl(), ct.c_longlong()
    e = lib.search(start, end, ct.c_float(thr), dbl(limit), None if H is None else ptr(H), ptr(path), ct.byref(ln), ct.byref(length), ct.byref(cnt))
    return e, path[:ln.value].tolist(), length.value, cnt.value


def parts(path, H):
    dr, sp, out = dbl(), dbl(), []
    for a, b in zip(path, path[1:]):
        lib.edge(a, b, ct.byref(dr), ct.byref(sp))
        out.append((dr.value ** 2, sp.value))
    den, sp = np.array(out).T
    dh2 = np.diff(H[path]) ** 2
    return np.sqrt(dh2 + den + sp), den / sp, dh2 / sp


t0 = time.time()
top = lib.build(ct.c_float(10.0), dbl(1.5 / 14))
print(f'edges: the longest {top:.1f} bits; {time.time() - t0:.0f} s', flush=True)
n = np.empty(N ** D, np.float32); lib.nodes(ptr(n)); n_node = np.rint(n).astype(np.int32)
xyz = lambda p: tuple(int(p) // N ** a % N for a in range(D))     # noqa: E731
start = int(np.argmax(n))
lib.lower_bound(-1, ct.c_float(L.THRESHOLD), start, 0)
end = search(start, -1, None, thr=L.THRESHOLD)[0]
print(f"{D}D: {N ** D} nodes, {29 ** D - N ** D} edges, {n_node.min()} to {n_node.max()} neurons; start {xyz(start)}, {n_node[start]} neurons; "
      f"{(n_node <= L.THRESHOLD).sum()} nodes with at most {L.THRESHOLD}; end {xyz(end)}, {n_node[end]} neurons; {time.time() - t0:.0f} s", flush=True)
reached = lib.lower_bound(end, ct.c_float(0), start, PAD)
print(f"lower bound of the distance to the end: {reached} nodes; {time.time() - t0:.0f} s", flush=True)

image, field, H = L.load_image(0), Field(n_node, start), np.zeros(N ** D)
field.D_prev[start] = torch.sigmoid(field.w_edge(-1, start) @ image + field.bias(start)).detach().clone()
paths, lengths, metric, gaps, prev = [], [], [], [], None
for K in range(L.K_PASSES):
    old = parts(prev, H)[0].sum() if prev else 1e9
    _, path, length, cnt = search(start, end, H, limit=old + 1e-6)
    p = parts(path, H)
    assert abs(p[0].sum() - length) < 1e-6
    if path != prev:
        gaps.append(old - length if prev else 0.0)
        print(f"K={K:3d}  {len(path):2d} nodes  {length:7.2f} bits  gap {gaps[-1]:.2f}  {cnt} settled  {time.time() - t0:4.0f} s  "
              f"{' '.join(str(xyz(q)).replace(' ', '') for q in path)}", flush=True)
    elif K % 25 == 0:
        print(f"K={K:3d}  {length:.2f} bits  {cnt} settled  {time.time() - t0:.0f} s", flush=True)
    paths.append(path); lengths.append(length); metric.append(p); prev = path
    H = L.forward_and_learn(field, path, image, H, learn=True)
print(f"digit 0: {len(paths[0])}..{len(path)} nodes, {len(gaps) - 1} re-routes, {lengths[0]:.1f} -> {lengths[-1]:.1f} bits, "
      f"maximum {max(lengths):.1f} at K = {int(np.argmax(lengths))}; {time.time() - t0:.0f} s")
m = max(map(len, paths))
pad = lambda x, v: np.array([list(q) + [v] * (m - len(q)) for q in x])   # noqa: E731
P = pad(paths, -1)
np.savez(os.path.join(HERE, f"learning_{D}d_digit0.npz"), coords=np.stack([np.maximum(P, 0) // N ** a % N for a in range(D)], -1),
         nodes=[len(q) for q in paths], paths=P, lengths=lengths, ds=pad([q[0] for q in metric], np.nan),
         density=pad([q[1] for q in metric], np.nan), entropy=pad([q[2] for q in metric], np.nan))
