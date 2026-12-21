"""Usage: python variants.py <path to Riemannian-Neural-Fields/scripts/learning>
   (the Arxiv repo must sit next to Riemannian-Neural-Fields, as learning_run.py expects)

   Digit 0. Four variants of the run loop; the entropy H per node is persistent in all of them.
   reset  : weights reset on a re-route (as in learning_run.py)   | keep : W and b kept, only D_prev cleared
   every  : geodesic recomputed after every pass (as now)          | stasis: only once |per-pass entropy| < EPS"""
import os, sys, numpy as np
sys.path.insert(0, sys.argv[1])
import learning_run as L
np.set_printoptions(linewidth=220, precision=1, suppress=True)
EPS, KMAX = 0.01, 3000
V, E, drho, space, n_node = L.load_field()
start = L.node_index(V, L.START_XYZ); ends = np.flatnonzero(n_node <= L.THRESHOLD); image = L.load_image(0)

def variant(keep, stasis):
    field = L.Field(n_node, start); H = np.zeros(len(V))
    path, bits, end, _ = L.geodesic(H, E, drho, space, start, ends, len(V), None)
    reroutes, seg_min, log, since, kstar = [], [], [], 0, None
    for K in range(KMAX):
        before = H[path].sum()
        H = L.forward_and_learn(field, path, image, H, learn=True)
        step = H[path].sum() - before; since += 1; log.append(step)
        quiet = since >= 3 and abs(step) < EPS
        if stasis and not quiet:
            continue
        new, bits, _, _ = L.geodesic(H, E, drho, space, start, ends, len(V), end)
        if new != path:
            reroutes.append(K + 1); seg_min.append(min(log[-since:])); path, since = new, 0
            if keep: field.D_prev = {}                      # W and b stay; the first pass on the new path records D
            else:    field = L.Field(n_node, start)
        elif quiet:
            kstar = K; break
    bits = L.geodesic(H, E, drho, space, start, ends, len(V), end)[1]
    return dict(reroutes=reroutes, kstar=kstar, path=path, bits=bits, H=H, log=np.array(log))

res = {}
for keep in (False, True):
    for stasis in (False, True):
        name = f"{'keep ' if keep else 'reset'} / {'stasis' if stasis else 'every '}"
        r = res[name] = variant(keep, stasis); p = r["path"]
        print(f"\n{name}: {len(r['reroutes'])} re-routes at {r['reroutes']}")
        print(f"  settled (same geodesic and |per-pass entropy| < {EPS}) at pass {r['kstar']}; passes run {len(r['log'])}")
        print(f"  final path {len(p)} nodes, {r['bits']:.1f} bits; H on path {r['H'][p].sum():.0f}; H in the whole field {r['H'].sum():.0f}; nodes with H != 0: {int((r['H'] != 0).sum())}")
        print("  path:", " ".join(str(tuple(int(c) for c in V[n])).replace(' ', '') for n in p))
        print("  H per node:", r["H"][p])
        k = int(r["log"].argmin()); print(f"  per-pass entropy: min {r['log'][k]:.2f} at pass {k}, last {r['log'][-1]:.4f}")
base = res["reset / every "]["path"]
print("\nsame final path as the current script:", {k: v["path"] == base for k, v in res.items()})
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "variants_log.npz"), **{k.replace(" ", "").replace("/", "_"): v["log"] for k, v in res.items()})
