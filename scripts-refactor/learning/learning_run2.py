"""
The learning run on the Riemannian Neural Field, version 1 (Part IV, Chapter 8).

Built on the validated primitives of learning_run.py (equiv.py: the per-node learning is the Arxiv SKA to
machine precision) and on the four-variant study in variants.py. The change from learning_run.py is the
convergence: instead of a fixed number of passes, the run goes until a true K* -- the geodesic is invariant
AND the per-pass entropy along it has decayed below EPS (stasis). The field entropy accumulates and persists.

Loop variants (defaults = the architecture-discovery run):
    reset   : the neurons are reinitialized on a re-route (default)   keep  : W, b kept, only D_prev cleared
    every   : the geodesic is recomputed after every pass (default)   stasis: recomputed only once the per-pass
                                                                               entropy has gone quiet

    /opt/venv/bin/python learning_run1.py            # digit 0, reset/every, to stasis
    /opt/venv/bin/python learning_run1.py --all      # the ten digits
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

import learning_run as L                              # the validated field, metric, geodesic, passing
from learning_run import (Field, edge_weight, forward_and_learn, geodesic,  # noqa: F401
                          load_field, load_image, node_index, START_XYZ, THRESHOLD)

EPS = 0.01                                            # stasis: |per-pass entropy on the path| below this is "quiet"
QUIET = 3                                             # ... for this many consecutive passes on the same path
KMAX = 3000                                           # a cap, so a run that never settles still stops


def run(digit, keep=False, stasis=False, eps=EPS, kmax=KMAX, verbose=True):
    """One image, to K*. Returns a result dict; also stored on run.* for the plots."""
    V, E, drho, space, n_node = load_field()
    start = node_index(V, START_XYZ)
    ends = np.flatnonzero(n_node <= THRESHOLD)
    image = load_image(digit)

    field = Field(n_node, start)
    H = np.zeros(len(V))
    path, bits, end, cum = geodesic(H, E, drho, space, start, ends, len(V), None)   # the first architecture
    reroutes, log, H_hist, paths_idx = [], [], [], []
    since, quiet_run, kstar = 0, 0, None
    settled_pass, H_at_settle = 0, H.copy()             # the pass at which the current path was adopted, and H then

    for K in range(kmax):
        before = H[path].sum()
        H = forward_and_learn(field, path, image, H, learn=True)                    # accumulate, update W, b
        step = float(H[path].sum() - before)                                        # the per-pass entropy on the path
        since += 1
        log.append(step); H_hist.append(H.copy()); paths_idx.append(list(path))
        quiet_run = quiet_run + 1 if (since >= 2 and abs(step) < eps) else 0
        quiet = quiet_run >= QUIET                                                  # QUIET consecutive quiet passes

        if not (stasis and not quiet):                                              # recompute the geodesic
            new, bits, end, cum = geodesic(H, E, drho, space, start, ends, len(V), end)
            if new != path:                                                         # the architecture changed
                reroutes.append(K + 1)
                path, since, quiet_run = new, 0, 0
                settled_pass, H_at_settle = K + 1, H.copy()                         # the new path starts at the next pass
                if keep:
                    field.D_prev = {}                                               # W, b stay; first pass records D
                else:
                    field = Field(n_node, start)                                    # reinitialize the neurons
                continue
            if quiet:                                                               # invariant AND entropy quiet = K*
                kstar = K
                break

    end_xyz = tuple(int(c) for c in V[path[-1]])
    res = dict(digit=digit, path=path, V=V, bits=bits, H=H, log=np.array(log), reroutes=reroutes,
               kstar=kstar, settled_pass=settled_pass, H_at_settle=H_at_settle,
               H_hist=H_hist, paths_idx=paths_idx, passes=len(log))
    for k, v in res.items():
        setattr(run, k, v)
    if verbose:
        tag = "K*=%d" % kstar if kstar is not None else "no stasis in %d passes" % len(log)
        print(f"digit {digit} [{'keep' if keep else 'reset'}/{'stasis' if stasis else 'every'}]: "
              f"{START_XYZ} -> {end_xyz}, {len(path)} nodes, {bits:.1f} bits; "
              f"{len(reroutes)} re-routes {reroutes}; on this path from pass {settled_pass}; {tag}")
    return res


# ── analysis (perstep.py and split.py, made concrete) ────────────────────
def perstep(digit, keep=False, stasis=False):
    """The per-pass entropy of the whole path and of each node of the final path (perstep.py)."""
    run(digit, keep=keep, stasis=stasis, verbose=True)
    path, Hh = run.path, run.H_hist
    print("\nper-pass entropy on the path (the quantity that must decay to 0):")
    print(f"  min {run.log.min():.2f} at pass {int(run.log.argmin())}; last {run.log[-1]:.4f}; passes {run.passes}")
    # per-node per-pass entropy = difference of the accumulated H at that node, pass to pass
    pernode = np.diff(np.array([[Hh[k][p] for p in path] for k in range(len(Hh))]), axis=0)
    labels = [str(tuple(int(c) for c in run.V[p])) for p in path]
    print("\nfinal per-pass entropy per node (last pass), node : value")
    for lab, v in zip(labels, pernode[-1]):
        print(f"  {lab:>12} : {v:8.4f}")


def split(digit, keep=False, stasis=False):
    """Each node's persistent entropy on the final path, split by when it was deposited:
    before vs after the geodesic went invariant (split.py)."""
    run(digit, keep=keep, stasis=stasis, verbose=True)
    path, V, H, Hs, sp = run.path, run.V, run.H, run.H_at_settle, run.settled_pass
    if Hs is None:
        print("the geodesic never went invariant; nothing to split")
        return
    print(f"\nentropy per node on the final path, split at the invariance pass {sp}:")
    print(f"  {'node':>12} | {'total H':>9} | {'before':>9} | {'after':>9}")
    for p in path:
        tot, bef = float(H[p]), float(Hs[p])
        print(f"  {str(tuple(int(c) for c in V[p])):>12} | {tot:9.1f} | {bef:9.1f} | {tot - bef:9.1f}")


HERE = os.path.dirname(os.path.abspath(__file__))


def variant(keep, stasis):
    """The loop variant, for the file names."""
    return f"{'keep' if keep else 'reset'}_{'stasis' if stasis else 'every'}"


# ── figures ──────────────────────────────────────────────────────────────
def plot_convergence(digit, keep=False, stasis=False):
    """The per-pass entropy decaying to zero (left) and the accumulated field on the final path (right)."""
    run(digit, keep=keep, stasis=stasis, verbose=False)
    log, Hh, fp = run.log, run.H_hist, run.path
    K = range(len(log))
    acc = [float(Hh[k][fp].sum()) for k in K]                       # accumulated entropy on the final path's nodes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(K, log, color="#d62728", lw=1.4); ax1.axhline(0, color="#333", lw=0.8)
    for r in run.reroutes:
        ax1.axvline(r, color="#bbb", ls=":", lw=0.9)
    if run.kstar is not None:
        ax1.axvline(run.kstar, color="#1f77b4", ls="--", lw=1.2, label=f"K*={run.kstar}")
        ax1.legend()
    ax1.set_title(f"digit {digit}: per-pass entropy on the path (decays to 0; dotted = re-routes)")
    ax1.set_xlabel("pass K"); ax1.set_ylabel("per-pass entropy (bits)"); ax1.grid(alpha=0.3)
    ax2.plot(K, acc, color="#1f77b4", lw=1.6)
    if run.settled_pass is not None:
        ax2.axvline(run.settled_pass, color="#2ca02c", ls="--", lw=1, label=f"geodesic invariant (pass {run.settled_pass})")
        ax2.legend()
    ax2.set_title(f"digit {digit}: accumulated entropy on the final {len(fp)}-node path (finite plateau)")
    ax2.set_xlabel("pass K"); ax2.set_ylabel("accumulated entropy (bits)"); ax2.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(HERE, f"run1_convergence_digit{digit}_{variant(keep, stasis)}.png")
    fig.savefig(out, dpi=130); plt.close(fig); print("wrote", out)


def plot_split(digit, keep=False, stasis=False):
    """Each node's entropy on the final path as a stacked bar: deposited before vs after the geodesic settled."""
    run(digit, keep=keep, stasis=stasis, verbose=False)
    fp, V, H, Hs = run.path, run.V, run.H, run.H_at_settle
    if Hs is None:
        print("the geodesic never went invariant; nothing to split"); return
    labels = [str(tuple(int(c) for c in V[p])) for p in fp]
    before = np.array([float(Hs[p]) for p in fp])
    after = np.array([float(H[p] - Hs[p]) for p in fp])
    x = np.arange(len(fp))
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(fp)), 6))
    ax.bar(x, before, color="#1f77b4", label=f"before the architecture settled (pass {run.settled_pass})")
    ax.bar(x, after, bottom=before, color="#ff6b9d", label="after (refinement on the final path)")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("accumulated entropy H at the node (bits)"); ax.set_xlabel("node along the final path")
    ax.set_title(f"digit {digit}: where each node's entropy was deposited (search vs refinement)")
    ax.legend(); ax.grid(alpha=0.3, axis="y"); fig.tight_layout()
    out = os.path.join(HERE, f"run1_split_digit{digit}_{variant(keep, stasis)}.png")
    fig.savefig(out, dpi=130); plt.close(fig); print("wrote", out)


def animate_convergence(digit, keep=False, stasis=False, nframes=90):
    """Watch the convergence: the PER-PASS entropy per node (columns) on the final path. Each bar is the
    change of H at that node this pass; it rises (the U-shape) then shrinks to 0 -- that fall to 0 is K*."""
    import matplotlib.animation as animation
    run(digit, keep=keep, stasis=stasis, verbose=False)
    Hh, fp, V, log = run.H_hist, run.path, run.V, run.log
    npass = len(Hh)
    step_node = [np.zeros(len(fp))] + [np.array([float(Hh[k][p] - Hh[k - 1][p]) for p in fp]) for k in range(1, npass)]
    frames = list(range(0, npass, max(1, npass // nframes)))
    if frames[-1] != npass - 1:
        frames.append(npass - 1)
    labels = [str(tuple(int(c) for c in V[p])) for p in fp]
    x = np.arange(len(fp))
    ymin = min(float(step_node[k].min()) for k in frames) * 1.05
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(fp)), 6))
    bars = ax.bar(x, [0.0] * len(fp), color="#ff6b9d", width=0.7)
    ax.set_xlim(-0.6, len(fp) - 0.4); ax.set_ylim(ymin, 1); ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("per-pass entropy at the node (bits)  -  must go to 0"); ax.set_xlabel("node along the final path")
    ax.grid(alpha=0.3, axis="y")
    title = ax.set_title("")

    def update(k):
        for bar, v in zip(bars, step_node[k]):
            bar.set_height(float(v))
        stamp = "re-routing / searching" if k < (run.settled_pass or 0) else "learning on the final architecture"
        title.set_text(f"digit {digit}: per-pass entropy  -  pass {k}   path total {log[k]:+.3f}   ({stamp})")
        return list(bars) + [title]

    anim = animation.FuncAnimation(fig, update, frames=frames, interval=120, blit=False)
    out = os.path.join(HERE, f"run1_convergence_anim_digit{digit}_{variant(keep, stasis)}.gif")
    anim.save(out, writer=animation.PillowWriter(fps=8)); plt.close(fig); print("wrote", out)


def animate_geodesics(digit, keep=False, stasis=False):
    """One animation per distinct geodesic: the accumulated entropy per node (columns) over the passes that
    geodesic is held. Each geodesic has its own fixed nodes, so the x-axis is well defined."""
    import matplotlib.animation as animation
    run(digit, keep=keep, stasis=stasis, verbose=False)
    Hh, V, paths = run.H_hist, run.V, run.paths_idx
    segs = []                                                      # (path, k0, k1) per distinct geodesic
    for k in range(len(paths)):
        if segs and segs[-1][0] == paths[k]:
            segs[-1][2] = k
        else:
            segs.append([paths[k], k, k])
    print(f"digit {digit}: {len(segs)} distinct geodesics")
    for i, (path, k0, k1) in enumerate(segs):
        labels = [str(tuple(int(c) for c in V[p])) for p in path]
        x = np.arange(len(path))
        ks = list(range(k0, k1 + 1))
        ymin = min(min(float(Hh[k][p]) for p in path) for k in ks) * 1.05
        ymin = ymin if ymin < 0 else -1.0
        fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(path)), 6))
        bars = ax.bar(x, [0.0] * len(path), color="#ff6b9d", width=0.7)
        ax.set_xlim(-0.6, len(path) - 0.4); ax.set_ylim(ymin, 5); ax.axhline(0, color="#333", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("accumulated entropy H at the node (bits)"); ax.set_xlabel("node along this geodesic")
        ax.grid(alpha=0.3, axis="y")
        title = ax.set_title("")

        def update(k, path=path, bars=bars, i=i, k0=k0, k1=k1):
            for bar, p in zip(bars, path):
                bar.set_height(float(Hh[k][p]))
            title.set_text(f"digit {digit}: geodesic {i+1}/{len(segs)} ({len(path)} nodes, passes {k0}-{k1})  -  K={k}")
            return list(bars) + [title]

        anim = animation.FuncAnimation(fig, update, frames=ks, interval=300, blit=False)
        out = os.path.join(HERE, f"run2_geodesic{i+1}_digit{digit}_{variant(keep, stasis)}.gif")
        anim.save(out, writer=animation.PillowWriter(fps=4)); plt.close(fig)
        print(f"wrote {out}  (geodesic {i+1}: {len(path)} nodes, passes {k0}-{k1})")


# ── main ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--stasis", action="store_true")
    ap.add_argument("--digit", type=int, default=0)
    a = ap.parse_args()
    if a.all:
        for d in range(10):
            run(d, keep=a.keep, stasis=a.stasis, verbose=True)
    else:
        split(a.digit, keep=a.keep, stasis=a.stasis)
        plot_convergence(a.digit, keep=a.keep, stasis=a.stasis)
        plot_split(a.digit, keep=a.keep, stasis=a.stasis)
