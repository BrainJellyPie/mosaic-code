"""Analyses of the bandwidth, of isolated rows and of unknown values.
Usage: bandwidth_and_isolated_rows.py bandwidth | unknown_values | isolated
bandwidth: scores for wider bandwidths at g = 1 and c = 0.25
unknown_values: membership AUC of isolated rows and recovery of unknown values
isolated: share of exposed isolated rows"""
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from analysis import OTHERS
from generators import format_values
from metrics import attacks, auc, evaluate, onehot, pdist
from mosaic import Mosaic
from evaluate_mosaic import RES, keep
from generate_comparison import path
from public_datasets import DEVELOPMENT, EVALUATION, load

TEMPS = [1.0, 3.0, 10.0, 30.0, 100.0]


def bandwidth(a):
    d, t = a; f = f"{RES}/supplementary/bandwidth_{d}_{t:g}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); S = format_values(Mosaic(seed=10, temp=t).fit(tr, cat).sample(len(te)), tr, cat)
    q = evaluate(S, tr, te, rf, cat, 10); q.update(did=d, temp=t); keep(f, q)


def unknown_values(d):
    f = f"{RES}/supplementary/unknown_values_{d}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); ref = np.r_[tr, te, rf]; n = len(tr)
    T, H, R = (onehot(x, cat, ref) for x in (tr, te, rf))
    # distance to the fifth nearest reference row
    iso = np.sort(pdist(np.r_[T, H], R), 1)[:, 4]
    top = np.r_[iso[:n] >= np.quantile(iso[:n], 0.9), iso[n:] >= np.quantile(iso[n:], 0.9)]
    w = np.concatenate([np.full(len(np.unique(ref[:, j])) if cat[j] else 1, j) for j in range(len(cat))])
    rank = lambda x, j: np.searchsorted(np.sort(ref[:, j]), x, "right") / len(ref)
    out = {}
    for k in ["Mosaic"] + OTHERS:
        S = np.load(path(d, 10, k))["S"]
        at, sc, y = attacks(S, tr, te, rf, cat, ref, 10, full=True); b = max(at, key=at.get)          # attack with the highest AUC on all rows
        Z = onehot(S, cat, ref); hit = np.zeros((2, len(cat)))
        A = {0: T, 1: H}; X = {0: tr, 1: te}
        G = {i: [(A[i][:, w == j] ** 2).sum(1)[:, None] + (Z[:, w == j] ** 2).sum(1)[None] - 2 * A[i][:, w == j] @ Z[:, w == j].T for j in range(len(cat))] for i in A}
        for i in A:
            full = sum(G[i])
            for j in range(len(cat)):              # nearest synthetic row on all other columns
                z = S[(full - G[i][j]).argmin(1), j]
                hit[i, j] = (z == X[i][:, j]).mean() if cat[j] else (np.abs(rank(z, j) - rank(X[i][:, j], j)) <= 0.05).mean()
        out[k] = dict(all=at[b], attack=b, isolated=float(auc(y[top], sc[b][top])), isolated_all={a: float(auc(y[top], v[top])) for a, v in sc.items()}, infer_train=float(hit[0].mean()), infer_unseen=float(hit[1].mean()))
    keep(f, out)


def isolated(d):
    """Share of exposed rows among the isolated training rows."""
    f = f"{RES}/supplementary/isolated_{d}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); ref = np.r_[tr, te, rf]; n = len(tr); T, H, R = (onehot(x, cat, ref) for x in (tr, te, rf)); iso = np.sort(pdist(T, R), 1)[:, 4]; top = iso >= np.quantile(iso, 0.9); out = {}
    for k in ["Mosaic"] + OTHERS:
        S = np.load(path(d, 10, k))["S"]; at, sc, y = attacks(S, tr, te, rf, cat, ref, 10, full=True); r = max(1, int(0.01 * len(te))); hit = [sc[a][:n] > np.sort(sc[a][n:])[-r] for a in ("nearest", "calibrated", "density ratio")]
        h = hit[int(np.argmax([v.mean() for v in hit]))]; out[k] = dict(exposed=float(h.mean()), isolated=float(h[top].mean()))
    keep(f, out)


def go(a):
    st, x = a; t = time.time(); globals()[st](x); print(st, x, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    T = DEVELOPMENT + EVALUATION
    with Pool(2, maxtasksperchild=6) as p:
        p.map(go, [(sys.argv[1], x) for x in ([(d, t) for t in TEMPS for d in T] if sys.argv[1] == "bandwidth" else T)], chunksize=1)
