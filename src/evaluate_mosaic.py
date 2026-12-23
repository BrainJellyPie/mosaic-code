"""Evaluation of Mosaic.
Usage: evaluate_mosaic.py [ANALYSIS ...] [--workers PROCESSES]
Analyses: main (three splits), shared_ancestry (Figure 2), sweep and sweep_second_split (generations and caps), ablation (components), release (number of released rows), size (number of training rows)"""
import json
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from generators import ALL, format_values
from metrics import attacks, evaluate
from mosaic import Mosaic, exposure, largest_share, n_ancestors
from generate_comparison import path
from public_datasets import DEVELOPMENT, EVALUATION, load

RES = os.path.join(HERE, "..", "results")
SEEDS = [10, 11, 12]
GEN = [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, float("inf")]
SWEEP = [(g, 1.0) for g in GEN] + [(1.0, 0.15), (1.0, 0.25), (1.0, 0.35), (1.0, 0.5)]
ABL = {"full method": {}, "random chain, no map": dict(linkage=False), "random ancestors": dict(match=False), "linear model only": dict(boost=False),
       "inherits the value": dict(residual=False), "ancestors may return": dict(no_return=False), "no balancing": dict(balance=False)}
SIZES = [125, 250, 500, 1000, 2000, 4000]
SIZE_DATASETS = [1590, 44977, 1461, 45547, 44979, 151]
SIZE_METHODS = ["Mosaic", "synthpop", "ARF", "Gaussian copula", "TVAE", "TabDDPM"]


def keep(f, q):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(q, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)


def name(g):
    return "inf" if np.isinf(g) else f"{g:g}"


def main(a):
    d, s = a; f = path(d, s, "Mosaic")
    if os.path.exists(f):
        return
    os.makedirs(os.path.dirname(f), exist_ok=True); tr, te, rf, cat, _ = load(d, s)
    t = time.time(); M = Mosaic(seed=s).fit(tr, cat); S = format_values(M.sample(len(te)), tr, cat); t = time.time() - t
    np.savez_compressed(f, S=S, sec=t, ancestry=M.ancestry, extra=json.dumps(dict(ancestors=float(n_ancestors(M.ancestry).mean()), largest=float(largest_share(M.ancestry).max()))))


def sweep(a):
    d, s = a
    todo = [(g, c) for g, c in SWEEP if not os.path.exists(f"{RES}/sweep/{d}_{s}_{name(g)}_{c:g}.json")]
    if not todo:
        return
    tr, te, rf, cat, _ = load(d, s); M = Mosaic(seed=s).fit(tr, cat); ref = np.r_[tr, te, rf]
    for g, c in todo:
        S = format_values(M.sample(len(te), g=g, cap=c), tr, cat); L = M.ancestry
        q = evaluate(S, tr, te, rf, cat, s)
        out, sc, y = attacks(S, tr, te, rf, cat, ref, s, full=True)
        sh = M.simulate_shares(g) if c == 1 else None
        q.update(did=d, seed=s, g=name(g), cap=c, d=len(cat), n=len(tr), ancestors=float(n_ancestors(L).mean()), largest=float(largest_share(L).mean()),
                 map_ancestors=1 + float(sum(1 - v for v in M.retention(g).values())),
                 map_largest=None if sh is None else float(sh.mean()), map_tail=None if sh is None else [float((sh >= t - 1e-9).mean()) for t in np.arange(0.05, 1.01, 0.05)])
        os.makedirs(f"{RES}/row_scores", exist_ok=True)
        np.savez_compressed(f"{RES}/row_scores/{d}_{s}_{name(g)}_{c:g}.npz", exposure=exposure(L, len(tr)), y=y, **{k.replace(" ", "_"): v for k, v in sc.items()}, shares=largest_share(L))
        keep(f"{RES}/sweep/{d}_{s}_{name(g)}_{c:g}.json", q)


def ablation(a):
    d, s = a
    tr, te, rf, cat, _ = load(d, s)
    for k, kw in ABL.items():
        f = f"{RES}/ablation/{d}_{s}_{k.replace(' ', '-').replace(',', '')}.json"
        if not os.path.exists(f):
            M = Mosaic(seed=s, **kw).fit(tr, cat); S = format_values(M.sample(len(te)), tr, cat)
            q = evaluate(S, tr, te, rf, cat, s); q.update(did=d, seed=s, variant=k, ancestors=float(n_ancestors(M.ancestry).mean()), largest=float(largest_share(M.ancestry).mean()), d=len(cat))
            keep(f, q)


def shared_ancestry(a):
    """Share of rows with the same ancestor in two columns, in 4,000 rows for each dataset and value of g."""
    d, s = a; f = f"{RES}/shared_ancestry/{d}.npz"
    if os.path.exists(f):
        return
    tr, te, rf, cat, nm = load(d, s); M = Mosaic(seed=s).fit(tr, cat); o = {}
    for g in GEN[1:-1]:
        M.sample(4000, g=g, cap=1.0); L = M.ancestry
        o[f"same_{name(g)}"] = np.array([[(L[:, i] == L[:, j]).mean() for j in range(len(cat))] for i in range(len(cat))])
        o[f"shares_{name(g)}"] = largest_share(L); o[f"map_shares_{name(g)}"] = M.simulate_shares(g); o[f"ancestors_{name(g)}"] = n_ancestors(L)
    os.makedirs(f"{RES}/shared_ancestry", exist_ok=True)
    np.savez_compressed(f, delta=M.tree_delta, rho=M.rho, order=M.order, parent=M.parent, names=np.array(nm), cat=cat, **o)


def release(a):
    """Membership attacks for different numbers of released rows."""
    d, s = a; f = f"{RES}/release/{d}_{s}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, s); M = Mosaic(seed=s).fit(tr, cat); ref = np.r_[tr, te, rf]; q = []
    for g, c in ((0, 1.0), (0.25, 1.0), (0.5, 1.0), (1.0, 1.0), (1.0, 0.25)):
        parts = [format_values(M.sample(len(tr), seed=100 * s + b, g=g, cap=c), tr, cat) for b in range(16)]
        for k in (0.25, 0.5, 1, 2, 4, 8, 16):
            S = np.concatenate(parts)[: int(k * len(tr))]
            at, tpr = attacks(S, tr, te, rf, cat, ref, s)
            sh = M.simulate_shares(g) if c == 1 else None
            q.append(dict(did=d, seed=s, g=name(g), cap=c, ratio=k, attacks=at, membership=max(at.values()), tpr1=tpr, map_tail=None if sh is None else [float((sh >= t - 1e-9).mean()) for t in np.arange(0.05, 1.01, 0.05)]))
    keep(f, q)


def size(a):
    """Scores for different numbers of training rows, with 1,000 unseen, reference and synthetic rows."""
    d, s, n, k = a; f = f"{RES}/size/{d}_{s}_{n}_{k.replace(' ', '-')}.json"
    if os.path.exists(f):
        return
    A, te, rf, cat, _ = load(d, s, 1000 if n <= 1000 else n)
    tr, te, rf = A[:n], te[:1000], rf[:1000]
    ok = tr.std(0) > 0; tr, te, rf, cat = tr[:, ok], te[:, ok], rf[:, ok], cat[ok]
    t = time.time()
    try:
        S = Mosaic(seed=s).fit(tr, cat).sample(1000) if k == "Mosaic" else ALL[k](tr, cat, 1000, s)
        t = time.time() - t; q = evaluate(format_values(S, tr, cat), tr, te, rf, cat, s)
    except Exception as e:
        q = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
    q.update(did=d, seed=s, n_train=n, method=k, sec=t); keep(f, q)


def go(a):
    st, arg = a
    try:
        globals()[st.replace("_second_split", "")](arg)
    except Exception as e:
        print("FAILED", st, arg, f"{type(e).__name__}: {str(e)[-500:]}", flush=True)
    return a


if __name__ == "__main__":
    A = sys.argv[1:]; w = int(A.pop(A.index("--workers") + 1)) if "--workers" in A else 2
    st = [x for x in A if x != "--workers"] or ["main", "shared_ancestry", "sweep", "ablation", "release", "size", "sweep_second_split"]
    T = DEVELOPMENT + EVALUATION
    J = {"main": [(d, s) for s in SEEDS for d in T], "sweep": [(d, 10) for d in T], "sweep_second_split": [(d, 11) for d in T], "ablation": [(d, 10) for d in T], "shared_ancestry": [(d, 10) for d in T],
         "release": [(d, 10) for d in T], "size": [(d, 10, n, k) for k in SIZE_METHODS for n in (SIZES if k != "TabDDPM" else [250, 1000, 4000]) for d in SIZE_DATASETS]}
    t0 = time.time()
    with Pool(w, maxtasksperchild=8) as p:
        for i, (s, a) in enumerate(p.imap_unordered(go, [(s, a) for s in st for a in J[s]])):
            print(s, a, f"{time.time() - t0:.0f}s", flush=True)
