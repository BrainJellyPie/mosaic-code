"""Shared ancestry when crossovers may select a previous ancestor, and computing time.
Usage: ancestor_reuse_and_time.py shared_ancestry | timing"""
import json
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from mosaic import Mosaic
from evaluate_mosaic import RES
from public_datasets import DEVELOPMENT, NAME, EVALUATION, load

if sys.argv[1] == "shared_ancestry":
    out = {}
    for d in DEVELOPMENT + EVALUATION:
        tr, te, rf, cat, _ = load(d, 10); iu = np.triu_indices(len(cat), 1); out[NAME[d]] = {}
        for k, kw in (("never returns", {}), ("may return", dict(no_return=False))):
            M = Mosaic(seed=10, **kw).fit(tr, cat)
            for g in (1.0, 4.0, np.inf):
                M.sample(2000, g=g, cap=1.0); A = M.ancestry; shared_ancestry = np.exp(-min(g, 1e6) * M.tree_delta)[iu]
                same = np.array([[(A[:, i] == A[:, j]).mean() for j in range(len(cat))] for i in range(len(cat))])[iu]
                out[NAME[d]][f"{k}, g={g:g}"] = [float((same - shared_ancestry).mean()), float(np.abs(same - shared_ancestry).max())]
    K = list(next(iter(out.values()))); out["mean over datasets"] = {k: np.mean([v[k] for v in out.values()], 0).tolist() for k in K}
    json.dump(out, open(f"{RES}/ancestor_reuse.json", "w"), indent=1); print(json.dumps(out["mean over datasets"], indent=1))
else:
    from multiprocessing import Pool
    from generators import ALL, format_values
    M = ["Mosaic", "synthpop", "Gaussian copula", "Bayesian network", "SMOTE", "ARF", "UnmaskingTrees", "ForestFlow", "NRGBoost", "CTGAN", "TVAE", "TabDDPM", "TabSyn", "TabDiff", "TabularARGN"]
    T = [45547, 44956]

    def one(a):
        k, d = a; tr, te, rf, cat, _ = load(d, 10); t = time.time()
        format_values(Mosaic(seed=10).fit(tr, cat).sample(len(te)) if k == "Mosaic" else ALL[k](tr, cat, len(te), 10), tr, cat)
        return k, d, time.time() - t
    r = {}
    with Pool(2, maxtasksperchild=1) as p:
        for k, d, t in p.imap_unordered(one, [(k, d) for d in T for k in M]):
            r.setdefault(k, {})[NAME[d]] = t; print(k, NAME[d], round(t, 2), flush=True)
    json.dump(dict(tables=[NAME[d] for d in T], detail=r, seconds={k: float(np.mean(list(v.values()))) for k, v in r.items()}), open(f"{RES}/timing.json", "w"), indent=1)
