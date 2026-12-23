"""Tests of the properties of Mosaic that are stated in the article."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mosaic import Mosaic, exposure, largest_share, n_ancestors
from public_datasets import load
for did in (1590, 44956, 37):
    tr, te, rf, cat, nm = load(did, 0); d = len(cat)
    M = Mosaic(seed=0).fit(tr, cat)
    S = M.sample(len(tr), g=0, cap=1.0)
    assert (n_ancestors(M.ancestry) == 1).all() and len(np.unique(M.ancestry[:, 0])) == len(tr)
    T = tr[M.ancestry[:, 0]]
    disc = [j for j in range(d) if not M.cont[j]]
    pos = lambda A, j, f: f(np.searchsorted(np.unique(tr[:, j]), A[:, j]))
    # released values of continuous columns at g = 0
    near = [np.mean([(S[i, j] >= o[max(k - 1, 0)] - 1e-9) & (S[i, j] <= o[min(k + 1, len(o) - 1)] + 1e-9) for i, k in enumerate(np.searchsorted(o, T[:, j]))]) for j in range(d) if M.cont[j] for o in [np.unique(tr[:, j])]]
    print(did, "g=0: discrete cells equal to the ancestor", np.mean(S[:, disc] == T[:, disc]).round(4), "| continuous cells between the neighbours of the ancestor's value", np.mean(near).round(4))
    for g in (0.5, 1, 3):
        M.sample(20000, g=g, cap=1.0); L = M.ancestry
        same = np.array([[(L[:, i] == L[:, j]).mean() for j in range(d)] for i in range(d)]); shared_ancestry = np.exp(-g * M.tree_delta)
        z = (same - shared_ancestry) / np.sqrt(shared_ancestry * (1 - shared_ancestry) / 20000 + 1e-12); iu = np.triu_indices(d, 1)
        print("   g", g, "largest |observed - shared_ancestry|", np.abs(same - shared_ancestry)[iu].max().round(4), "mean z^2", (z[iu] ** 2).mean().round(2))
    M.sample(3000, g=0.2, cap=0.25); assert largest_share(M.ancestry).max() <= max(np.floor(0.25 * d), 1) / d + 1e-9
    e = exposure(M.ancestry, len(tr)); assert e.max() == largest_share(M.ancestry).max()
# simulated ancestry with a cap
from mosaic import n_ancestors
from predict_exposure import ancestry
from public_datasets import DEVELOPMENT, EVALUATION
for did in DEVELOPMENT + EVALUATION:
    L, n = ancestry(did, 1.0, 0.25, 4000, 0); d = L.shape[1]; most = max(int(0.25 * d), 1); assert largest_share(L).max() <= most / d + 1e-9
    if most == 1:
        assert (n_ancestors(L) == d).all()
print("simulated ancestries keep the cap and never return to an earlier ancestor")
print("all checks passed")
