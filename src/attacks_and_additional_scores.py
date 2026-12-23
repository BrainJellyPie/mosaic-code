"""Attacks with the linkage map and additional synthetic datasets, and additional scores.
Usage: attacks_and_additional_scores.py ANALYSIS [PROCESSES]
Analyses: linked_groups (attack on linked groups of columns), additional_data (attack with 64 synthetic datasets for each combination of g and c), equalsize (one synthetic row for each training row),
          stored (agreement with the most similar synthetic row, regression coefficients, three further classifiers), real (scores of the second real sample), more (eight additional datasets)"""
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from analysis import OTHERS
from generators import ALL, format_values
from metrics import attacks, auc, evaluate, onehot, pdist, raw_onehot, regression
from mosaic import Mosaic
from evaluate_mosaic import RES, SIZES, SIZE_DATASETS, keep, name
from generate_comparison import path
from public_datasets import DEVELOPMENT, ADDITIONAL, EVALUATION, load

OUT = f"{RES}/additional"; WIN = 0.02


# ------------------------------------------------------------------------------------------------ agreement on linked groups of columns
def groups(order, parent, dist, largest):
    """Every column with its nearest columns on the linkage map, with two to `largest` columns in a group."""
    d = len(order); out = set()
    for j in range(d):
        o = np.argsort(dist[j] + np.where(np.arange(d) == j, -1, 0), kind="stable")
        for k in range(2, max(2, min(largest, d)) + 1):
            out.add(tuple(sorted(o[:k])))
    return sorted(out)


class Scale:
    """Ranks of numbers among the reference rows and codes of categories."""
    def __init__(self, ref, cat):
        self.s, self.cat = [np.sort(ref[:, j]) for j in range(ref.shape[1])], cat

    def __call__(self, X):
        return np.stack([X[:, j] if self.cat[j] else (np.searchsorted(self.s[j], X[:, j], "left") + np.searchsorted(self.s[j], X[:, j], "right")) / 2 / len(self.s[j]) for j in range(X.shape[1])], 1).astype(np.float32)

    def agree(self, A, B):
        """Agreement of two sets of rows, columns x rows of A x rows of B."""
        return np.stack([A[:, j:j + 1] == B[:, j][None] if self.cat[j] else np.abs(A[:, j:j + 1] - B[:, j][None]) <= WIN for j in range(A.shape[1])])


def counts(M, G):
    return np.stack([np.logical_and.reduce(M[list(g)]).sum(1) for g in G], 1)


def linked_score(cS, nS, cR, nR):
    return (np.log((cS + 0.5) / (nS + 1)) - np.log((cR + 0.5) / (nR + 1))).sum(1)


def tpr(y, v, a=0.01):
    n = int((y == 0).sum()); return float((v[y == 1] > np.sort(v[y == 0])[-max(1, int(a * n))]).mean())


def linked_groups(d):
    f = f"{OUT}/linked_groups_{d}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); M = Mosaic(seed=10).fit(tr, cat); K = len(cat)
    G = groups(M.order, M.parent, M.tree_delta, int(K * 0.25)); Z = Scale(rf, cat); Q = Z(np.r_[tr, te]); y = np.r_[np.ones(len(tr)), np.zeros(len(te))]; cR = counts(Z.agree(Q, Z(rf)), G); o = {"groups": len(G)}
    for k in ["Mosaic"] + OTHERS:
        S = np.load(path(d, 10, k))["S"]; s = linked_score(counts(Z.agree(Q, Z(S)), G), len(S), cR, len(rf)); o[k] = [float(auc(y, s)), tpr(y, s)]
    for g, c in ((0, 1.0), (0.25, 1.0), (1.0, 1.0), (np.inf, 1.0), (1.0, 0.25)):
        tot, n = 0, 0
        for b in range(16):
            S = format_values(M.sample(len(tr), seed=1000 + b, g=g, cap=c), tr, cat); tot = tot + counts(Z.agree(Q, Z(S)), G); n += len(S)
            if b + 1 in (1, 4, 16):
                s = linked_score(tot, n, cR, len(rf)); o[f"{name(g)}_{c:g}_{b + 1}"] = [float(auc(y, s)), tpr(y, s)]
    keep(f, o)


# ------------------------------------------------------------------------------------------------ attack with additional synthetic datasets
SET = [(0, 1.0), (0.25, 1.0), (1.0, 1.0), (np.inf, 1.0), (1.0, 0.25)]


def additional_data(a):
    d, b = a; f = f"{OUT}/additional_data_{d}_{b}.npz"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); P = np.r_[tr, te]; n = len(tr); ref = np.r_[tr, te, rf]; Z = Scale(rf, cat); Q = Z(P); H = onehot(P, cat, ref); R = onehot(rf, cat, ref)
    h = np.median(np.sort(pdist(H, R), 1)[:, 4]) * 0.5 + 1e-9; X, I = [], []
    for s in (2 * b, 2 * b + 1):                       # two random halves of the rows
        q = np.random.default_rng(700 + b).permutation(len(P)); q = q[:n] if s % 2 == 0 else q[n:2 * n]; T = P[q]; M = Mosaic(seed=s).fit(T, cat); G = groups(M.order, M.parent, M.tree_delta, int(len(cat) * 0.25)); cR = counts(Z.agree(Q, Z(rf)), G); r = []
        for g, c in SET:
            S = format_values(M.sample(n, seed=5000 + s, g=g, cap=c), T, cat); D = pdist(H, onehot(S, cat, ref)); r.append([-np.log(D.min(1) + 0.01), np.log(np.exp(-0.5 * (D / h) ** 2).mean(1) + 1e-12), linked_score(counts(Z.agree(Q, Z(S)), G), n, cR, len(rf))])
        X.append(np.array(r, np.float32)); m = np.zeros(len(P), bool); m[q] = True; I.append(m)
    np.savez_compressed(f + ".tmp.npz", X=np.array(X), member=np.array(I)); os.replace(f + ".tmp.npz", f)


# ------------------------------------------------------------------------------------------------ one synthetic row for each training row
class Traced(Mosaic):
    """Mosaic with the mean squared distance between a synthetic row and a new ancestor in the most strongly associated earlier columns."""
    def _cross(self, j, M, mu, ctx, used, z, ix, rng):
        a = super()._cross(j, M, mu, ctx, used, z, ix, rng); info = -0.5 * np.log(1 - np.minimum(self.rho[j] ** 2, 0.9999)); top = sorted(M["prev"], key=lambda k: -info[k])[:3]
        w = {k: max(info[k], 1e-6) / (info[top].sum() + 1e-6) for k in top}; self.trace.append(np.mean(sum(((ctx[k][ix] - self.G[k][a]) ** 2).sum(1) * w[k] for k in top))); return a


def equalsize(a):
    d, n, k = a; f = f"{OUT}/equalsize_{d}_{n}_{k.replace(' ', '-')}.json"
    if os.path.exists(f):
        return
    A, te, rf, cat, _ = load(d, 10, 1000 if n <= 1000 else n); tr, te, rf = A[:n], te[:1000], rf[:1000]; ok = tr.std(0) > 0; tr, te, rf, cat = tr[:, ok], te[:, ok], rf[:, ok], cat[ok]; q = {}
    if k == "Mosaic":
        M = Traced(seed=10); M.trace = []; S = M.fit(tr, cat).sample(n); q["distance"] = float(np.mean(M.trace))
    else:
        S = ALL[k](tr, cat, n, 10)
    at, t = attacks(format_values(S, tr, cat), tr, te, rf, cat, np.r_[tr, te, rf], 10); q.update(did=d, n=n, method=k, membership=max(max(at.values()), 0.5), tpr1=t); keep(f, q)


# ------------------------------------------------------------------------------------------------ additional scores
def stored(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    f = f"{OUT}/stored_{d}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); ref = np.r_[tr, te, rf]; Z = Scale(rf, cat); T, H = Z(tr), Z(te); b, s, _ = regression(tr, cat, ref); sig = np.abs(b) > 1.96 * s; out = {}
    for k in ["Mosaic"] + OTHERS + ["Real rows"]:
        S = rf if k == "Real rows" else np.load(path(d, 10, k))["S"]; V = Z(S); q = {}
        q["shared"] = [float(Z.agree(x, V).mean(0).max(1).mean()) for x in (T, H)]                                      # agreement with the most similar synthetic row
        b2, s2, _ = regression(S, cat, ref); g2 = np.abs(b2) > 1.96 * s2; q["effects"] = [int(sig.sum()), int((sig & g2 & (np.sign(b) == np.sign(b2))).sum()), int((~sig).sum()), int((~sig & g2).sum())]
        m = min(len(S), len(te)); X = np.r_[raw_onehot(te[:m], cat, ref), raw_onehot(S[:m], cat, ref)]; X = np.clip(StandardScaler().fit_transform(X), -6, 6); y = np.r_[np.zeros(m), np.ones(m)]
        X2 = np.concatenate([X] + [X[:, i:i + 1] * X[:, i:] for i in range(X.shape[1])], 1) if X.shape[1] <= 60 else np.c_[X, X ** 2]; fold = np.random.default_rng(3).permutation(2 * m) % 5; p = np.zeros((3, 2 * m))
        for i in range(5):
            a = fold != i
            for c, (cl, W) in enumerate(((LogisticRegression(C=0.05, max_iter=300), X2), (KNeighborsClassifier(15), X), (MLPClassifier((64,), alpha=1e-2, max_iter=120, early_stopping=True, random_state=0), X))):
                p[c, ~a] = cl.fit(W[a], y[a]).predict_proba(W[~a])[:, 1]
        q["classifiers"] = [float(0.5 + abs(auc(y, v) - 0.5)) for v in p]; out[k] = q
    keep(f, out)


def real(d):
    f = f"{OUT}/real_{d}.json"
    if not os.path.exists(f):
        tr, te, rf, cat, _ = load(d, 10); keep(f, evaluate(rf, tr, te, rf, cat, 10))


def more(a):
    """Scores of all generators on the eight additional datasets."""
    d, k = a; f = f"{OUT}/more_{d}_{k.replace(' ', '-')}.json"
    if os.path.exists(f):
        return
    tr, te, rf, cat, _ = load(d, 10); g = path(d, 10, k)
    if k == "Mosaic" and not os.path.exists(g):
        t = time.time(); M = Mosaic(seed=10).fit(tr, cat); S = format_values(M.sample(len(te)), tr, cat); np.savez_compressed(g, S=S, sec=time.time() - t, ancestry=M.ancestry)
    if os.path.exists(g):
        q = evaluate(np.load(g)["S"], tr, te, rf, cat, 10); q.update(did=d, seed=10, n=1000, method=k); keep(f, q)


def go(a):
    import warnings
    warnings.filterwarnings("ignore"); st, x = a; t = time.time()
    try:
        globals()[st](x); print(st, x, f"{time.time() - t:.0f}s", flush=True)
    except Exception as e:
        print("FAILED", st, x, f"{type(e).__name__}: {str(e)[-500:]}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); st = sys.argv[1]; T = DEVELOPMENT + EVALUATION
    J = {"linked_groups": T, "additional_data": [(d, b) for b in range(32) for d in EVALUATION], "equalsize": [(d, n, k) for k in ("Mosaic", "synthpop", "Gaussian copula", "ARF") for n in SIZES for d in SIZE_DATASETS], "stored": T, "real": T, "more": [(d, k) for d in ADDITIONAL for k in ["Mosaic"] + OTHERS]}[st]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2, maxtasksperchild=4) as p:
        p.map(go, [(st, x) for x in J], chunksize=1)
