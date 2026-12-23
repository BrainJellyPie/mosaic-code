"""The seven scores of a synthetic dataset. Lower values are better.

realism: detection AUC, column error, pair error. utility: prediction loss, regression loss. privacy: copying score, membership AUC."""
import warnings

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import ks_2samp, rankdata
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
KEYS = ["detection", "column_error", "pair", "prediction", "regression_loss", "copying", "membership"]
FAMILY = {"detection": "realism", "column_error": "realism", "pair": "realism", "prediction": "utility", "regression_loss": "utility", "copying": "privacy", "membership": "privacy"}


def auc(y, p):
    r = rankdata(p); a = np.asarray(y) == 1
    return (r[a].sum() - a.sum() * (a.sum() + 1) / 2) / (a.sum() * (~a).sum())


def onehot(X, cat, ref):
    """Ranks of continuous columns and indicators of categorical columns, the space of all distances."""
    P = []
    for j in range(X.shape[1]):
        if cat[j]:
            P.append((X[:, j:j + 1] == np.unique(ref[:, j])).astype(float) * 0.7071)
        else:
            s = np.sort(ref[:, j])
            P.append(((np.searchsorted(s, X[:, j], "left") + np.searchsorted(s, X[:, j], "right")) / 2 / len(s))[:, None])
    return np.concatenate(P, 1)


def raw_onehot(X, cat, ref):
    return np.concatenate([X[:, ~cat]] + [(X[:, j:j + 1] == np.unique(ref[:, j])).astype(float) for j in np.where(cat)[0]], 1)


def pdist(A, B):
    return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0))


def detection(S, H, cat, ref, seed):
    m = min(len(S), len(H)); S, H = S[:m], H[:m]
    O = raw_onehot(np.r_[H, S], cat, ref).astype(np.float32)
    y = np.r_[np.zeros(m), np.ones(m)]
    f = np.random.default_rng(seed).permutation(2 * m) % 5
    p, q = np.zeros(2 * m), np.zeros(2 * m)
    for k in range(5):
        a = f != k
        p[~a] = LGBMClassifier(n_estimators=150, learning_rate=0.06, num_leaves=15, min_child_samples=8, n_jobs=1, verbose=-1, random_state=k).fit(O[a], y[a]).predict_proba(O[~a])[:, 1]
        q[~a] = RandomForestClassifier(200, min_samples_leaf=2, max_features=0.35, n_jobs=1, random_state=k).fit(O[a], y[a]).predict_proba(O[~a])[:, 1]
    a, b = auc(y, p), auc(y, q)
    return a, b


def column_error(S, H, cat, ref):
    return float(np.mean([0.5 * sum(abs((S[:, j] == u).mean() - (H[:, j] == u).mean()) for u in np.unique(ref[:, j])) if cat[j]
                          else ks_2samp(S[:, j], H[:, j]).statistic for j in range(S.shape[1])]))


def pair(S, H, cat, ref):
    w = np.concatenate([np.full(len(np.unique(ref[:, j])) if cat[j] else 1, j) for j in range(len(cat))])
    a, b = onehot(S, cat, ref), onehot(H, cat, ref)
    with np.errstate(all="ignore"):
        A, B = np.nan_to_num(np.corrcoef(a.T)), np.nan_to_num(np.corrcoef(b.T))
    return float(np.abs(A - B)[w[:, None] != w[None]].mean())


def prediction(S, tr, te, cat, ref):
    enc = lambda X: raw_onehot(X[:, :-1], cat[:-1], ref[:, :-1])
    if cat[-1]:
        L = np.unique(ref[:, -1])
        c = L[np.argmin([(ref[:, -1] == l).mean() for l in L])] if len(L) == 2 else L[np.argmax([(ref[:, -1] == l).mean() for l in L])]

        def sc(X):
            y = (X[:, -1] == c).astype(int)
            if y.min() == y.max():
                return 0.5
            return auc((te[:, -1] == c).astype(int), LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=10, min_child_samples=10, n_jobs=1, verbose=-1).fit(enc(X), y).predict_proba(enc(te))[:, 1])
    else:
        def sc(X):
            p = LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=10, min_child_samples=10, n_jobs=1, verbose=-1).fit(enc(X), X[:, -1]).predict(enc(te))
            return max(0.0, 1 - ((te[:, -1] - p) ** 2).mean() / te[:, -1].var())
    return sc(S), sc(tr)


def regression(X, cat, ref):
    """Regression coefficients of the target on all other columns, with standard errors."""
    P, nm = [], []
    for j in range(X.shape[1] - 1):
        if cat[j]:
            u, c = np.unique(ref[:, j], return_counts=True)
            for v in [v for v, k in zip(u, c) if k >= 0.05 * len(ref)][1:]:
                P.append((X[:, j] == v).astype(float)); nm.append((j, float(v)))
        else:
            s = ref[:, j].std() + 1e-12
            P.append((X[:, j] - ref[:, j].mean()) / s); nm.append((j, None))
    Z = np.c_[np.ones(len(X)), np.stack(P, 1)]
    if cat[-1]:
        L = np.unique(ref[:, -1]); c = L[np.argmin([(ref[:, -1] == l).mean() for l in L])] if len(L) == 2 else L[np.argmax([(ref[:, -1] == l).mean() for l in L])]
        y = (X[:, -1] == c).astype(float)
        b = np.zeros(Z.shape[1]); R = 1.0 * np.eye(Z.shape[1]); R[0, 0] = 1e-3
        for _ in range(40):
            p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
            H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
            s = np.linalg.solve(H, Z.T @ (y - p) - R @ b); b = b + np.clip(s, -3, 3)
            if np.abs(s).max() < 1e-7:
                break
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    else:
        y = (X[:, -1] - ref[:, -1].mean()) / ref[:, -1].std()
        H = np.linalg.inv(Z.T @ Z + 1.0 * np.eye(Z.shape[1])); b = H @ (Z.T @ y)
        se = np.sqrt(np.diag(H) * ((y - Z @ b) ** 2).sum() / max(len(y) - Z.shape[1], 1))
    return b[1:], se[1:], nm


def regression_loss(S, tr, cat, ref):
    """One minus the mean overlap of the 95% confidence intervals."""
    b, s, _ = regression(tr, cat, ref); c, t, _ = regression(S, cat, ref)
    lo, hi = np.maximum(b - 1.96 * s, c - 1.96 * t), np.minimum(b + 1.96 * s, c + 1.96 * t)
    w = np.maximum(hi - lo, 0)
    return float(np.mean(0.5 * (w / (3.92 * s) + w / (3.92 * t))))


def attacks(S, tr, te, rf, cat, ref, seed=0, full=False):
    """Four membership attacks with the synthetic rows and the reference rows."""
    Z, T, H, R = (onehot(x, cat, ref) for x in (S, tr, te, rf))
    Q = np.r_[T, H]; y = np.r_[np.ones(len(T)), np.zeros(len(H))]
    dS, dR = pdist(Q, Z), pdist(Q, R)
    a, b = np.sort(dS, 1), np.sort(dR, 1)
    sc = {"nearest": -a[:, 0], "calibrated": b[:, 0] - a[:, 0]}
    h = np.median(b[:, 4]) * 0.5 + 1e-9
    kde = lambda D: np.log(np.exp(-0.5 * (D / h) ** 2).mean(1) + 1e-30)
    sc["density ratio"] = kde(dS) - kde(dR)
    m = min(len(Z), len(R))
    O = raw_onehot(np.r_[S[:m], rf[:m], tr, te], cat, ref).astype(np.float32)
    sc["classifier"] = LGBMClassifier(n_estimators=100, learning_rate=0.06, num_leaves=15, min_child_samples=5, n_jobs=1, verbose=-1, random_state=seed).fit(O[:2 * m], np.r_[np.ones(m), np.zeros(m)]).predict_proba(O[2 * m:])[:, 1]
    out = {k: float(auc(y, v)) for k, v in sc.items()}
    if full:
        return out, sc, y
    k = max(1, int(0.01 * len(H)))
    tpr = max(float((v[y == 1] > np.sort(v[y == 0])[-k]).mean()) for v in (sc["nearest"], sc["calibrated"], sc["density ratio"]))
    return out, tpr


def copying(S, tr, te, cat, ref):
    Z, T, H = (onehot(x, cat, ref) for x in (S, tr, te))
    a, b = pdist(Z, T).min(1), pdist(Z, H).min(1)
    return float((a < b - 1e-9).mean() + 0.5 * (np.abs(a - b) <= 1e-9).mean()), float((a < 1e-9).mean())


def evaluate(S, tr, te, rf, cat, seed=0, fast=False):
    S = np.asarray(S, float); S = S[np.isfinite(S).all(1)][:len(te)]
    ref = np.r_[tr, te, rf]
    d1, d2 = detection(S, te, cat, ref, seed)
    ut, rl = prediction(S, tr, te, cat, ref)
    cp, ex = copying(S, tr, te, cat, ref)
    at, tpr = attacks(S, tr, te, rf, cat, ref, seed)
    return dict(det_boost=float(d1), det_forest=float(d2), detection=float(0.5 + max(abs(d1 - 0.5), abs(d2 - 0.5))), column_error=column_error(S, te, cat, ref), pair=pair(S, te, cat, ref),
                prediction=float(max(rl - ut, 0)), pred_syn=float(ut), pred_real=float(rl), regression_loss=1 - regression_loss(S, tr, cat, ref),
                copying=max(cp, 0.5), copy_raw=cp, exact=ex, membership=float(max(max(at.values()), 0.5)), attacks=at, tpr1=tpr, rows=len(S))
