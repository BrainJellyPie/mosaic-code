"""Summary of the scores over datasets, ranks and statistical tests. The dataset is the unit of analysis."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from metrics import FAMILY, KEYS
from public_datasets import DEVELOPMENT, NAME, EVALUATION
RES = os.path.join(HERE, "..", "results")
OTHERS = ["synthpop", "Gaussian copula", "Bayesian network", "SMOTE", "ARF", "UnmaskingTrees", "ForestFlow", "NRGBoost", "CTGAN", "TVAE", "TabDDPM", "TabSyn", "TabDiff", "TabularARGN"]


def scores(n=1000):
    return pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{RES}/scores/*_{n}_*.json")])


def folder(k):
    return pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{RES}/{k}/*.json")])


def cube(R, methods, tables, keys=KEYS):
    """Scores in an array, datasets x generators x scores, averaged over splits."""
    g = R.groupby(["did", "method"])[keys].mean()
    return np.array([[[g.loc[(d, m), k] if (d, m) in g.index else np.nan for k in keys] for m in methods] for d in tables], float)


def ranks(C):
    """Rank of every generator on every dataset and score, with mean ranks for equal values."""
    out = np.full(C.shape, np.nan)
    for i in range(C.shape[0]):
        for k in range(C.shape[2]):
            ok = np.isfinite(C[i, :, k]); out[i, ok, k] = rankdata(np.round(C[i, ok, k], 6))
    return out


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty(len(p)); c = 0
    for i, k in enumerate(o):
        c = max(c, min(1, p[k] * (len(p) - i))); a[k] = c
    return a


def benchmark(tables, split=10, methods=None):
    """Comparison of all generators on one split."""
    R = scores(); R = R[(R.seed == split)]
    M = ["Mosaic"] + [m for m in (methods or OTHERS)]
    C = cube(R, M, tables); r = ranks(C); avg = r.mean(2)
    out = dict(methods=M, tables=list(tables), values=C, ranks=r, average_rank=avg)
    out["p_rank"] = [np.nan] + [wilcoxon(avg[:, i] - avg[:, 0]).pvalue for i in range(1, len(M))]
    out["p_detection"] = [np.nan] + [wilcoxon(C[:, i, 0] - C[:, 0, 0]).pvalue for i in range(1, len(M))]
    out["h_rank"], out["h_detection"] = np.r_[np.nan, holm(out["p_rank"][1:])], np.r_[np.nan, holm(out["p_detection"][1:])]
    out["wins_rank"] = [(avg[:, i] > avg[:, 0]).sum() for i in range(len(M))]
    out["wins_detection"] = [(C[:, i, 0] > C[:, 0, 0]).sum() for i in range(len(M))]
    out["sec"] = R.groupby("method").sec.mean().to_dict()
    return out


if __name__ == "__main__":
    np.set_printoptions(linewidth=220, precision=3, suppress=True)
    R = scores(); have = [m for m in OTHERS if (R[R.seed == 10].method == m).sum() == 24]
    for nm, T in (("all 24", DEVELOPMENT + EVALUATION), ("12 evaluation", EVALUATION), ("12 development", DEVELOPMENT)):
        B = benchmark(T, methods=have); print("\n==", nm)
        print(f"{'method':18s} " + " ".join(f"{k[:10]:>10s}" for k in KEYS) + f" {'rank':>6s} {'wins':>5s} {'Holm p':>8s} | det wins {'Holm p':>8s}")
        for i in np.argsort(B["average_rank"].mean(0)):
            print(f"{B['methods'][i]:18s} " + " ".join(f"{v:10.3f}" for v in B["values"][:, i].mean(0)) + f" {B['average_rank'][:, i].mean():6.2f} {B['wins_rank'][i]:5d} {B['h_rank'][i]:8.2g} | {B['wins_detection'][i]:5d} {B['h_detection'][i]:8.2g}")
