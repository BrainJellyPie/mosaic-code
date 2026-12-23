"""Attack with additional synthetic datasets. Every synthetic dataset is the target once, and the other datasets provide the distributions of the scores with and without each person."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
from metrics import auc
F = f"{RES}/additional"; use = [b for b in range(64) if all(os.path.exists(f"{F}/additional_data_{d}_{b}.npz") for d in EVALUATION)]; print("synthetic datasets for each dataset:", 2 * len(use))
LAB = ["$g=0$", "$g=1/4$", "$g=1$", "$g=\\infty$", "$g=1$, $c=1/4$"]
rate = lambda y, v, a: float((v[y] > np.sort(v[~y])[-max(1, int(a * (~y).sum()))]).mean())
A = np.zeros((len(EVALUATION), 5, 4)); S1 = np.zeros((len(EVALUATION), 5, 4))
for t, d in enumerate(EVALUATION):
    Q = [np.load(f"{F}/additional_data_{d}_{b}.npz") for b in use]; X = np.concatenate([q["X"] for q in Q]).astype(float); Y = np.concatenate([q["member"] for q in Q]); n = len(X)       # synthetic datasets x values of g and c x scores x rows
    used = Y.any(0); X, Y = X[..., used], Y[:, used]; W = Y[:, None, None, :]
    si, so, ni, no = (X * W).sum(0), (X * ~W).sum(0), Y.sum(0), (~Y).sum(0); qi, qo = ((X ** 2) * W).sum(0), ((X ** 2) * ~W).sum(0); r = []
    for k in range(n):                       # without the target dataset
        m = Y[k]; a, b = si - X[k] * m, so - X[k] * ~m; ka, kb = np.maximum(ni - m, 1), np.maximum(no - ~m, 1); mi, mo = a / ka, b / kb
        v = ((qi - X[k] ** 2 * m - ka * mi ** 2) + (qo - X[k] ** 2 * ~m - kb * mo ** 2)).sum(-1, keepdims=True) / (len(m) * (n - 1) - 2 * len(m)) + 1e-9       # common variance of a score
        L = (((X[k] - mo) ** 2 - (X[k] - mi) ** 2) / (2 * v)).sum(1)
        r.append([[auc(m, L[g]), rate(m, L[g], 0.01), rate(m, L[g], 0.001), max(auc(m, X[k][g, c]) for c in range(3))] for g in range(5)])
    A[t] = np.mean(r, 0); print(NAME[d], A[t].round(3).tolist())
M = A.mean(0); print(M.round(4)); rows = [[LAB[g], f"{M[g, 0]:.3f}", f"{100 * M[g, 1]:.1f}", f"{100 * M[g, 2]:.1f}", f"{M[g, 3]:.3f}"] for g in range(5)]
json.dump(dict(rows=rows, tables=2 * len(use), detail=A.tolist()), open(f"{F}/additional_data_attack.json", "w"), indent=1)
