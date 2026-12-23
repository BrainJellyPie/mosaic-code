"""Detection AUC of Mosaic at the membership AUC of every other generator, and scores for different bandwidths."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
T = DEVELOPMENT + EVALUATION; B = benchmark(T); M, V = B["methods"], B["values"]
W = folder("sweep"); W = W[W.seed == 10]; W["gv"] = W.g.astype(float)
K = pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{RES}/supplementary/bandwidth_*.json")]); A = folder("ablation"); A = A[A.seed == 10]
TEMPS = sorted(K.temp.unique()); assert (K.groupby("temp").did.nunique() == 24).all(), K.groupby("temp").did.nunique()
def path_(d):
    a = W[(W.did == d) & (W.cap == 1) & (W.gv <= 1)].sort_values("gv")[["membership", "detection"]].to_numpy(); b = A[(A.did == d) & (A.variant == "full method")][["membership", "detection"]].to_numpy()
    c = K[K.did == d].sort_values("temp")[["membership", "detection"]].to_numpy(); e = A[(A.did == d) & (A.variant == "random ancestors")][["membership", "detection"]].to_numpy()
    return np.r_[a, b, c, e]
rows, out = [], {}
PT = {d: path_(d) for d in T}
for i in np.argsort(B["average_rank"].mean(0)):
    if i == 0:
        continue
    g, m = [], []
    for t, d in enumerate(T):
        x = np.minimum.accumulate(PT[d][:, 0]); v = V[t, i, 6]
        if v >= x[-1]:
            m.append(np.interp(v, x[::-1], PT[d][::-1, 1])); g.append(V[t, i, 0])
    g, m = np.array(g), np.array(m); p = wilcoxon(g - m).pvalue if len(g) > 5 else np.nan
    out[M[i]] = dict(n=len(g), generator=float(g.mean()), mosaic=float(m.mean()), lower=int((m < g).sum()), p=float(p))
h = holm([v["p"] for v in out.values()])
def pv(p):
    if not np.isfinite(p): return ""
    if p >= 0.01: return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    e = int(np.floor(np.log10(p))); m = round(p / 10 ** e, 1)
    if m >= 10: m, e = m / 10, e + 1
    return f"{p:.4f}" if e >= -3 else f"${m:.1f}\\times10^{{{e}}}$"
for (k, v), q in zip(out.items(), h):
    v["holm"] = float(q); rows.append([k, v["n"], f"{v['generator']:.3f}", f"{v['mosaic']:.3f}", v["lower"], pv(q)]); print(rows[-1])
kr = []
for lab, S in [("0.3", A[A.variant == "full method"])] + [(f"{t:g}", K[K.temp == t]) for t in TEMPS] + [("Random", A[A.variant == "random ancestors"])]:
    q = S[KEYS + ["tpr1"]].mean() if "tpr1" in S else S[KEYS].mean(); kr.append([lab] + [f"{q[k]:.3f}" for k in KEYS] + [f"{100 * q['tpr1']:.1f}"]); print(kr[-1])
json.dump(dict(equal=rows, rows=kr, detail=out), open(f"{RES}/supplementary/equal.json", "w"), indent=1)
