"""Exposure predicted from the linkage map and the calibration curve of the 12 development datasets.
The curve contains the share of exposed training rows in ten groups of the maximum contribution. The ancestry of a dataset is simulated from the linkage map, g, c and the number of released rows."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import *
from mosaic import exposure, largest_share, n_ancestors
G = [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, np.inf]; nm = lambda g: "inf" if np.isinf(g) else f"{g:g}"
EDGE = np.r_[-1e-9, np.arange(0.1, 1.001, 0.1)]; group = lambda x: np.clip(np.digitize(x, EDGE + 1e-9) - 1, 0, 9)


def exposed(P):
    """Training rows exposed at a false alarm rate of 1% by the attack with the highest share."""
    y = P["y"]; n = int(y.sum()); r = max(1, int(0.01 * (len(y) - n))); H = [P[a][:n] > np.sort(P[a][n:])[-r] for a in ("nearest", "calibrated", "density_ratio")]
    return H[int(np.argmax([h.mean() for h in H]))]


def ancestry(d, g, c, m, seed):
    """Simulated ancestry of m rows from the linkage map."""
    q = np.load(f"{RES}/shared_ancestry/{d}.npz"); o, p, D = q["order"], q["parent"], q["delta"]; k = len(o); n = len(np.load(f"{RES}/row_scores/{d}_10_1_1.npz")["exposure"]); most = max(int(np.floor(c * k + 1e-9)), 1)
    r = np.random.default_rng(seed); L = np.zeros((m, k), int); L[:, o[0]] = np.concatenate([r.permutation(n) for _ in range(-(-m // n))])[:m]
    for a, j in enumerate(o[1:], 1):
        z = L[:, p[j]]; stay = (r.random(m) < (np.exp(-g * D[j, p[j]]) if np.isfinite(g) else 0.0)) & ((L[:, o[:a]] == z[:, None]).sum(1) < most)
        new = r.integers(0, n, m)
        while (used := (L[:, o[:a]] == new[:, None]).any(1) & ~stay).any():      # every crossover selects a new ancestor
            new[used] = r.integers(0, n, int(used.sum()))
        L[:, j] = np.where(stay, z, new)
    return L, n


if __name__ == "__main__":
    Q = [np.load(f"{RES}/row_scores/{d}_10_{nm(g)}_1.npz") for d in DEVELOPMENT for g in G]
    E, H = np.concatenate([q["exposure"] for q in Q]), np.concatenate([exposed(q) for q in Q]).astype(float); curve = np.array([H[group(E) == i].mean() for i in range(10)])

    def predict(d, g, c, ratio=1, rep=5):
        out = []
        for s in range(rep):
            n = len(np.load(f"{RES}/row_scores/{d}_10_1_1.npz")["exposure"]); L, n = ancestry(d, g, c, int(round(ratio * n)), s); out.append(curve[group(exposure(L, n))].mean())
        return float(np.mean(out))
    W = folder("sweep"); W["gv"] = W.g.astype(float); S = [(g, 1.0) for g in G] + [(1.0, c) for c in (0.15, 0.25, 0.35, 0.5)]
    R = pd.DataFrame([(d, g, c, predict(d, g, c)) for d in DEVELOPMENT + EVALUATION for g, c in S], columns=["did", "gv", "cap", "pred"]); A = W.merge(R, on=["did", "gv", "cap"]); N = A[A.did.isin(EVALUATION)]
    rows = N.groupby(["gv", "cap"])[["pred", "tpr1"]].mean().reset_index(); print(rows.round(4).to_string())
    st = {}
    for k, a in (("all", N), ("without copies", N[N.gv > 0])):
        z = a.groupby(["did", "gv", "cap"])[["pred", "tpr1"]].mean(); st[k] = dict(n=len(z), r=float(np.corrcoef(z.pred, z.tpr1)[0, 1]), rmse=float(np.sqrt(((z.pred - z.tpr1) ** 2).mean())), mean_error=float((z.pred - z.tpr1).mean()), mae=float((z.pred - z.tpr1).abs().mean()))
    print(st)
    X = pd.DataFrame([q for f in glob.glob(f"{RES}/release/*.json") for q in json.load(open(f))]); X = X[X.did.isin(EVALUATION)]; X["gv"] = X.g.astype(float)
    X["pred"] = [predict(d, g, c, r, 2) for d, g, c, r in zip(X.did, X.gv, X.cap, X.ratio)]; rel = X.groupby(["gv", "cap", "ratio"])[["pred", "tpr1"]].mean().reset_index(); print(rel.pivot_table(index=["gv", "cap"], columns="ratio", values=["pred", "tpr1"]).round(3).to_string())
    # simulated and observed ancestry for g = 1 and c = 0.25
    cap = []
    for d in DEVELOPMENT + EVALUATION:
        L = np.load(os.path.join(HERE, "..", "samples", f"{d}_10_1000_Mosaic.npz"))["ancestry"]; M = np.concatenate([ancestry(d, 1.0, 0.25, len(L), 50 + s)[0] for s in range(10)]); cap.append((float(n_ancestors(M).mean()), float(n_ancestors(L).mean()), float(largest_share(M).mean()), float(largest_share(L).mean())))
    cap = np.array(cap); print("cap: ancestors predicted, observed, largest share predicted, observed", cap.mean(0).round(4), "mean abs difference", np.abs(cap[:, 0] - cap[:, 1]).mean().round(4), np.abs(cap[:, 2] - cap[:, 3]).mean().round(4))
    pts = A.groupby(["did", "gv", "cap"])[["pred", "tpr1"]].mean().reset_index(); f = lambda t: [["inf" if v == np.inf else float(v) for v in r] for r in t.to_numpy()]
    json.dump(dict(curve=curve.tolist(), rows=f(rows), stat=st, release=f(rel), points=f(pts), cap=cap.tolist()), open(f"{RES}/additional/prediction.json", "w"), indent=1)
