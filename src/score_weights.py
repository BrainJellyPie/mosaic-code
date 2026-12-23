"""Mean ranks of the generators for different weights of the seven scores."""
import json
from analysis import *
out = {}
for nm, T in (("24 datasets", DEVELOPMENT + EVALUATION), ("12 evaluation datasets", EVALUATION)):
    B = benchmark(T); R, M = B["ranks"], B["methods"]; fam = np.stack([R[:, :, :3].mean(2), R[:, :, 3:5].mean(2), R[:, :, 5:].mean(2)], 2)
    for w, W in (("seven scores equal", None), ("three families equal", (1, 1, 1)), ("privacy twice", (1, 1, 2)), ("utility and privacy only", (0, 1, 1)), ("privacy only", (0, 0, 1)), ("realism only", (1, 0, 0)), ("utility only", (0, 1, 0))):
        a = R.mean(2) if W is None else (fam * np.array(W)).sum(2) / sum(W); p = holm([wilcoxon(a[:, i] - a[:, 0]).pvalue if np.abs(a[:, i] - a[:, 0]).max() > 0 else 1 for i in range(1, len(M))]); o = np.argsort(a.mean(0))
        out[f"{nm}, {w}"] = dict(order=[(M[i], round(float(a[:, i].mean()), 2)) for i in o], place=int(np.where(o == 0)[0][0]) + 1, not_significant=[M[i] for i in range(1, len(M)) if p[i - 1] >= 0.05])
        print(nm, "|", w, "| place", out[f"{nm}, {w}"]["place"], [(M[i], round(float(a[:, i].mean()), 2)) for i in o[:4]], "Mosaic", round(float(a[:, 0].mean()), 2), "| Holm P >= 0.05:", out[f"{nm}, {w}"]["not_significant"])
json.dump(out, open(f"{RES}/weights.json", "w"), indent=1)
