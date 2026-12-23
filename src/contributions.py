"""Description of the datasets and contributions of single training rows for g = 1 and c = 0.25."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_datasets import DEVELOPMENT, EVALUATION, NAME, load, raw
from generate_comparison import path
from mosaic import exposure, n_ancestors
out = {}
print("dataset | id | source rows | columns | cont | cat | train rows | target | ")
E, A, W, Mx = [], [], [], []
for d in DEVELOPMENT + EVALUATION:
    D, m = raw(d); tr, te, rf, cat, nm = load(d, 10)
    z = np.load(path(d, 10, "Mosaic")); L = z["ancestry"]; n = len(tr)
    e = exposure(L, n); c = np.zeros(n)
    for r in L:
        c[np.unique(r)] += 1
    cells = np.bincount(L.ravel(), minlength=n) / L.size
    out[d] = dict(name=NAME[d], source_rows=len(D.dropna()), cols=len(cat), cont=int((~cat).sum()), cat=int(cat.sum()), n=n, target=nm[-1], url=m.get("url"), version=m.get("version"), licence=m.get("licence"), rows_per_person=float(c.mean()), rows_per_person_max=float(c.max()), exposure_max=float(e.max()), exposure_mean=float(e.mean()), cells_max=float(cells.max()), cells_mean=float(cells.mean()), anc=float(n_ancestors(L).mean()), contributing=float((c>0).mean()))
    q = out[d]; print(q["name"], d, q["source_rows"], q["cols"], q["cont"], q["cat"], n, q["target"], "| rows/person %.2f max %d, exposure max %.3f, largest share of all cells %.4f, ancestors %.2f, contributing rows %.3f" % (q["rows_per_person"], q["rows_per_person_max"], q["exposure_max"], q["cells_max"], q["anc"], q["contributing"]))
v = list(out.values())
print("mean rows per person", np.mean([x["rows_per_person"] for x in v]), "max", max(x["rows_per_person_max"] for x in v), "largest share of cells", max(x["cells_max"] for x in v), "mean", np.mean([x["cells_max"] for x in v]), "exposure max", max(x["exposure_max"] for x in v))
json.dump(out, open(os.path.join(os.path.relpath(os.path.dirname(os.path.abspath(__file__))), "..", "results", "contributions.json"), "w"), indent=1)
