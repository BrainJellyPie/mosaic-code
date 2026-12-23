"""Scores of the synthetic datasets in the folder samples.
Usage: score_comparison.py [PROCESSES] [DATASETS|all]"""
import glob
import json
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from metrics import evaluate
from public_datasets import load

SAMP, RES = os.path.join(HERE, "..", "samples"), os.path.join(HERE, "..", "results", "scores")


def job(f):
    b = os.path.basename(f)[:-4]; did, seed, n, k = b.split("_", 3)
    o = os.path.join(RES, b + ".json")
    if os.path.exists(o):
        return
    tr, te, rf, cat, _ = load(int(did), int(seed), int(n))
    z = np.load(f)
    q = evaluate(z["S"], tr, te, rf, cat, int(seed))
    q.update(did=int(did), seed=int(seed), n=int(n), method=k.replace("-", " "), sec=float(z["sec"]), d=int(tr.shape[1]), n_train=len(tr))
    if "extra" in z.files:
        q.update(json.loads(str(z["extra"])))
    json.dump(q, open(o + ".tmp", "w")); os.replace(o + ".tmp", o)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    F = sorted(glob.glob(SAMP + "/*.npz")); T = sys.argv[2] if len(sys.argv) > 2 else "all"
    F = [f for f in F if (T == "all" or os.path.basename(f).split("_")[0] in T.split(",")) and ".tmp" not in f and not os.path.exists(os.path.join(RES, os.path.basename(f)[:-4] + ".json"))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        for i, _ in enumerate(p.imap_unordered(job, F)):
            pass
    print("scored", len(F))
