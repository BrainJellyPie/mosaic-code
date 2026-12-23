"""Synthetic datasets of the 14 other generators.
Usage: generate_comparison.py SPLITS [GENERATORS|statistical|learned|all] [DATASETS|all] [TRAINING ROWS]"""
import multiprocessing as mp
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.relpath(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE)
from public_datasets import DEVELOPMENT, NAME, EVALUATION, load

OUT = os.path.join(HERE, "..", "samples"); LIMIT = int(os.environ.get("MOSAIC_LIMIT", 900))
STATISTICAL = ["synthpop", "ARF", "SMOTE", "Gaussian copula", "Bayesian network"]
LEARNED = ["TabularARGN", "TVAE", "CTGAN", "UnmaskingTrees", "TabDDPM", "ForestFlow", "NRGBoost", "TabSyn", "TabDiff"]


def path(did, seed, k, n=1000):
    return os.path.join(OUT, f"{did}_{seed}_{n}_{k.replace(' ', '-')}.npz")


def one(did, seed, k, n, f):
    from generators import ALL, format_values
    try:
        tr, te, rf, cat, _ = load(did, seed, n)
        t = time.time(); S = ALL[k](tr, cat, len(te), seed); t = time.time() - t
        S = format_values(S, tr, cat)
        assert S.shape == te.shape and np.isfinite(S).all(), f"shape {S.shape}"
        np.savez_compressed(f + ".tmp.npz", S=S, sec=t); os.replace(f + ".tmp.npz", f)
    except Exception as e:
        open(f + ".error", "w").write(f"{type(e).__name__}: {str(e)[-1000:]}".replace(os.getcwd() + os.sep, ""))
    os._exit(0)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    seeds = [int(s) for s in sys.argv[1].split(",")]
    M = sys.argv[2] if len(sys.argv) > 2 else "all"; M = {"statistical": STATISTICAL, "learned": LEARNED, "all": STATISTICAL + LEARNED}.get(M) or M.split(",")
    T = sys.argv[3] if len(sys.argv) > 3 else "all"; T = DEVELOPMENT + EVALUATION if T == "all" else [int(x) for x in T.split(",")]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    for s in seeds:
        for k in M:
            for d in T:
                f = path(d, s, k, n)
                if os.path.exists(f) or os.path.exists(f + ".error"):
                    continue
                try:
                    os.close(os.open(f + ".lock", os.O_CREAT | os.O_EXCL))
                except FileExistsError:
                    continue
                if k == "ForestFlow":  # number of noise samples for each training row
                    os.environ["MOSAIC_FF_K"] = "4" if d in (1590, 45060, 4541) else "10"
                t = time.time(); p = mp.get_context("spawn").Process(target=one, args=(d, s, k, n, f)); p.start(); p.join(LIMIT)
                if p.is_alive():
                    p.terminate(); p.join(); open(f + ".error", "w").write("time limit")
                os.remove(f + ".lock")
                print(s, k, NAME[d], "ok" if os.path.exists(f) else "ERROR " + open(f + ".error").read()[-160:].replace("\n", " "), f"{time.time() - t:.0f}s", flush=True)
