"""TabularARGN (package mostlyai-engine) for one dataset, called by generators.tabular_argn."""
import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL); torch.set_num_threads(1)
from mostlyai import engine

DEVICE = os.environ.get("MOSAIC_DEVICE", "cpu")
d, m, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
z = np.load(d + "/x.npz"); X, cat = z["X"], z["cat"]
D = pd.DataFrame({f"c{j}": (X[:, j].astype(int).astype(str) if cat[j] else X[:, j]) for j in range(X.shape[1])})
engine.set_random_state(seed)
W = d + "/ws"
enc = {f"c{j}": "TABULAR_CATEGORICAL" if cat[j] else ("TABULAR_NUMERIC_AUTO") for j in range(X.shape[1])}
engine.split(D, model_type="TABULAR", tgt_encoding_types=enc, workspace_dir=W)
engine.analyze(workspace_dir=W, value_protection=False)
engine.encode(workspace_dir=W)
engine.train(workspace_dir=W, device=DEVICE, enable_flexible_generation=False)
engine.generate(sample_size=m, workspace_dir=W, device=DEVICE)
S = pd.concat([pd.read_parquet(f) for f in sorted(__import__("glob").glob(W + "/SyntheticData/*.parquet"))]).reset_index(drop=True)
rng = np.random.default_rng(seed); out = np.zeros((len(S), X.shape[1])); miss = np.zeros(out.shape, bool)
for j in range(X.shape[1]):
    v = pd.to_numeric(S[f"c{j}"], errors="coerce").to_numpy(float).copy()
    b = ~np.isfinite(v); v[b] = rng.choice(X[:, j], b.sum()); out[:, j] = v; miss[:, j] = b
np.save(d + "/miss.npy", miss[:m]); np.save(d + "/s.npy", out[:m])
