"""The public datasets (OpenML) and their random division into training, unseen and reference rows."""
import json
import os

import numpy as np
import pandas as pd

CACHE = os.environ.get("MOSAIC_DATA", os.path.join(os.path.relpath(os.path.dirname(os.path.abspath(__file__))), "..", "data"))
DEVELOPMENT = [31, 37, 1590, 40701, 1120, 44956, 44977, 44993, 42477, 44959, 1489, 44983]            # development datasets
EVALUATION = [1461, 151, 45547, 42193, 42178, 45060, 42712, 44979, 44989, 44984, 44978, 4541]       # evaluation datasets
ADDITIONAL = [44973, 44964, 45012, 1471, 44980, 44971, 43672, 44963]                            # additional datasets
NAME = {31: "German credit", 37: "Pima diabetes", 1590: "Adult census", 40701: "Phone churn", 1120: "Gamma telescope", 44956: "Abalone",
        44977: "California homes", 44993: "Health insurance", 42477: "Card default", 44959: "Concrete", 1489: "Phoneme", 44983: "Miami homes",
        1461: "Bank marketing", 151: "Electricity", 45547: "Cardiovascular", 42193: "COMPAS", 42178: "Telco churn", 45060: "Online shoppers",
        42712: "Bike sharing", 44979: "Diamonds", 44989: "King County homes", 44984: "CPS wages", 44978: "CPU activity", 4541: "Hospital diabetes",
        44973: "Grid stability", 44964: "Superconductors", 45012: "Football players", 1471: "EEG eye state", 44980: "Robot arm", 44971: "White wine", 43672: "Heart disease", 44963: "Protein structure"}
# identifiers and columns from which the target can be calculated
DROP = {1120: ["ID"], 42477: ["id"], 40701: ["phone_number"], 45547: ["id"], 42178: ["customerID"], 42712: ["casual", "registered"],
        4541: ["encounter_id", "patient_nbr"], 44989: ["id"]}
MAXCOL = 24


def raw(did):
    D = pd.read_parquet(f"{CACHE}/{did}.parquet")
    m = json.load(open(f"{CACHE}/{did}.json"))
    return D.drop(columns=[c for c in DROP.get(int(did), []) if c in D.columns]), m


def load(did, seed, n=1000, parts=3):
    """Training, unseen and reference rows with categories as codes, the indicator of categorical columns and the names of the columns. The last column is the target."""
    D, m = raw(did)
    D = D.dropna()
    D = D.sample(min(len(D), parts * n), random_state=1000 + seed).reset_index(drop=True)
    t = m["target"]
    cols = [c for c in D.columns if c != t and D[c].astype(str).nunique() > 1][:MAXCOL] + [t]
    X, cat, names = [], [], []
    for c in cols:
        s = D[c]
        num = pd.api.types.is_numeric_dtype(s) and s.dtype.name != "category"
        if not num:
            v = pd.to_numeric(s.astype(str), errors="coerce")
            if v.notna().all() and v.nunique() > 12:
                s, num = v, True
        if num and s.nunique() > 2:
            X.append(s.to_numpy(float)); cat.append(False)
        else:
            k = s.astype(str)
            top = k.value_counts().index[:12]
            X.append(k.where(k.isin(top), "other").astype("category").cat.codes.to_numpy(float)); cat.append(True)
        names.append(c)
    X, cat = np.stack(X, 1), np.array(cat)
    h = len(X) // parts
    keep = [j for j in range(X.shape[1]) if X[:h, j].std() > 0]
    return X[:h][:, keep], X[h:2 * h][:, keep], X[2 * h:3 * h][:, keep], cat[keep], [names[j] for j in keep]
