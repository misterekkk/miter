"""Extra bit-identity configs for shared multiclass trees (the standard model_hashes.py has no
shared fit: its multiclass data have K = 3). Usage: python h_shared.py out.txt"""
import hashlib
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from miter import MiterClassifier

rng = np.random.default_rng(0)


def make(n, p, k, cats=0, missing=0.0):
    X = rng.random((n, p)) * 4 - 2
    if missing:
        X[rng.random(X.shape) < missing] = np.nan
    df = pd.DataFrame({f"x{i}": X[:, i] for i in range(p)})
    for j in range(cats):
        df[f"c{j}"] = pd.Categorical(rng.integers(0, 6 + 4 * j, size=n).astype(str))
    Z = np.nan_to_num(X)
    z = Z[:, 0] * 1.5 + Z[:, 1] * Z[:, 2] - Z[:, 3] + 0.5 * (rng.random(n) - 0.5)
    if cats:
        z = z + df["c0"].cat.codes.to_numpy() % 3 * 0.7
    y = np.digitize(z, np.quantile(z, np.linspace(0, 1, k + 1)[1:-1]))
    return df, y


DATA = {"k3": make(1500, 6, 3, cats=1, missing=0.02), "k5": make(2500, 6, 5, cats=2),
        "k9": make(3000, 8, 9, missing=0.03), "k20": make(4000, 6, 20), "k6big": make(20000, 6, 6, cats=1)}
CONFIGS = [("k3", {"multiclass_trees": "shared"}), ("k5", {}), ("k5", {"max_ctr_complexity": 2}),
           ("k9", {}), ("k9", {"max_depth": 4}), ("k20", {}), ("k6big", {}),
           ("k5", {"es": True}), ("k3", {"multiclass_trees": "shared", "es": True})]
W = {name: rng.uniform(0.5, 2.0, size=len(d[1])) for name, d in DATA.items()}
out = []
for name, kw in CONFIGS:
    X, y = DATA[name]
    kw = dict(kw)
    es = kw.pop("es", False)
    for nj in (1, 4):
        for weighted in (False, True):
            m = MiterClassifier(n_estimators=300 if es else 40, learning_rate=0.1, n_jobs=nj, random_state=1,
                                early_stopping_rounds=10 if es else None, **kw)
            n = len(y)
            if es:
                m.fit(X.iloc[: n * 3 // 4], y[: n * 3 // 4], eval_set=[(X.iloc[n * 3 // 4:], y[n * 3 // 4:])],
                      sample_weight=W[name][: n * 3 // 4] if weighted else None)
            else:
                m.fit(X, y, sample_weight=W[name] if weighted else None)
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "m.bin")
                m.save_model(path)
                hm = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
            hp = hashlib.sha256(np.ascontiguousarray(m.predict_proba(X), dtype=np.float64).tobytes()).hexdigest()[:16]
            out.append(f"{name} {kw} es={es} w={weighted} nj={nj} iters={m.best_iteration_} model={hm} pred={hp}")
            print(out[-1], flush=True)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
