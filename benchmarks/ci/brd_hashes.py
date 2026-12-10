"""Hashes of a few fits of the experimental BRD engine (exp/brd-speed; report only): NEW2 env + MITER_EXP_BRD.
Usage: brd_hashes.py OUT. One line per (config, data set, n_jobs): sha1 of the float64 predictions."""
import hashlib
import os
import sys

BASE = dict(MITER_EXP_UGAIN="pq", MITER_EXP_A2="1", MITER_EXP_B2="sf", MITER_EXP_EBCAT="full,ctr=trend",
            MITER_EXP_QB="dual", MITER_EXP_OBL_QBINS="1", MITER_EXP_A1="sf",
            MITER_EXP_MAXT="kappa=1,h3=stack,recal=1", MITER_EXP_SMALLH="1")
FULL = "units,phi,catsc,mccal,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge"
os.environ.update(BASE)
import numpy as np  # noqa: E402
from miter import MiterClassifier, MiterRegressor  # noqa: E402
from sklearn.datasets import make_classification, make_regression  # noqa: E402

lines = []
for cfg, brd in (("FULL", FULL), ("FULLT", FULL + ",obltop")):
    os.environ["MITER_EXP_BRD"] = brd
    for ds in ("reg", "regbig", "bin", "mc", "nan"):
        for nj in (1, 2):
            kw = dict(n_estimators=40, random_state=1, n_jobs=nj, max_depth=8, lambda_l2=1.0,
                      early_stopping_rounds=None)
            if ds in ("reg", "regbig"):
                X, y = make_regression(600 if ds == "reg" else 4000, 20, n_informative=6, noise=5.0, random_state=0)
                out = MiterRegressor(**kw).fit(X, y).predict(X)
            else:
                X, y = make_classification(600, 30, n_informative=6, n_classes=3 if ds == "mc" else 2,
                                           random_state=0)
                if ds == "nan":
                    X[np.random.default_rng(3).random(X.shape) < 0.15] = np.nan
                out = MiterClassifier(**kw).fit(X, y).predict_proba(X)
            h = hashlib.sha1(np.ascontiguousarray(np.asarray(out, dtype=np.float64)).tobytes()).hexdigest()[:16]
            lines.append(f"{cfg} {ds} nj={nj} {h}")
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
