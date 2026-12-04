"""Speed set S runner (notes/METHODOLOGY_v2.md 3.6).

    python run_s.py one --dataset D --size N|full --method miter|lgb|cb|xgb --threads T --seed K
                        [--data DIR] [--out DIR]

One process = one fit. The frozen arrays are loaded first (not timed); then fit alone is timed
(time.perf_counter wall + time.process_time CPU), then predict on the test set (timed separately).
Writes one JSON line to OUT/<dataset>_<size>_<method>_t<T>_s<K>.json (atomically; its existence is the
"done" marker) and prints it. Parameters per library: see PARAMS below / benchmarks/speed_set/README in
the report. They are miter-dev's (benchmarks/miter_dev/run_dev.py): lr 0.05, up to 10,000 rounds, early
stopping on the frozen 10% validation rows (miter "adaptive" patience; the others 300), everything else
the library default, no bagging. Categorical columns: as miter-dev (miter: pandas category; LightGBM and
XGBoost (enable_categorical): category; CatBoost: cat_features with strings, NaN -> "__nan__").
Error: 1 - AUC (bin), log loss (mc), RMSE / std(y_test) (reg); also logloss (bin) and plain RMSE (reg).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = os.environ.get("MITER_SPEEDSET_DATA", "")
DEFAULT_OUT = os.environ.get("MITER_SPEEDSET_OUT", str(HERE / "raw"))
LR, MAX_ROUNDS, PATIENCE_OTHERS = 0.05, 10_000, 300
METHODS = ("miter", "lgb", "cb", "xgb")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT")

# the exact constructor / fit arguments (T = threads, K = seed); kept as data so the report and the tests read them
PARAMS = {
    "miter": dict(n_jobs="T", random_state="K", n_estimators=MAX_ROUNDS, learning_rate=LR, early_stopping_rounds="adaptive"),
    "lgb": dict(n_estimators=MAX_ROUNDS, learning_rate=LR, random_state="K", n_jobs="T", verbose=-1,
                fit="eval_set=[val], callbacks=[early_stopping(300)]"),
    "cb": dict(iterations=MAX_ROUNDS, learning_rate=LR, random_seed="K", thread_count="T", verbose=0,
               allow_writing_files=False, use_best_model=True, early_stopping_rounds=PATIENCE_OTHERS,
               cat_features="categorical columns", fit="eval_set=val"),
    "xgb": dict(n_estimators=MAX_ROUNDS, learning_rate=LR, random_state="K", n_jobs="T", tree_method="hist",
                enable_categorical=True, early_stopping_rounds=PATIENCE_OTHERS, fit="eval_set=[val]"),
}


def set_threads(t):
    for k in THREAD_ENV:
        os.environ[k] = str(t)


def rss_mb():  # peak RSS of this process (macOS: bytes, Linux: KB)
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def load(data, ds, size):
    """(Xtr, ytr, Xva, yva, Xte, yte, manifest entry): the frozen rows, nothing timed."""
    import numpy as np
    import pyarrow.parquet as pq
    root = Path(data)
    ent = json.loads((root / "manifest.json").read_text())["datasets"][ds]
    n = ent["n_pool"] if size == "full" else int(size)
    if n not in ent["sizes"]:
        raise SystemExit(f"{ds}: size {n} not in {ent['sizes']}")
    pf = pq.ParquetFile(root / ent["files"]["pool"]["path"])
    rg = pf.metadata.row_group(0).num_rows
    t = pf.read_row_groups(list(range(-(-n // rg)))).to_pandas().iloc[:n]
    te = pq.read_table(root / ent["files"]["test"]["path"]).to_pandas()
    pos = np.arange(n)
    val = pos % 10 == 9
    cols = [c for c in t.columns if not c.startswith("__")]
    y = t["__y"].to_numpy()
    X = t[cols]
    return (X[~val].reset_index(drop=True), y[~val], X[val].reset_index(drop=True), y[val],
            te[cols], te["__y"].to_numpy(), ent)


def cats_of(X):
    return [c for c in X.columns if str(X[c].dtype) in ("category", "object")]


def make(method, kind, T, seed, cats, max_rounds=None):
    P = {k: (T if v == "T" else seed if v == "K" else v) for k, v in PARAMS[method].items() if k != "fit"}
    if max_rounds:  # memory / smoke probe only: the record is marked "probe_rounds"
        P["iterations" if method == "cb" else "n_estimators"] = int(max_rounds)
    if method == "miter":
        import miter
        return (miter.MiterRegressor if kind == "reg" else miter.MiterClassifier)(**P)
    if method == "lgb":
        import lightgbm as lgb
        return (lgb.LGBMRegressor if kind == "reg" else lgb.LGBMClassifier)(**P)
    if method == "cb":
        import catboost as cb
        P["cat_features"] = cats
        return (cb.CatBoostRegressor if kind == "reg" else cb.CatBoostClassifier)(**P)
    import xgboost as xgb
    return (xgb.XGBRegressor if kind == "reg" else xgb.XGBClassifier)(**P)


def prepare(method, cats, *Xs):
    """Per-library categorical conversion (as miter-dev); not timed."""
    import pandas as pd
    if method == "cb":
        def conv(D):
            return D.assign(**{c: D[c].astype(object).map(lambda v: "__nan__" if pd.isna(v) else str(v)) for c in cats})
        return [conv(X) for X in Xs]
    return list(Xs)  # miter / lgb / xgb take the pandas category columns as frozen


def fit_model(m, method, Xtr, ytr, Xva, yva):
    if method == "miter":
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)])
    elif method == "lgb":
        import lightgbm as lgb
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(PATIENCE_OTHERS, verbose=False)])
    elif method == "cb":
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
    else:
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)


def best_iter(m, method):
    if method == "miter":
        return int(m.best_iteration_)
    if method == "lgb":
        return int(m.best_iteration_ or 0)
    if method == "cb":
        return int(m.get_best_iteration() or 0)
    return int(m.best_iteration or 0)


def errors(kind, y, p, k=None):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    if kind == "reg":
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        return dict(err=rmse / float(np.std(y)), rmse=rmse)
    if kind == "bin":
        q = np.clip(p, 1e-15, 1 - 1e-15)
        return dict(err=1.0 - float(roc_auc_score(y, p)),
                    logloss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))))
    q = np.clip(p[np.arange(len(y)), y], 1e-15, 1.0)
    return dict(err=float(-np.mean(np.log(q))), error_rate=float(np.mean(p.argmax(1) != y)))


def run_one(a):
    set_threads(a.threads)
    X = load(a.data, a.dataset, a.size)
    Xtr, ytr, Xva, yva, Xte, yte, ent = X
    kind, k = ent["kind"], len(ent["classes"] or [])
    cats = cats_of(Xtr)
    Xtr, Xva, Xte = prepare(a.method, cats, Xtr, Xva, Xte)
    import numpy as np
    m = make(a.method, kind, a.threads, a.seed, cats, getattr(a, "max_rounds", None))
    rss_load = rss_mb()
    c0, w0 = time.process_time(), time.perf_counter()
    fit_model(m, a.method, Xtr, ytr, Xva, yva)
    fit_wall, fit_cpu = time.perf_counter() - w0, time.process_time() - c0
    c0, w0 = time.process_time(), time.perf_counter()
    p = m.predict(Xte) if kind == "reg" else m.predict_proba(Xte)
    pred_wall, pred_cpu = time.perf_counter() - w0, time.process_time() - c0
    p = np.asarray(p)
    if kind == "bin":
        p = p[:, 1]
    elif kind == "mc" and p.shape[1] < k:  # a class absent from the training rows: pad by the known classes
        full = np.full((len(yte), k), 1e-15)
        full[:, np.asarray(m.classes_, dtype=int)] = p
        p = full / full.sum(1, keepdims=True)
    import importlib
    lib = {"miter": "miter", "lgb": "lightgbm", "cb": "catboost", "xgb": "xgboost"}[a.method]
    rec = dict(dataset=a.dataset, kind=kind, size=a.size, n_rows=len(ytr) + len(yva), n_train=len(ytr),
               n_val=len(yva), n_test=len(yte), method=a.method, threads=a.threads, seed=a.seed,
               fit_wall=fit_wall, fit_cpu=fit_cpu, pred_wall=pred_wall, pred_cpu=pred_cpu,
               trees=best_iter(m, a.method), **errors(kind, yte, p), rss_load_mb=rss_load, rss_peak_mb=rss_mb(),
               versions={lib: getattr(importlib.import_module(lib), "__version__", "?"), "python": sys.version.split()[0]},
               load_avg=os.getloadavg()[0], ts=time.time(),
               **({"probe_rounds": a.max_rounds} if getattr(a, "max_rounds", None) else {}))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.dataset}_{a.size}_{a.method}_t{a.threads}_s{a.seed}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec) + "\n")
    tmp.rename(f)
    print(json.dumps(rec), flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--dataset", required=True)
    o.add_argument("--size", required=True)
    o.add_argument("--method", required=True, choices=METHODS)
    o.add_argument("--threads", type=int, required=True)
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--data", default=DEFAULT_DATA)
    o.add_argument("--out", default=DEFAULT_OUT)
    o.add_argument("--max-rounds", type=int, default=None, help="probe only (memory checks): cap the rounds; never for S runs")
    a = ap.parse_args(argv)
    if not a.data:
        raise SystemExit("--data (or MITER_SPEEDSET_DATA) is required")
    run_one(a)


if __name__ == "__main__":
    main()
