"""Freeze the speed set S (notes/METHODOLOGY_v2.md 3.6): `python prep_data.py OUTDIR [dataset ...]`.

Per dataset it writes OUTDIR/<name>/{test,pool}.parquet and OUTDIR/manifest.json (merged on re-runs).
Layout (the whole freeze is these two files):
  rows are shuffled once (default_rng(SEED)); the first N_TEST rows are the test set (disjoint from the
  pool); the next min(rest, CAP) rows are the pool, in that order. Size n = the first n pool rows, so
  10k < 50k < 200k < full are nested. Inside every size the validation rows are the positions with
  pos % 10 == 9 (10%, nested too), the rest is training. `__row_id` = row index in the source table.
  Parquet row groups are 10,000 rows, so a size is a whole number of row groups.
Columns: features (numeric as stored, categorical as unordered `category` with string levels),
`__y` (binary / multiclass: class code 0..k-1 over the whole dataset; regression: float), `__row_id`.
Sources are read from the local caches (OpenML parquet cache, scikit-learn's covtype); no downloads.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED, N_TEST, CAP, ROW_GROUP = 20261204, 50_000, 1_000_000, 10_000
SIZES = [10_000, 50_000, 200_000]  # plus "full" = the whole pool (<= CAP)
OPENML = [os.path.expanduser("~/.openml/org/openml/www/datasets"),
          *sorted(glob.glob("/Users/kacperpiotrowski/Studia/Projekt/miter/benchmarks/results/raw/openml_cache_*/org/openml/www/datasets"))]

# name: (source, target, kind, why)
DATASETS = {
    "airlines": ("openml:1169", "Delay", "bin", "binary, high-cardinality categoricals (airports, airline)"),
    "higgs": ("openml:44129", "target", "bin", "binary, 24 dense numeric features (Higgs-like), the largest"),
    "covtype": ("sklearn:covtype", None, "mc", "multiclass (7), 54 numeric features"),
    "taxi": ("openml:42729", "tip_amount", "reg", "regression, categorical + integer time parts"),
    "pm10": ("openml:44068", "PM.sub.10..sub..particulate.matter..Hourly.measured.", "reg", "regression, 6 numeric features, noisy"),
}

# columns that contain the target (checked 2026-12-04): taxi's total_amount = fare + extras + tip_amount
DROP = {"taxi": ["total_amount"]}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_source(src, target):
    kind, ident = src.split(":")
    if kind == "sklearn":
        from sklearn.datasets import fetch_covtype
        d = fetch_covtype(as_frame=True, download_if_missing=False)
        X = d.data.reset_index(drop=True)
        return X, np.asarray(d.target), "sklearn covtype (scikit_learn_data/covertype)"
    f = next((p for r in OPENML for p in glob.glob(f"{r}/{ident}/dataset_{ident}.pq")), None)
    if f is None:
        raise SystemExit(f"OpenML {ident} not in the local caches")
    df = pd.read_parquet(f)
    y = df.pop(target)
    return df.reset_index(drop=True), y, f


def clean(X):
    for c in X.columns:
        if str(X[c].dtype) in ("object", "string", "str") or isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = pd.Categorical(X[c].astype(str))  # unordered, string levels (miter-dev's convention)
    return X


def freeze_frame(name, X, y, kind, out_root, n_test=N_TEST, cap=CAP, sizes=SIZES, row_group=ROW_GROUP, meta=None):
    """Write the frozen test / pool files of one dataset; returns its manifest entry."""
    X = clean(X.reset_index(drop=True))
    if kind == "reg":
        y = np.asarray(y, dtype=np.float64)
        classes = None
    else:
        codes, classes = pd.factorize(pd.Series(np.asarray(y)).astype(str), sort=True)
        y, classes = codes.astype(np.int64), [str(c) for c in classes]
    perm = np.random.default_rng(SEED).permutation(len(X))
    test, pool = perm[:n_test], perm[n_test:n_test + cap]
    d = Path(out_root) / name
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for part, ids in (("test", test), ("pool", pool)):
        t = X.iloc[ids].reset_index(drop=True).assign(__y=y[ids], __row_id=ids.astype(np.int64))
        t.to_parquet(d / f"{part}.parquet", row_group_size=row_group, index=False)
        files[part] = dict(path=f"{name}/{part}.parquet", rows=len(ids), sha256=sha256(d / f"{part}.parquet"),
                           row_ids_sha256=hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest())
    return dict(kind=kind, source_rows=len(X), n_features=X.shape[1],
                categorical=[c for c in X.columns if str(X[c].dtype) == "category"], classes=classes,
                n_test=n_test, n_pool=len(pool), sizes=[s for s in sizes if s < len(pool)] + [len(pool)], files=files,
                val_rule="pos % 10 == 9 within the first n pool rows", seed=SEED, **(meta or {}))


def freeze(name, out_root):
    src, target, kind, why = DATASETS[name]
    X, y, path = load_source(src, target)
    X = X.drop(columns=DROP.get(name, []))
    return freeze_frame(name, X, y, kind, out_root, meta=dict(dropped=DROP.get(name, []), why=why, source=src, source_file=path, target=target or "target"))


def main(argv):
    out = Path(argv[1])
    names = argv[2:] or list(DATASETS)
    mf = out / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {"version": "S1", "datasets": {}}
    for nm in names:
        man["datasets"][nm] = freeze(nm, out)
        print(nm, {k: man["datasets"][nm][k] for k in ("kind", "source_rows", "n_pool", "sizes")}, flush=True)
    mf.write_text(json.dumps(man, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
