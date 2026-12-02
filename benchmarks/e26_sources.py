"""Dataset loading for E26's confirmation set: binary, multiclass and regression, from OpenML, PMLB
and UCI. One loader for the selection script and the runner, so a dataset loads identically in both.

Raw download and parsing: `e24a_sources._raw` (unchanged; downloads cached under
results/raw/e24a_cache). Every dataset then goes through E22's feature preparation
(`_prepare_features`) and row cap (`_cap_rows`, seed 42; stratified for classification).

A row names its source as in E24a ({"source": "openml", "did", "target"}, {"source": "pmlb",
"name"} or {"source": "uci", "uci_id"}) and the expected task, "want": "cls" (binary or
multiclass, decided by the number of classes after loading) or "reg".

Rules (a failure raises ValueError and rejects the dataset):
- rows without a label are dropped;
- at most 500 features after preparation, at least 2 numeric features;
- classification: 2-30 classes; binary needs >= 10 rows in each class (E22's rule), multiclass
  >= 5 (E24a's rule);
- regression: a numeric, finite target with at least 10 distinct values (fewer is an ordinal
  label, not a regression task);
- 150 to 25,000 rows after the cap (larger datasets are capped to 25,000).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from e22_loader import _cap_rows, _prepare_features
from e24a_sources import _raw

MAX_ROWS = 25_000
MAX_FEATURES = 500
MIN_ROWS = 150
MIN_BIN_CLASS = 10
MIN_MC_CLASS = 5
MIN_REG_UNIQUE = 10


def load(row: dict) -> tuple[pd.DataFrame, np.ndarray, str]:
    """(X, y, kind) with kind in {"clf", "mc", "reg"}."""
    X_df, y_s, cat_ind = _raw(row)
    y_s = pd.Series(y_s).reset_index(drop=True)
    X_df = X_df.reset_index(drop=True)
    keep = ~y_s.isna().to_numpy()
    if not keep.all():
        X_df, y_s = X_df.loc[keep].reset_index(drop=True), y_s[keep].reset_index(drop=True)
    X, cat_cols = _prepare_features(X_df, list(cat_ind))
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"{X.shape[1]} features > {MAX_FEATURES}")
    if X.shape[1] - len(cat_cols) < 2:
        raise ValueError("< 2 numeric features")
    if row["want"] == "reg":
        y = pd.to_numeric(y_s, errors="raise").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(y)):
            raise ValueError("target not finite")
        if np.unique(y).size < MIN_REG_UNIQUE:
            raise ValueError(f"{np.unique(y).size} distinct target values (< {MIN_REG_UNIQUE})")
        kind = "reg"
    else:
        y = pd.Categorical(y_s.astype(str)).codes.astype(np.int64)
        _, counts = np.unique(y, return_counts=True)
        k = int(len(counts))
        if k < 2 or k > 30:
            raise ValueError(f"{k} classes")
        kind = "clf" if k == 2 else "mc"
        need = MIN_BIN_CLASS if kind == "clf" else MIN_MC_CLASS
        if int(counts.min()) < need:
            raise ValueError(f"smallest class has {int(counts.min())} rows (< {need})")
    X, y = _cap_rows(kind, X, y, MAX_ROWS)
    if len(X) < MIN_ROWS:
        raise ValueError(f"{len(X)} rows (< {MIN_ROWS})")
    if kind == "reg" and np.unique(y).size < MIN_REG_UNIQUE:
        raise ValueError("too few distinct target values after the cap")
    return X, y, kind
