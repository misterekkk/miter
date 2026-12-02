"""Multiclass dataset loading for E24a from three sources: OpenML, PMLB and UCI.

One loader for both the selection script and the runner, so a dataset loads identically in both.
Every source goes through the E22 feature preparation (`_prepare_features`) and row cap
(`_cap_rows`, stratified, seed 42). Downloads are cached under results/raw/e24a_cache.

A row (dict) names its source:
- {"source": "openml", "did", "target"}
- {"source": "pmlb", "name"}: target column "target"; PMLB stores categoricals as integer codes,
  which are kept as numbers (PMLB has no per-column type information).
- {"source": "uci", "uci_id"}: single target column from the repository metadata; feature types
  from the repository's variable table ("Categorical"/"Binary" -> category).
"""

from __future__ import annotations

import json
import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from e22_loader import _cap_rows, _e22_openml_cache, _prepare_features

HERE = Path(__file__).resolve().parent
CACHE = HERE / "results" / "raw" / "e24a_cache"
MAX_ROWS = 25_000
MAX_FEATURES = 500
MIN_CLASS_ROWS = 5  # enough for 5 stratified folds and the inner stratified validation split


def _uci_meta(uci_id: int) -> dict:
    path = CACHE / "uci" / f"{uci_id}_meta.json"
    if not path.exists():
        import certifi
        import ucimlrepo

        url = f"{ucimlrepo.API_BASE_URL}?id={uci_id}"
        with urllib.request.urlopen(url, context=ssl.create_default_context(cafile=certifi.where())) as r:
            meta = json.load(r)["data"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta))
    return json.loads(path.read_text())


def uci_list() -> list[dict]:
    """UCI datasets importable in Python ({'id', 'name'}), cached."""
    path = CACHE / "uci" / "list.json"
    if not path.exists():
        import certifi
        import ucimlrepo

        with urllib.request.urlopen(ucimlrepo.API_LIST_URL + "?filter=python",
                                    context=ssl.create_default_context(cafile=certifi.where())) as r:
            data = json.load(r)["data"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    return json.loads(path.read_text())


def uci_meta(uci_id: int) -> dict:
    return _uci_meta(uci_id)


def _raw(row: dict) -> tuple[pd.DataFrame, pd.Series, list[bool]]:
    src = row["source"]
    if src == "openml":
        import openml

        with _e22_openml_cache():
            d = openml.datasets.get_dataset(int(row["did"]), download_data=True, download_qualities=False)
            X_df, y_s, cat_ind, _ = d.get_data(target=row["target"], dataset_format="dataframe")
        return X_df, y_s, list(cat_ind)
    if src == "pmlb":
        import pmlb

        (CACHE / "pmlb").mkdir(parents=True, exist_ok=True)
        df = pmlb.fetch_data(row["name"], local_cache_dir=str(CACHE / "pmlb"))
        y_s = df["target"]
        X_df = df.drop(columns=["target"])
        return X_df, y_s, [False] * X_df.shape[1]
    if src == "uci":
        meta = _uci_meta(int(row["uci_id"]))
        path = CACHE / "uci" / f"{row['uci_id']}.csv"
        if not path.exists():
            import certifi

            with urllib.request.urlopen(meta["data_url"],
                                        context=ssl.create_default_context(cafile=certifi.where())) as r:
                path.write_bytes(r.read())
        df = pd.read_csv(path)
        targets = meta.get("target_col") or []
        if len(targets) != 1:
            raise ValueError(f"{len(targets)} target columns")
        tgt = targets[0]
        var = {v["name"]: v for v in (meta.get("variables") or [])}
        drop = [c for c in df.columns if c == tgt or var.get(c, {}).get("role") in ("ID", "Target", "Other")]
        X_df = df.drop(columns=drop)
        cat_ind = [var.get(c, {}).get("type") in ("Categorical", "Binary") for c in X_df.columns]
        return X_df, df[tgt], cat_ind
    raise ValueError(f"unknown source {src}")


def load(row: dict) -> tuple[pd.DataFrame, np.ndarray, list[str], int]:
    """(X, y, cat_cols, n_classes). Raises ValueError on any rule failure."""
    X_df, y_s, cat_ind = _raw(row)
    keep = ~pd.Series(y_s).isna().to_numpy()
    if not keep.all():  # rows without a label carry no information for a classifier
        X_df, y_s = X_df.loc[keep], pd.Series(y_s)[keep]
        cat_ind = list(cat_ind)
    X, cat_cols = _prepare_features(X_df.reset_index(drop=True), cat_ind)
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"{X.shape[1]} features > {MAX_FEATURES}")
    if X.shape[1] - len(cat_cols) < 2:
        raise ValueError("< 2 numeric features")
    codes = pd.Categorical(pd.Series(y_s).reset_index(drop=True).astype(str)).codes
    y = codes.astype(np.int64)
    _, counts = np.unique(y, return_counts=True)
    k = int(len(counts))
    if k < 3 or k > 30:
        raise ValueError(f"{k} classes")
    if int(counts.min()) < MIN_CLASS_ROWS:
        raise ValueError(f"smallest class has {int(counts.min())} rows (< {MIN_CLASS_ROWS})")
    X, y = _cap_rows("mc", X, y, MAX_ROWS)
    return X, y, cat_cols, k
