"""Isolated dataset loader for Experiment E22 (new OpenML Tasks + fallback pre-E9 support).

Old experiments (E20, E9, etc.) continue to call `bench_exp_external_holdout.load_dataset`
unchanged; this module never modifies `bench_exp_external_holdout.py` or `openml_cache_pandas3`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
E22_OPENML_CACHE = Path(
    os.environ.get("MITER_E22_OPENML_CACHE", str(HERE / "results" / "raw" / "openml_cache_e22"))
)


@contextmanager
def _e22_openml_cache() -> Iterator[None]:
    E22_OPENML_CACHE.mkdir(parents=True, exist_ok=True)
    prev = openml.config.get_cache_directory()
    openml.config.set_root_cache_directory(str(E22_OPENML_CACHE))
    try:
        yield
    finally:
        openml.config.set_root_cache_directory(prev)


def _prepare_features(X_df: pd.DataFrame, cat_ind: list[bool]) -> tuple[pd.DataFrame, list[str]]:
    X = X_df.copy()
    cat_cols: list[str] = []
    for col, is_cat in zip(X.columns, cat_ind, strict=True):
        if isinstance(X[col].dtype, pd.SparseDtype):
            X[col] = X[col].sparse.to_dense().astype(np.float64)
        elif (
            is_cat
            or isinstance(X[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(X[col])
            or pd.api.types.is_object_dtype(X[col])
            or pd.api.types.is_bool_dtype(X[col])
        ):
            X[col] = X[col].astype("category")
            cat_cols.append(str(col))
        else:
            X[col] = X[col].astype(np.float64)
    X.columns = [str(c) for c in X.columns]
    return X, cat_cols


def _cap_rows(
    kind: str, X: pd.DataFrame, y: np.ndarray, max_rows: int
) -> tuple[pd.DataFrame, np.ndarray]:
    n = len(X)
    if n <= max_rows:
        return X.reset_index(drop=True), y
    if kind == "reg":
        rng = np.random.default_rng(42)
        pick = np.sort(rng.choice(n, size=max_rows, replace=False))
    else:
        _, pick = train_test_split(np.arange(n), test_size=max_rows, random_state=42, stratify=y)
        pick = np.sort(pick)
    return X.iloc[pick].reset_index(drop=True), y[pick]


def load_e22_task_dataset(
    task_kind: str,
    did: int,
    target_name: str,
    max_rows: int = 50_000,
    max_features: int = 200,
) -> tuple[pd.DataFrame, np.ndarray, list[str], str, int]:
    """Load an OpenML dataset using its Supervised Task's target & task type."""
    with _e22_openml_cache():
        d = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
        X_df, y_s, cat_ind, _ = d.get_data(target=target_name, dataset_format="dataframe")

    X, cat_cols = _prepare_features(X_df, cat_ind)
    if X.shape[1] > max_features:
        raise ValueError(f"{X.shape[1]} features > {max_features}")
    p_num = X.shape[1] - len(cat_cols)
    if p_num < 2:
        raise ValueError(f"{p_num} numeric features (< 2)")

    if task_kind == "reg":
        y = pd.to_numeric(y_s, errors="raise").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(y)):
            raise ValueError("target not finite")
        if float(np.std(y)) == 0.0 or np.unique(y).size < 2:
            raise ValueError("constant regression target")
        actual_kind = "reg"
        n_classes = 0
    else:
        y_series = pd.Series(y_s)
        if y_series.isna().any():
            raise ValueError("classification target contains NaN")
        codes = pd.Categorical(y_series.astype(str)).codes
        if np.any(codes < 0):
            raise ValueError("classification target encoding failed")
        y = codes.astype(np.int64)
        _, counts = np.unique(y, return_counts=True)
        n_classes = int(len(counts))
        if n_classes < 2 or n_classes > 30:
            raise ValueError(f"{n_classes} classes")
        if int(counts.min()) < 10:
            raise ValueError(f"smallest class has {int(counts.min())} rows (< 10)")
        actual_kind = "clf" if n_classes == 2 else "mc"

    X, y = _cap_rows(actual_kind, X, y, max_rows)
    if actual_kind == "reg" and (float(np.std(y)) == 0.0 or np.unique(y).size < 2):
        raise ValueError("constant regression target after cap")
    return X, y, cat_cols, actual_kind, n_classes


def load_e22_pre_e9_dataset(
    kind: str, did: int, max_rows: int = 50_000, max_features: int = 200
) -> tuple[pd.DataFrame, np.ndarray, list[str], str, int]:
    """Load an existing pre-E9 OpenML dataset via its default_target_attribute (read-only cache)."""
    with _e22_openml_cache():
        d = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
        t = d.default_target_attribute
        X_df, y_s, cat_ind, _ = d.get_data(target=t, dataset_format="dataframe")
    X, cat_cols = _prepare_features(X_df, cat_ind)
    if X.shape[1] > max_features:
        raise ValueError(f"{X.shape[1]} features > {max_features}")
    if kind == "reg":
        y = y_s.astype("float64").to_numpy()
        if not np.all(np.isfinite(y)):
            raise ValueError("target not finite")
        if float(np.std(y)) == 0.0 or np.unique(y).size < 2:
            raise ValueError("constant regression target")
        n_classes = 0
    else:
        y = y_s.astype("category").cat.codes.to_numpy(dtype=np.int64)
        n_classes = int(len(np.unique(y)))
    X, y = _cap_rows(kind, X, y, max_rows)
    if kind == "reg" and (float(np.std(y)) == 0.0 or np.unique(y).size < 2):
        raise ValueError("constant regression target after cap")
    return X, y, cat_cols, kind, n_classes
