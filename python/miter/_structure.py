"""Row structure for ``fit(groups=, time=)``: input checks and encoding (API ported from exp/gtkey
806670a onto exp/v4).

Semantics: ``groups`` says "prediction rows come from groups not seen in training" (patients, sites,
users); ``time`` says "prediction rows come later". Neither argument creates a holdout or drops a
column. On this branch they change the model only under the research switch ``MITER_EXP_KEYED``
(R6 keyed lever 2, src/core/exp_keyed.hpp): the RELAY RAW depth nulls and the WY shadows are drawn by
the projected null (group signs / era blocks) instead of row permutations. exp/gtkey's other uses of
the keys (group-blocked and time-ordered CTRs, random-intercept noise, ``fit_report_`` statistics)
are not ported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def _is_dataframe(X: Any) -> bool:
    return hasattr(X, "columns") and hasattr(X, "iloc")


def _column_or_array(X: Any, value: Any, n_rows: int, name: str) -> tuple[NDArray[Any], str | None]:
    """The values of ``groups=`` / ``time=``: a column name of a DataFrame ``X`` or an array."""
    if isinstance(value, str):
        if not _is_dataframe(X):
            raise ValueError(f"{name}={value!r}: a column name needs X to be a pandas DataFrame")
        if value not in X.columns:
            raise ValueError(f"{name}={value!r}: no such column in X")
        return np.asarray(X[value]), value
    arr = np.asarray(value)
    if arr.ndim != 1:
        arr = arr.ravel() if arr.ndim == 2 and 1 in arr.shape else arr
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one value per row), got shape {np.shape(value)}")
    if arr.shape[0] != n_rows:
        raise ValueError(f"{name} has {arr.shape[0]} values, X has {n_rows} rows")
    return arr, None


def _is_missing(arr: NDArray[Any]) -> NDArray[np.bool_]:
    import pandas as pd

    return np.asarray(pd.isna(arr), dtype=bool)


def encode_groups(arr: NDArray[Any]) -> tuple[NDArray[np.uint32], int]:
    """Dense group ids in order of first appearance (so singleton groups = row index)."""
    import pandas as pd

    if _is_missing(arr).any():
        raise ValueError("groups contains missing values (NaN / None); give every row a group")
    codes, uniques = pd.factorize(arr, sort=False)
    return np.ascontiguousarray(codes, dtype=np.uint32), int(len(uniques))


def time_to_float(arr: NDArray[Any]) -> NDArray[np.float64]:
    """Time values as float64 (datetimes as ns since the epoch); missing values are rejected."""
    import pandas as pd

    if _is_missing(arr).any():
        raise ValueError("time contains missing values (NaN / NaT); give every row a time")
    if np.issubdtype(arr.dtype, np.datetime64) or isinstance(
        getattr(arr, "dtype", None), pd.DatetimeTZDtype
    ):
        return np.asarray(pd.to_datetime(arr).asi8, dtype=np.float64)
    if arr.dtype == object:
        first = arr[0] if len(arr) else None
        if isinstance(first, (pd.Timestamp, np.datetime64)) or hasattr(first, "year"):
            return np.asarray(pd.to_datetime(arr).asi8, dtype=np.float64)
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("time must be numeric or datetime") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError("time must be finite")
    return out


def encode_time(arr: NDArray[Any]) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
    """Dense time ranks (equal time = equal rank) and the float values."""
    tf = time_to_float(arr)
    _, inv = np.unique(tf, return_inverse=True)
    return np.ascontiguousarray(inv.ravel(), dtype=np.uint32), tf


def resolve(
    X: Any, groups: Any, time: Any, n_rows: int
) -> dict[str, Any]:
    """Checked and encoded structure (all None when neither argument is given)."""
    out: dict[str, Any] = {
        "group_ids": None,
        "n_groups": 0,
        "group_column": None,
        "time_rank": None,
        "time_values": None,
        "time_column": None,
    }
    if groups is not None:
        arr, col = _column_or_array(X, groups, n_rows, "groups")
        ids, k = encode_groups(arr)
        out.update(group_ids=ids, n_groups=k, group_column=col)
    if time is not None:
        arr, col = _column_or_array(X, time, n_rows, "time")
        rank, tf = encode_time(arr)
        out.update(time_rank=rank, time_values=tf, time_column=col)
    return out


def subset(struct: dict[str, Any], keep: NDArray[np.bool_]) -> dict[str, Any]:
    """The structure of the rows kept (rows of weight 0 are dropped before the fit)."""
    out = dict(struct)
    if struct["group_ids"] is not None:
        ids, k = encode_groups(struct["group_ids"][keep])
        out.update(group_ids=ids, n_groups=k)
    if struct["time_values"] is not None:
        tf = struct["time_values"][keep]
        _, inv = np.unique(tf, return_inverse=True)
        out.update(time_rank=np.ascontiguousarray(inv.ravel(), dtype=np.uint32), time_values=tf)
    return out
