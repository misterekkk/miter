"""Row keys for ``fit(groups=)`` / ``fit(time=)``: input checks and encoding.

Ported from the former exp/gtkey branch (``_structure.py`` of 806670a: column name or array,
missing values rejected) onto R6's keyed lever 2 (notes/astra_fix_r6/SPEC_CPP.md "Keyed lever 2
and boundaries", notes/port_v4/KEYED_PORT.md). At most one of the two keys per fit.

``groups`` means "prediction rows come from groups not seen in training" (patients, sites, users);
``time`` means "prediction rows come later". Neither creates a holdout or drops a column. What the
keys change in the fit (symmetric trees, binary or regression):

- the permutation nulls of ``MITER_EXP_BRD=raw`` (RELAY RAW depth) and ``wy`` (Westfall-Young
  bar) become the projected null: residuals flip sign by whole group / Politis-White era block,
  every parent's gradient total kept (``keyed_info_``);
- the ordered target statistics of categoricals (CTRs) never use a row's own group (groups) or
  later rows (time);
- groups only: honest split selection (``honest_min_depth``) and MAXT sign-flip shadows split by
  whole groups, not rows;
- lever 10 (``MITER_EXP_L10``, row cross-fitting) is skipped.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def _is_dataframe(X: Any) -> bool:
    return hasattr(X, "columns") and hasattr(X, "iloc")


def _column_or_array(X: Any, value: Any, n_rows: int, name: str) -> NDArray[Any]:
    """The values of ``groups=`` / ``time=``: a column name of a DataFrame ``X`` or an array."""
    if isinstance(value, str):
        if not _is_dataframe(X):
            raise ValueError(f"{name}={value!r}: a column name needs X to be a pandas DataFrame")
        if value not in X.columns:
            raise ValueError(f"{name}={value!r}: no such column in X")
        return np.asarray(X[value])
    arr = np.asarray(value)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one value per row), got shape {np.shape(value)}")
    if arr.shape[0] != n_rows:
        raise ValueError(f"{name} has {arr.shape[0]} values, X has {n_rows} rows")
    return arr


def _is_missing(arr: NDArray[Any]) -> NDArray[np.bool_]:
    import pandas as pd

    return np.asarray(pd.isna(arr), dtype=bool)


def encode_groups(arr: NDArray[Any]) -> tuple[NDArray[np.uint32], int]:
    """Dense group ids in order of first appearance (singleton groups = the row order)."""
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


def _time_rank(tf: NDArray[np.float64]) -> NDArray[np.uint32]:
    _, inv = np.unique(tf, return_inverse=True)
    return np.ascontiguousarray(inv.ravel(), dtype=np.uint32)


def resolve(X: Any, groups: Any, time: Any, n_rows: int) -> dict[str, Any] | None:
    """Checked and encoded keys, or None when neither argument is given."""
    if groups is None and time is None:
        return None
    if groups is not None and time is not None:
        raise ValueError("groups and time: pass at most one of the two (keyed lever 2 uses one key)")
    if groups is not None:
        ids, k = encode_groups(_column_or_array(X, groups, n_rows, "groups"))
        return {"kind": "group", "group_ids": ids, "n_groups": k, "time_values": None}
    tf = time_to_float(_column_or_array(X, time, n_rows, "time"))
    return {"kind": "time", "group_ids": None, "n_groups": 0, "time_values": tf}


def subset(keys: dict[str, Any] | None, keep: NDArray[np.bool_]) -> dict[str, Any] | None:
    """The keys of the rows kept (rows of weight 0 are dropped before the fit)."""
    if keys is None:
        return None
    out = dict(keys)
    if keys["group_ids"] is not None:
        ids, k = encode_groups(keys["group_ids"][keep])
        out.update(group_ids=ids, n_groups=k)
    if keys["time_values"] is not None:
        out.update(time_values=keys["time_values"][keep])
    return out


def install(inner_ds: Any, keys: dict[str, Any]) -> None:
    """Put the keys on the core Dataset (``Dataset.set_row_structure``)."""
    empty = np.zeros(0, dtype=np.uint32)
    if keys["kind"] == "group":
        inner_ds.set_row_structure(keys["group_ids"], int(keys["n_groups"]), empty)
    else:
        inner_ds.set_row_structure(empty, 0, _time_rank(keys["time_values"]))


def parse_info(line: str) -> dict[str, Any]:
    """TrainResult.keyed_info ("kind=group units=12 ...") as a dict; ``projected_null_used`` is
    True when any RELAY RAW or WY null draw was a projected (keyed) draw."""
    out: dict[str, Any] = {}
    for tok in line.split():
        k, _, v = tok.partition("=")
        out[k] = int(v) if v.lstrip("-").isdigit() else v
    out["support"] = bool(out.get("support", 0))
    out["projected_null_used"] = int(out.get("raw_draws", 0)) + int(out.get("wy_draws", 0)) > 0
    return out
