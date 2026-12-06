"""Row structure for ``fit(groups=, time=)``: input checks, encoding and ``fit_report_``.

Semantics (notes/grouped_temporal/DESIGN.md): ``groups`` says "prediction rows come from groups not
seen in training" (patients, sites, users, posts); ``time`` says "prediction rows come later".
Neither argument creates a holdout or drops a column; what they change in the model is listed in
``fit_report_["mechanisms"]``:

- M2 (groups): the ordered target statistics (CTRs) of a row never use its own group's labels.
- M3 (groups, with the pooled-noise engine ``MITER_EXP_UGAIN=pq``): the noise of a gradient sum
  gets a random-intercept term (rows of one group are not independent replicates).
- M4 (time): the CTRs of a row use only earlier rows (CatBoost ``has_time``; ties in random order).

The report itself never changes the model.
"""

from __future__ import annotations

import math
import os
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


def group_labels(struct: dict[str, Any]) -> list[Any]:
    """The label of each dense group id (the first row of the group gives it)."""
    ids = struct["group_ids"]
    _, first = np.unique(ids, return_index=True)
    raw = np.asarray(struct["group_raw"])
    return [raw[i].item() if hasattr(raw[i], "item") else raw[i] for i in first]


MAX_GROUP_COVARIATES = 64


def group_covariates(X: Any, struct: dict[str, Any]) -> tuple[NDArray[np.float64], int]:
    """M5 _cre: each group's mean of the standardised numeric columns of X (missing values count
    as the column mean; the group column itself and columns constant over rows are left out; at
    most MAX_GROUP_COVARIATES columns, the first ones). Row-major n_groups x q, flattened."""
    import pandas as pd

    ids = struct["group_ids"]
    k = int(struct["n_groups"])
    if isinstance(X, pd.DataFrame):
        cols = [c for c in X.columns if c != struct.get("group_column")
                and not isinstance(X[c].dtype, pd.CategoricalDtype)
                and np.issubdtype(np.asarray(X[c]).dtype, np.number)]
        Z = np.asarray(X[cols], dtype=np.float64) if cols else np.zeros((len(ids), 0))
    else:
        Z = np.asarray(X, dtype=np.float64)
        if Z.ndim != 2:
            Z = Z.reshape(len(ids), -1)
    mu = np.nanmean(Z, axis=0) if Z.shape[1] else np.zeros(0)
    sd = np.nanstd(Z, axis=0) if Z.shape[1] else np.zeros(0)
    keep = np.isfinite(sd) & (sd > 0)
    Z = Z[:, keep][:, :MAX_GROUP_COVARIATES]
    mu, sd = mu[keep][:MAX_GROUP_COVARIATES], sd[keep][:MAX_GROUP_COVARIATES]
    Zs = np.nan_to_num((Z - mu) / sd)
    q = Zs.shape[1]
    out = np.zeros((k, q))
    cnt = np.bincount(ids, minlength=k).astype(np.float64)
    for j in range(q):
        out[:, j] = np.bincount(ids, weights=Zs[:, j], minlength=k) / np.maximum(cnt, 1.0)
    return np.ascontiguousarray(out.ravel()), q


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
        "group_raw": None,
        "n_groups": 0,
        "group_column": None,
        "time_rank": None,
        "time_values": None,
        "time_column": None,
    }
    if groups is not None:
        arr, col = _column_or_array(X, groups, n_rows, "groups")
        ids, k = encode_groups(arr)
        out.update(group_ids=ids, group_raw=arr, n_groups=k, group_column=col)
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
        out.update(group_ids=ids, group_raw=struct["group_raw"][keep], n_groups=k)
    if struct["time_values"] is not None:
        tf = struct["time_values"][keep]
        _, inv = np.unique(tf, return_inverse=True)
        out.update(time_rank=np.ascontiguousarray(inv.ravel(), dtype=np.uint32), time_values=tf)
    return out


# ----------------------------------------------------------------------------------------------
# fit_report_
# ----------------------------------------------------------------------------------------------


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _binom_sf_ge(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) >= k), by the normal approximation with continuity correction (exact 1 at
    k <= 0); enough for a report-level test."""
    if k <= 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    mu = n * p
    sd = math.sqrt(n * p * (1.0 - p))
    if sd == 0.0:
        return 0.0 if k > mu else 1.0
    return _norm_sf((k - 0.5 - mu) / sd)


def icc_anova(values: NDArray[np.float64], group_ids: NDArray[np.uint32], n_groups: int) -> float:
    """One-way ANOVA (unbalanced) estimator of the intra-class correlation, clipped to [0, 1]."""
    n = values.shape[0]
    if n_groups < 2 or n <= n_groups:
        return 0.0
    cnt = np.bincount(group_ids, minlength=n_groups).astype(np.float64)
    s = np.bincount(group_ids, weights=values, minlength=n_groups)
    mean_k = np.divide(s, cnt, out=np.zeros_like(s), where=cnt > 0)
    grand = float(values.mean())
    ssb = float(np.sum(cnt * (mean_k - grand) ** 2))
    ssw = float(np.sum((values - mean_k[group_ids]) ** 2))
    msb = ssb / (n_groups - 1)
    msw = ssw / (n - n_groups)
    m0 = (n - float(np.sum(cnt**2)) / n) / (n_groups - 1)
    den = msb + (m0 - 1.0) * msw
    if not (den > 0.0):
        return 0.0
    return float(min(max((msb - msw) / den, 0.0), 1.0))


def _initial_gradients(y: NDArray[np.float64], objective: str) -> NDArray[np.float64]:
    """The first tree's gradients at the constant start (regression: F0 - y; binary: p0 - y)."""
    if objective == "regression":
        return y.mean() - y
    if objective == "binary":
        return y.mean() - y
    # multiclass: one-vs-rest of the most frequent class (a scalar summary for the report)
    vals, cnt = np.unique(y, return_counts=True)
    top = vals[np.argmax(cnt)]
    ind = (y == top).astype(np.float64)
    return ind.mean() - ind


def _group_level_features(X: Any, ids: NDArray[np.uint32], n_groups: int) -> list[str]:
    """Columns constant within every group (group-level attributes: where pseudo-replication
    inflates a split's apparent support)."""
    import pandas as pd

    if not _is_dataframe(X):
        X = pd.DataFrame(np.asarray(X))
    out = []
    for c in X.columns:
        col = X[c]
        try:
            nun = pd.Series(np.asarray(col)).groupby(ids).nunique(dropna=False)
        except TypeError:
            continue
        if len(nun) and int(nun.max()) <= 1 and n_groups < len(col):
            out.append(str(c))
    return out


def _time_report(X: Any, tf: NDArray[np.float64], cat_cols: list[str]) -> dict[str, Any]:
    import pandas as pd

    n = tf.shape[0]
    order = np.argsort(tf, kind="stable")
    cut_t = np.quantile(tf, 0.9)
    late = tf > cut_t
    if late.sum() == 0 or late.sum() == n:
        late = np.zeros(n, dtype=bool)
        late[order[int(math.ceil(0.9 * n)) :]] = True
    early = ~late
    rep: dict[str, Any] = {
        "n_times": int(np.unique(tf).shape[0]),
        "min": float(np.min(tf)),
        "max": float(np.max(tf)),
        "last_decile_rows": int(late.sum()),
        "categorical": {},
        "out_of_range": {},
        "warnings": [],
    }
    if not _is_dataframe(X):
        X = pd.DataFrame(np.asarray(X))
    n_e = int(early.sum())
    n_l = int(late.sum())
    n_tests = max(len(X.columns), 1)
    alpha = 0.01 / n_tests  # Bonferroni over the columns
    for c in X.columns:
        name = str(c)
        col = X[c]
        if name in cat_cols:
            v = pd.Series(np.asarray(col, dtype=object)).astype(str).to_numpy()
            counts = pd.Series(v).value_counts()
            gt_all = float((counts == 1).sum()) / n
            ve = pd.Series(v[early])
            ce = ve.value_counts()
            gt_early = float((ce == 1).sum()) / max(n_e, 1)
            seen = set(ce.index)
            new_late = int(sum(1 for x in v[late] if x not in seen))
            p = _binom_sf_ge(new_late, n_l, gt_early)
            rep["categorical"][name] = {
                "good_turing_unseen_rate": gt_all,
                "good_turing_unseen_rate_first90": gt_early,
                "new_level_rate_last_decile": new_late / max(n_l, 1),
                "drift_p_value": p,
            }
            if p < alpha and new_late > 0:
                rep["warnings"].append(
                    f"{name}: {new_late / max(n_l, 1):.1%} of the last time decile's rows carry a "
                    f"level unseen before it (Good-Turing estimate {gt_early:.1%}): new levels "
                    "arrive faster than sampling explains"
                )
            continue
        try:
            x = np.asarray(col, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        xe = x[early]
        xe = xe[np.isfinite(xe)]
        xl = x[late]
        xl = xl[np.isfinite(xl)]
        if xe.size < 2 or xl.size == 0:
            continue
        lo, hi = float(xe.min()), float(xe.max())
        above = int((xl > hi).sum())
        below = int((xl < lo).sum())
        out_n = above + below
        # Exchangeable rows: a new value falls outside the range of m earlier ones w.p. 2 / (m + 1).
        p0 = 2.0 / (xe.size + 1.0)
        p = _binom_sf_ge(out_n, xl.size, p0)
        if out_n > 0:
            rep["out_of_range"][name] = {
                "rate_last_decile": out_n / xl.size,
                "above_max": above,
                "below_min": below,
                "train_min": float(np.nanmin(x)),
                "train_max": float(np.nanmax(x)),
                "p_value": p,
            }
            if p < alpha:
                rep["warnings"].append(
                    f"{name}: trends with time ({out_n / xl.size:.1%} of the last decile outside "
                    f"the range of the earlier rows); rows beyond the training range "
                    f"[{np.nanmin(x):.6g}, {np.nanmax(x):.6g}] get the edge prediction (trees do "
                    "not extrapolate)"
                )
    return rep


def build_fit_report(
    X: Any,
    y: NDArray[np.float64],
    struct: dict[str, Any],
    objective: str,
    cat_cols: list[str],
    feature_names: list[str],
    has_eval_set: bool,
    early_stopping: bool,
    has_ctr_candidates: bool,
) -> dict[str, Any]:
    """``fit_report_``: what the row structure is and which mechanisms it switched on."""
    ugain = os.environ.get("MITER_EXP_UGAIN", "").strip().lower()
    abl = {t for t in os.environ.get("MITER_EXP_GT_ABL", "").split(",") if t}
    has_g = struct["group_ids"] is not None
    has_t = struct["time_rank"] is not None
    report: dict[str, Any] = {
        "groups": None,
        "time": None,
        "mechanisms": {
            "M2_group_blocked_ctr": bool(has_g and "noctr" not in abl),
            "M3_cluster_noise": bool(has_g and ugain == "pq" and "nonoise" not in abl),
            "M3_group_sign_flips": bool(
                has_g and os.environ.get("MITER_EXP_MAXT", "") not in ("", "0") and "noflip" not in abl
            ),
            "M4_time_ordered_ctr": bool(has_t and "noctr" not in abl),
            "ctr_in_use": bool(has_ctr_candidates),
        },
        "validation": {
            "eval_set": bool(has_eval_set),
            "internal_holdout": False,
        },
        "notes": [],
    }
    if has_g:
        ids = struct["group_ids"]
        k = struct["n_groups"]
        n = ids.shape[0]
        cnt = np.bincount(ids, minlength=k).astype(np.float64)
        m_bar = float(np.sum(cnt**2) / n)  # size-weighted mean group size (Kish)
        icc = icc_anova(_initial_gradients(y, objective), ids, k)
        deff = 1.0 + (m_bar - 1.0) * icc
        gl = _group_level_features(X, ids, k) if k < n else []
        report["groups"] = {
            "n_groups": int(k),
            "mean_size": float(n / k),
            "max_size": int(np.max(cnt)),
            "singleton_share": float(np.mean(cnt == 1)),
            "icc_first_gradients": icc,
            "design_effect": deff,
            "effective_n": float(n / deff) if deff > 0 else float(n),
            "group_level_features": gl,
            "group_column": struct["group_column"],
            "group_column_is_feature": struct["group_column"] in feature_names
            if struct["group_column"]
            else False,
        }
        if not report["mechanisms"]["M3_cluster_noise"] and "nonoise" not in abl:
            report["notes"].append(
                "groups: the cluster-robust noise (M3) needs the pooled-noise engine "
                "(MITER_EXP_UGAIN=pq); without it only the CTRs are group-blocked"
            )
    if has_t:
        report["time"] = _time_report(X, struct["time_values"], cat_cols)
        report["time"]["time_column"] = struct["time_column"]
        report["time"]["time_column_is_feature"] = (
            struct["time_column"] in feature_names if struct["time_column"] else False
        )
    if (has_g or has_t) and not has_eval_set and early_stopping:
        report["notes"].append(
            "no eval_set: no early stopping. For a validation split that respects the structure "
            "use miter.structured_holdout(X, groups=..., time=...) and pass eval_set; miter never "
            "creates a hidden holdout"
        )
    return report
