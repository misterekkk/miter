"""Python mirror of the MITER_EXP_QB per-feature rule (src/data/dataset.cpp, fit_column_quantizer) and the
label-free descriptors of task QB. The library's own decision is what the runner records (n_quantile_features);
this mirror is for descriptors and selection only (it can differ at float boundaries)."""

from __future__ import annotations

import numpy as np
import pandas as pd

TAU, BINS, MIN_DISTINCT = 0.5, 64, 64


def linear_codes(v: np.ndarray) -> np.ndarray | None:
    """Q16 linear codes of the finite values (lo/hi = 0.01% / 99.99% type-7 quantiles); None if constant."""
    f = v[np.isfinite(v)]
    if len(f) == 0:
        return None
    lo, hi = np.quantile(f, [1e-4, 1 - 1e-4])
    if hi == lo:
        lo, hi = f.min(), f.max()
    if not hi > lo:
        return None
    return np.clip(np.floor((f - lo) * (65534.0 / (hi - lo)) + 0.5), 0, 65534)


def occupancy_entropy(v: np.ndarray, bins: int = BINS) -> float:
    """Normalized entropy of the occupancy of `bins` equal-width bins of the linear codes (nan if constant)."""
    u = linear_codes(np.asarray(v, float))
    if u is None:
        return np.nan
    b = (u.astype(np.int64) * bins) // 65535
    pr = np.bincount(b, minlength=bins) / len(b)
    pr = pr[pr > 0]
    return float(-(pr * np.log(pr)).sum() / np.log(bins))


def describe_column(v: np.ndarray, tau: float = TAU) -> dict:
    v = np.asarray(v, float)
    f = v[np.isfinite(v)]
    nd = len(np.unique(f))
    h = occupancy_entropy(v)
    s = pd.Series(f)
    lo, hi = (np.quantile(f, [0.01, 0.99]) if len(f) else (np.nan, np.nan))
    iqr = np.subtract(*np.quantile(f, [0.75, 0.25])) if len(f) else np.nan
    return dict(ndist=nd, h64=h, switch=bool(nd >= MIN_DISTINCT and h == h and h < tau),
                skew=float(s.skew()) if nd > 2 else np.nan,
                # tail mass: share of rows beyond 3 IQR from the quartiles
                tail=float(np.mean((f > np.quantile(f, .75) + 3 * iqr) | (f < np.quantile(f, .25) - 3 * iqr)))
                if len(f) and iqr > 0 else 0.0,
                range_ratio=float((hi - lo) / iqr) if len(f) and iqr > 0 else np.nan)


def numeric_columns(X: pd.DataFrame) -> list:
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]


def describe_frame(X: pd.DataFrame, tau: float = TAU) -> pd.DataFrame:
    rows = []
    for c in numeric_columns(X):
        d = describe_column(pd.to_numeric(X[c], errors="coerce").to_numpy(float), tau)
        d["col"] = str(c)
        rows.append(d)
    return pd.DataFrame(rows)


def row_scale_spread(X: pd.DataFrame) -> float:
    """log10 of q90 / q10 of the per-row median |x| over the numeric columns (per-row scale variation)."""
    cols = numeric_columns(X)
    if len(cols) < 2:
        return np.nan
    a = np.abs(X[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float))
    with np.errstate(all="ignore"):
        m = np.nanmedian(a, axis=1)
    m = m[np.isfinite(m) & (m > 0)]
    if len(m) < 10:
        return np.nan
    q10, q90 = np.quantile(m, [0.1, 0.9])
    return float(np.log10(q90 / q10)) if q10 > 0 else np.inf
