"""Combination signal (task DP, PREREG 5.6) and the research switch MITER_EXP_OBL_RIDGEGATE (B5).

The combination signal CS of a training set measures how much of the gradient a linear combination
of the continuous features explains beyond the best single feature:

- continuous features: numeric features with more than 100 distinct non-missing Q16 codes in the
  training rows (the definition of MITER_EXP_OBL_CONT); NaN -> median, standardized;
- at most 20,000 rows (a seeded sample without replacement);
- target r: the negative gradient at round 0 (regression y - mean, binary y - mean, multiclass
  1[y = k] - share_k per class) and after 50 rounds of an axis-only miter fit (m_mult 0, depth 6,
  lr 0.05, no early stopping) on the same rows (y - prediction, y - p, 1[y = k] - p_k);
- R2_ridge = 5-fold out-of-fold R^2 of RidgeCV(alphas logspace(-3, 3, 13)) of r on all continuous
  features; R2_axis = max over continuous features of the out-of-fold R^2 of a 32-quantile-bin step
  function (bin means); R2_lin1 = max over continuous features of the out-of-fold R^2 of a
  one-feature linear fit (reported only);
- CS0 / CS50 = R2_ridge - R2_axis at round 0 / 50 (multiclass: class-share-weighted mean over the
  classes); NaN with fewer than 2 continuous features.

MITER_EXP_OBL_RIDGEGATE=tau (research, off when unset): at fit, CS50 is computed on the fit's
training rows; the fit keeps its oblique splits iff CS50 > tau, else it is trained with m_mult = 0.
Needs scikit-learn. The values are kept on the estimator as ``exp_cs_``.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

CONT_THRESHOLD = 100
MAX_ROWS = 20_000
ROUNDS = 50
N_FOLDS = 5
N_QBINS = 32
_NAN_CODE = 32767

_in_gate = False  # the inner axis-only fit of the gate does not gate itself


def gate_tau() -> float | None:
    """tau of MITER_EXP_OBL_RIDGEGATE, None when unset or empty."""
    v = os.environ.get("MITER_EXP_OBL_RIDGEGATE", "")
    if v == "" or _in_gate:
        return None
    try:
        return float(v)
    except ValueError as e:
        raise ValueError(f"MITER_EXP_OBL_RIDGEGATE must be a number, got {v!r}") from e


def continuous_columns(ds: Any) -> list[int]:
    """Positions (among all features, in column order) of the continuous numeric features of a
    miter Dataset: > CONT_THRESHOLD distinct non-missing Q16 codes."""
    is_cat = list(ds.is_categorical)
    num_pos = [i for i, c in enumerate(is_cat) if not c]
    codes = np.asarray(ds.codes)
    out = []
    for j, pos in enumerate(num_pos):
        col = codes[:, j]
        col = col[col != _NAN_CODE]
        if np.unique(col).size > CONT_THRESHOLD:
            out.append(pos)
    return out


def _column(X: Any, pos: int) -> NDArray[np.float64]:
    if hasattr(X, "iloc"):
        import pandas as pd

        return np.asarray(pd.to_numeric(X.iloc[:, pos], errors="coerce"), dtype=np.float64)
    return np.asarray(np.asarray(X)[:, pos], dtype=np.float64)


def _standardize(Z: NDArray[np.float64]) -> NDArray[np.float64]:
    Z = Z.copy()
    for j in range(Z.shape[1]):
        col = Z[:, j]
        bad = ~np.isfinite(col)
        if bad.any():
            med = np.median(col[~bad]) if (~bad).any() else 0.0
            col[bad] = med
        sd = col.std()
        Z[:, j] = (col - col.mean()) / sd if sd > 0 else 0.0
    return Z


def _oof_r2(pred: NDArray[np.float64], r: NDArray[np.float64]) -> float:
    ss_tot = float(np.sum((r - r.mean()) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    return 1.0 - float(np.sum((r - pred) ** 2)) / ss_tot


def _r2_triplet(Z: NDArray[np.float64], r: NDArray[np.float64], seed: int) -> tuple[float, float, float]:
    """(R2_ridge, R2_axis, R2_lin1) out of fold."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    n, q = Z.shape
    folds = list(KFold(N_FOLDS, shuffle=True, random_state=seed).split(Z))
    p_ridge = np.zeros(n)
    p_axis = np.zeros((q, n))
    p_lin = np.zeros((q, n))
    for tr, te in folds:
        m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Z[tr], r[tr])
        p_ridge[te] = m.predict(Z[te])
        mu = r[tr].mean()
        for j in range(q):
            x_tr, x_te = Z[tr, j], Z[te, j]
            edges = np.unique(np.quantile(x_tr, np.linspace(0.0, 1.0, N_QBINS + 1)[1:-1]))
            b_tr = np.searchsorted(edges, x_tr, side="right")
            b_te = np.searchsorted(edges, x_te, side="right")
            sums = np.bincount(b_tr, weights=r[tr], minlength=edges.size + 1)
            cnts = np.bincount(b_tr, minlength=edges.size + 1)
            means = np.where(cnts > 0, sums / np.maximum(cnts, 1), mu)
            p_axis[j, te] = means[b_te]
            xc = x_tr - x_tr.mean()
            den = float(xc @ xc)
            slope = float(xc @ (r[tr] - mu)) / den if den > 0 else 0.0
            p_lin[j, te] = mu + slope * (x_te - x_tr.mean())
    return (
        _oof_r2(p_ridge, r),
        max(_oof_r2(p_axis[j], r) for j in range(q)),
        max(_oof_r2(p_lin[j], r) for j in range(q)),
    )


def _targets(task: str, y: NDArray[np.float64], pred: NDArray[np.float64] | None, k: int) -> NDArray[np.float64]:
    """Negative gradients, one column per class (multiclass) or one column."""
    if task == "multiclass":
        onehot = np.zeros((y.size, k))
        onehot[np.arange(y.size), y.astype(int)] = 1.0
        base = onehot.mean(axis=0, keepdims=True) if pred is None else pred
        return onehot - base
    base = np.full(y.size, y.mean()) if pred is None else pred
    return (y - base)[:, None]


def combination_signal(
    X: Any,
    y: Any,
    task: str,
    *,
    ds: Any = None,
    n_jobs: int = 1,
    seed: int = 0,
    max_rows: int = MAX_ROWS,
) -> dict[str, float]:
    """CS0 / CS50 and the descriptors of PREREG 5.6 / 5.8 for one training set.

    task: "regression", "binary" or "multiclass" (y = class index 0..K-1 for multiclass, 0/1 for
    binary). ds: the miter Dataset of X (built here when None)."""
    global _in_gate
    from . import Dataset, MiterClassifier, MiterRegressor

    y_arr = np.asarray(y, dtype=np.float64)
    if ds is None:
        ds = Dataset(X)
    cont = continuous_columns(ds)
    n = y_arr.size
    p = len(list(ds.is_categorical))
    out: dict[str, float] = {"n_cont": float(len(cont)), "share_cont": len(cont) / max(p, 1)}
    keys = ("CS0", "CS50", "R2_ridge0", "R2_axis0", "R2_lin1_0", "R2_ridge50", "R2_axis50", "R2_lin1_50")
    out.update({kk: float("nan") for kk in keys})
    out["mean_abs_corr"] = float("nan")
    if len(cont) < 2:
        return out
    rows = np.arange(n)
    if n > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))
    Z = _standardize(np.column_stack([_column(X, pos)[rows] for pos in cont]))
    ys = y_arr[rows]
    c = np.atleast_2d(np.asarray(np.corrcoef(Z, rowvar=False), dtype=np.float64))
    iu = np.triu_indices(len(cont), 1)
    out["mean_abs_corr"] = float(np.nanmean(np.abs(c[iu])))
    k = int(ys.max()) + 1 if task == "multiclass" else 1
    weights = np.bincount(ys.astype(int), minlength=k) / ys.size if task == "multiclass" else np.ones(1)

    Xs = X.iloc[rows] if hasattr(X, "iloc") else np.asarray(X)[rows]
    est: Any
    if task == "regression":
        est = MiterRegressor(m_mult=0, max_depth=6, learning_rate=0.05, n_estimators=ROUNDS,
                             early_stopping_rounds=0, random_state=seed, n_jobs=n_jobs)
    else:
        est = MiterClassifier(m_mult=0, max_depth=6, learning_rate=0.05, n_estimators=ROUNDS,
                              early_stopping_rounds=0, random_state=seed, n_jobs=n_jobs)
    _in_gate = True
    try:
        est.fit(Xs, ys)
    finally:
        _in_gate = False
    if task == "regression":
        pred50 = est.predict(Xs)
    elif task == "binary":
        pred50 = est.predict_proba(Xs)[:, 1]
    else:
        proba = est.predict_proba(Xs)
        pred50 = np.zeros((ys.size, k))
        pred50[:, np.asarray(est.classes_, dtype=int)] = proba

    for tag, pred in (("0", None), ("50", pred50)):
        R = _targets(task, ys, pred, k)
        trip = np.array([_r2_triplet(Z, R[:, j], seed) for j in range(R.shape[1])])
        w = weights if R.shape[1] > 1 else np.ones(1)
        ridge, axis, lin1 = (float(np.sum(w * trip[:, i])) for i in range(3))
        out["R2_ridge" + tag] = ridge
        out["R2_axis" + tag] = axis
        out["R2_lin1_" + tag] = lin1
        out["CS" + tag] = ridge - axis
    return out
