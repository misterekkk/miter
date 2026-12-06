"""MITER_EXP_S (research switch): a soft-weighted linear base model under the trees for data that
drift in time (agent DRIFT's "S", notes/grouped_temporal/drift/REPORT.md; prototype on the generic
init_score path, notes/grouped_temporal/m5/REPORT.md).

Trees extrapolate flat beyond the training range of x (or of a time index). A linear base model
b(x) fitted first and handed to the booster as ``init_score`` lets the trees fit only what b leaves,
and b carries the trend past the range. Whether a linear base helps is decided on the forward
validation block V (the user's ``eval_set``): three candidates

    none | ridge on the numeric features without the time column | ridge with it

are each fitted (base on the training rows, trees on the residual by ``init_score``), and mixed with
weights from per-period validation losses (periods = the clusters of a time split):
log w_k = -z_k^2 / 2, z_k = mean(d_k) / se(d_k), d_k = loss_k - loss_best per period, i.e. a model is
down-weighted by how many standard errors it trails the best one. Prediction is the weighted sum of
the candidates' (base + trees).

Opt-in only: needs ``time=`` given as a column name of X, an ``eval_set`` and MITER_EXP_S=1. The
mixture is not saved by ``save_model`` (research prototype).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import NDArray


class LinearBase:
    """Ridge (unit penalty on standardised columns, intercept free) on numeric columns."""

    def __init__(self, cols: list[Any] | None) -> None:
        self.cols = cols
        self.coef: NDArray[np.float64] | None = None

    def _z(self, X: Any) -> NDArray[np.float64]:
        Z = np.asarray(X[self.cols], dtype=np.float64)
        return np.nan_to_num((Z - self.mu) / self.sd)

    def fit(self, X: Any, y: NDArray[np.float64], w: NDArray[np.float64] | None) -> LinearBase:
        if not self.cols:
            return self
        Z = np.asarray(X[self.cols], dtype=np.float64)
        self.mu = np.nanmean(Z, axis=0)
        self.sd = np.nanstd(Z, axis=0) + 1e-12
        Zs = np.c_[np.ones(len(Z)), np.nan_to_num((Z - self.mu) / self.sd)]
        W = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
        A = Zs.T @ (Zs * W[:, None])
        pen = np.eye(A.shape[0])
        pen[0, 0] = 0.0
        self.coef = np.linalg.solve(A + pen, Zs.T @ (W * y))
        return self

    def __call__(self, X: Any) -> NDArray[np.float64]:
        if self.coef is None:
            return np.zeros(len(X))
        Z = self._z(X)
        return np.asarray(np.c_[np.ones(len(Z)), Z] @ self.coef, dtype=np.float64)


def soft_weights(losses: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    L = np.vstack(losses)
    best = int(np.argmin(L.mean(1)))
    lw = np.zeros(len(losses))
    for k in range(len(losses)):
        if k == best or L.shape[1] < 2:
            continue
        d = L[k] - L[best]
        se = d.std(ddof=1) / np.sqrt(len(d)) + 1e-12
        z = d.mean() / se
        lw[k] = -0.5 * z * z
    w = np.exp(lw - np.max(lw))
    return np.asarray(w / w.sum(), dtype=np.float64)


def _period_losses(raw: NDArray[np.float64], y: NDArray[np.float64], t: NDArray[Any], binary: bool) -> NDArray[np.float64]:
    if binary:
        p = 1.0 / (1.0 + np.exp(-raw))
        row = -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    else:
        row = (raw - y) ** 2
    ts = np.unique(t)
    return np.array([row[t == u].mean() for u in ts])


def fit_s(est: Any, X: Any, y: Any, *, sample_weight: Any, eval_set: Any, fit_kw: dict[str, Any]) -> None:
    """Fit the S mixture into est (a MiterRegressor or binary MiterClassifier)."""
    import pandas as pd

    time_col = fit_kw.get("time")
    if not isinstance(X, pd.DataFrame) or not isinstance(time_col, str) or time_col not in X.columns:
        raise ValueError("MITER_EXP_S needs a DataFrame X and time= given as one of its columns")
    if not eval_set:
        raise ValueError("MITER_EXP_S needs an eval_set (the forward validation block)")
    Xv, yv = eval_set[0]
    binary = type(est).__name__ == "MiterClassifier"
    num = [c for c in X.columns if not isinstance(X[c].dtype, pd.CategoricalDtype)
           and np.issubdtype(np.asarray(X[c]).dtype, np.number)]
    cands = {"none": None, "lin_not": [c for c in num if c != time_col], "lin_t": num}
    y_arr = np.asarray(y, dtype=np.float64)
    yv_arr = np.asarray(yv, dtype=np.float64)
    if binary:
        # the base model on the logit scale: ridge on a smoothed working response
        p0 = np.clip(np.mean(y_arr), 1e-3, 1 - 1e-3)
        y_lin = np.log(np.clip((y_arr + p0) / 2, 1e-3, 1 - 1e-3) / np.clip(1 - (y_arr + p0) / 2, 1e-3, 1))
    else:
        y_lin = y_arr
    members = []
    losses = []
    tv = np.asarray(Xv[time_col])
    for name, cols in cands.items():
        base = LinearBase(cols).fit(X, y_lin, None if sample_weight is None else np.asarray(sample_weight))
        sub = copy.deepcopy(est)
        sub.__dict__.pop("_s_members", None)
        sub._fit_impl(X, y, sample_weight=sample_weight, eval_set=eval_set,
                      init_score=base(X), eval_init_score=base(Xv), **fit_kw)
        raw = sub._predict_raw(Xv) + base(Xv)
        yv_enc = sub._encode_targets(yv, is_fit=False) if binary else yv_arr
        losses.append(_period_losses(raw, yv_enc, tv, binary))
        members.append((name, base, sub))
    w = soft_weights(losses)
    est._s_members = [(float(wk), name, base, sub) for wk, (name, base, sub) in zip(w, members, strict=True)]
    est.s_weights_ = {name: float(wk) for wk, (name, _, _) in zip(w, members, strict=True)}
    # the estimator's own fitted state is the heaviest member's (attributes, importances)
    top = members[int(np.argmax(w))][2]
    for k, v in top.__dict__.items():
        if k != "_s_members":
            est.__dict__[k] = v


def raw_s(est: Any, X: Any) -> NDArray[np.float64]:
    out = np.zeros(len(X))
    for wk, _, base, sub in est._s_members:
        if wk < 1e-4:
            continue
        out += wk * (sub._predict_raw(X) + base(X))
    return out
