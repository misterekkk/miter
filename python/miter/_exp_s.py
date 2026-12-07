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
    """Ridge (unit penalty on standardised columns, intercept free) on numeric columns, plus
    sin / cos columns of the time column at the given frequencies (cycles per time unit). The
    columns other than time enter by their training mid-rank (empirical CDF, bounded in [0, 1]);
    time enters raw."""

    def __init__(self, cols: list[Any] | None, freqs: list[float] | None = None, time_col: Any = None) -> None:
        self.cols = cols
        self.freqs = list(freqs or [])
        self.time_col = time_col
        self.coef: NDArray[np.float64] | None = None
        self.ref: dict[int, NDArray[np.float64]] | None = None  # sorted training values (not time)

    def _raw(self, X: Any) -> NDArray[np.float64]:
        Z = np.asarray(X[self.cols], dtype=np.float64)
        ranks: dict[int, NDArray[np.float64]] | None = getattr(self, "ref", None)
        if ranks is not None:
            # Every column but time enters by its training mid-rank in [0, 1] (the empirical CDF), so
            # a heavy tail neither sets the slope nor, beyond the training range, multiplies it: on
            # garments a ridge on raw `incentive` (train max 138, test rows 960 and 3600) gave a base
            # of 11.6 (clipped to the range: still 1.2) on a target in [0, 1.1]
            # (notes/grouped_temporal/verify). The time column stays raw: its slope is the trend the
            # base exists to carry past the range.
            Z = Z.copy()
            for j, ref in ranks.items():
                v = Z[:, j]
                ok = np.isfinite(v)
                if len(ref):
                    lo = np.searchsorted(ref, v[ok], side="left")
                    hi = np.searchsorted(ref, v[ok], side="right")
                    v[ok] = 0.5 * (lo + hi) / len(ref)
                Z[:, j] = v
        if self.freqs:
            t = np.asarray(X[self.time_col], dtype=np.float64)
            w = 2.0 * np.pi * np.asarray(self.freqs)[None, :] * t[:, None]
            Z = np.c_[Z, np.sin(w), np.cos(w)]
        return Z

    def _z(self, X: Any) -> NDArray[np.float64]:
        return np.nan_to_num((self._raw(X) - self.mu) / self.sd)

    def fit(self, X: Any, y: NDArray[np.float64], w: NDArray[np.float64] | None) -> LinearBase:
        if not self.cols:
            return self
        self.ref = None
        Z0 = np.asarray(X[self.cols], dtype=np.float64)
        self.ref = {j: np.sort(Z0[np.isfinite(Z0[:, j]), j]) for j, c in enumerate(self.cols) if c != self.time_col}
        Z = self._raw(X)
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


def seasonal_frequencies(t: NDArray[np.float64], r: NDArray[np.float64], alpha: float = 0.05,
                         max_peaks: int = 4) -> list[float]:
    """Periodic components of the residual r over time t (MITER_EXP_S=2), found from the data.

    The residual is averaged per distinct time value; on that series the Lomb-Scargle periodogram
    (irregular times allowed) is scanned from 1 / span to the Nyquist-like 0.5 / (median spacing),
    oversampled 5x. The null is red noise, not white: a drifting or level-shifted residual has
    most of its power at low frequencies, and a white-noise test reads that as long "periods"
    (dev: random walks got periods near the span and S got worse). So the normalised power is
    divided by the AR(1) spectrum of the current residual, (1 - rho^2) / (1 - 2 rho cos w + rho^2)
    with w = 2 pi f dt and rho its lag-1 autocorrelation (the REDFIT idea); under that null the
    ratio z is ~Exp(1). The highest z is kept when its false-alarm probability over the
    M ~ span * f_max independent frequencies, 1 - (1 - exp(-z))^M, is below alpha (the Fisher
    g-test idea for irregular times); its sinusoid is removed and the scan repeats (harmonics and
    further periods enter the same way). Returns the kept frequencies (cycles per time unit)."""
    t = np.asarray(t, dtype=np.float64)
    ut, inv = np.unique(t, return_inverse=True)
    if len(ut) < 8:
        return []
    cnt = np.bincount(inv).astype(np.float64)
    x = np.bincount(inv, weights=np.asarray(r, dtype=np.float64)) / cnt
    span = ut[-1] - ut[0]
    dt = float(np.median(np.diff(ut)))
    f_max = 0.5 / dt
    m_ind = max(int(span * f_max), 2)
    freqs = np.linspace(1.0 / span, f_max, 5 * m_ind)
    tc = ut - ut.mean()
    x = x - np.average(x, weights=cnt)
    found: list[float] = []
    for _ in range(max_peaks):
        var = float(np.average(x * x, weights=cnt))
        if var <= 0:
            break
        rho = float(np.clip(np.sum(x[1:] * x[:-1]) / np.sum(x * x), -0.99, 0.99))
        best_z, best_f = -1.0, 0.0
        for lo in range(0, len(freqs), 256):
            om = 2.0 * np.pi * freqs[lo:lo + 256][:, None]
            tau = np.arctan2((cnt * np.sin(2 * om * tc)).sum(1), (cnt * np.cos(2 * om * tc)).sum(1)) / (2 * om[:, 0])
            arg = om * (tc[None, :] - tau[:, None])
            c, s_ = np.cos(arg), np.sin(arg)
            pc = (cnt * x * c).sum(1) ** 2 / (cnt * c * c).sum(1)
            ps = (cnt * x * s_).sum(1) ** 2 / (cnt * s_ * s_).sum(1)
            red = (1.0 - rho * rho) / (1.0 - 2.0 * rho * np.cos(om[:, 0] * dt) + rho * rho)
            z = (pc + ps) / (2.0 * var * cnt.sum() / len(ut)) / red
            k = int(np.argmax(z))
            if z[k] > best_z:
                best_z, best_f = float(z[k]), float(freqs[lo + k])
        fap = 1.0 - (1.0 - np.exp(-best_z)) ** m_ind
        if fap > alpha:
            break
        found.append(best_f)
        D = np.c_[np.sin(2 * np.pi * best_f * tc), np.cos(2 * np.pi * best_f * tc)]
        coef = np.linalg.lstsq(D * np.sqrt(cnt)[:, None], x * np.sqrt(cnt), rcond=None)[0]
        x = x - D @ coef
    return found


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


def fit_s(est: Any, X: Any, y: Any, *, sample_weight: Any, eval_set: Any, fit_kw: dict[str, Any],
          seasonal: bool = False) -> None:
    """Fit the S mixture into est (a MiterRegressor or binary MiterClassifier); seasonal
    (MITER_EXP_S=2): with the detected-period candidate."""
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
    cands: dict[str, Any] = {"none": None, "lin_not": [c for c in num if c != time_col], "lin_t": num}
    y_arr = np.asarray(y, dtype=np.float64)
    yv_arr = np.asarray(yv, dtype=np.float64)
    if binary:
        # the base model on the logit scale: ridge on a smoothed working response
        p0 = np.clip(np.mean(y_arr), 1e-3, 1 - 1e-3)
        y_lin = np.log(np.clip((y_arr + p0) / 2, 1e-3, 1 - 1e-3) / np.clip(1 - (y_arr + p0) / 2, 1e-3, 1))
    else:
        y_lin = y_arr
    sw = None if sample_weight is None else np.asarray(sample_weight)
    freqs: list[float] = []
    if seasonal:
        # MITER_EXP_S=2: a fourth candidate, ridge on the numeric features + sin / cos of time at
        # the periods the residual of the lin_t base shows (seasonal_frequencies); none found:
        # it would equal lin_t and is not added.
        lin = LinearBase(num, None, time_col).fit(X, y_lin, sw)
        freqs = seasonal_frequencies(np.asarray(X[time_col], dtype=np.float64), y_lin - lin(X))
        if freqs:
            cands["season"] = num
    members = []
    losses = []
    tv = np.asarray(Xv[time_col])
    for name, cols in cands.items():
        base = LinearBase(cols, freqs if name == "season" else None, time_col).fit(X, y_lin, sw)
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
    est.s_periods_ = [1.0 / f for f in freqs]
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
