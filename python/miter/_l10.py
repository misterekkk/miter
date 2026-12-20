"""MITER_EXP_L10 (research switch, off by default): R6 lever 10, a cross-fitted blend of the trees
with a kernel model on small scalar fits (notes/astra_fix_r6/SPEC_CPP.md "Lever 10 on unkeyed
scalar fits"; prototype notes/astra_fix_r6/proto/r6/astra_r6.py, repair.py, r2/astra_copy/kernel7.py).

Tokens (comma list): ``cf2`` turns the lever on (binary JOIN_CF2, regression REG_SAFE_CF2); the
repairs of the R6 fix round, each off = the original R6 behaviour:

- ``b1``: the two inner fold fits see no validation set: lr 0.15, ceil(ln(n_half) / 0.15) rounds,
  the final iterate, their own depth (off: early stopping on the outer validation set with patience
  25 and min(600, max(80, best_iteration)) rounds);
- ``b2``: binary blend weight = the root of the OOF log-loss derivative on [0, 0.5] (off: the SAFE
  two-point likelihood average of {0, 0.5});
- ``f1``: regression kernel LOO with the intercept's 1/n leverage and no zero-candidate head start;
- ``f5``: skip fits with < 4 rows or < 2 rows of a class; an unseen category mismatches every known
  one (off: it is mapped to the first training category).

The lever runs for unweighted binary and regression fits with 4..1000 training rows (<= 1000 with
``f5`` off). The blend lives in the estimator (pickled with it); ``save_model`` writes the trees only.
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Any

import numpy as np

_TOKENS = ("cf2", "b1", "b2", "f1", "f5")
# Research tokens outside "all" (prereg arms): g0 = the trees' own gate (V4 audit #2, notes/bug_triage_v4/REPORT_2.md).
# mc = multiclass Laplace-kernel blend; ard = tree-gain ARD feature-weighted kernel blend (chosen vs uniform by OOF loss).
# valgate = reject L10 blend if blended predictions do not beat outer tree-only predictions on eval_set[0].
_EXTRA = ("g0", "mc", "ard", "valgate")
N_CAP = 1000
LR_INNER = 0.15


def tokens() -> set[str]:
    raw = os.environ.get("MITER_EXP_L10", "")
    if raw in ("", "0"):
        return set()
    toks = {t.strip() for t in raw.split(",") if t.strip()}
    if "all" in toks:
        toks = set(_TOKENS)
    bad = toks - set(_TOKENS) - set(_EXTRA)
    if bad:
        raise ValueError(
            f"MITER_EXP_L10: unknown tokens {sorted(bad)}; expected all or a comma list of {_TOKENS + _EXTRA}"
        )
    return toks


# ---------------------------------------------------------------------------------------------
# Kernel features: numeric columns (training medians for missing values), categorical codes.


class _Features:
    """Column split and the training dictionaries (median fill, category codes)."""

    def __init__(self, X: Any, is_cat: list[bool]) -> None:
        self.is_cat = list(is_cat)
        cols = _columns(X)
        self.med: list[float] = []
        self.dicts: list[dict[str, int]] = []
        for j, c in enumerate(cols):
            if self.is_cat[j]:
                keys = sorted({_cat_key(v) for v in c if not _is_missing(v)})
                self.dicts.append({k: i for i, k in enumerate(keys)})
            else:
                v = np.asarray(c, dtype=np.float64)
                f = v[np.isfinite(v)]
                self.med.append(float(np.median(f)) if f.size else 0.0)

    def transform(self, X: Any, unknown_own: bool) -> tuple[np.ndarray, np.ndarray]:
        cols = _columns(X)
        num, cat = [], []
        k_num = k_cat = 0
        for j, c in enumerate(cols):
            if self.is_cat[j]:
                d = self.dicts[k_cat]
                k_cat += 1
                # Missing is a category of its own (code len(d)); unseen: -1 (f5) or code 0.
                out = np.empty(len(c), dtype=np.float64)
                for i, v in enumerate(c):
                    if _is_missing(v):
                        out[i] = len(d)
                    else:
                        code = d.get(_cat_key(v))
                        out[i] = code if code is not None else (-1.0 if unknown_own else 0.0)
                cat.append(out)
            else:
                v = np.asarray(c, dtype=np.float64).copy()
                v[~np.isfinite(v)] = self.med[k_num]
                k_num += 1
                num.append(v)
        n = _n_rows(X)
        xn = np.column_stack(num) if num else np.zeros((n, 0))
        xc = np.column_stack(cat) if cat else np.zeros((n, 0))
        return xn, xc


def _n_rows(X: Any) -> int:
    return int(X.shape[0])


def _columns(X: Any) -> list[Any]:
    if hasattr(X, "table"):  # miter.data._ArrowFrame (Arrow / Polars / DuckDB input)
        return [X.table.column(j).to_pandas().to_numpy(dtype=object) for j in range(X.shape[1])]
    if hasattr(X, "iloc"):
        return [_pandas_col(X.iloc[:, j]) for j in range(X.shape[1])]
    a = np.asarray(X)
    return [a[:, j] for j in range(a.shape[1])]


def _pandas_col(c: Any) -> Any:
    """Nullable numeric / boolean columns (Int64, boolean, Float64) as float with NaN for NA."""
    import pandas as pd

    dt = c.dtype
    if isinstance(dt, pd.api.extensions.ExtensionDtype) and not isinstance(dt, pd.CategoricalDtype) and (
        pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt)
    ):
        return c.to_numpy(dtype=np.float64, na_value=np.nan)
    return c.to_numpy()


def _is_missing(v: Any) -> bool:
    if v is None:
        return True
    try:
        return bool(isinstance(v, float) and not math.isfinite(v)) or (
            isinstance(v, np.floating) and not np.isfinite(v)
        )
    except TypeError:
        return False


def _cat_key(v: Any) -> str:
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return repr(int(v))
    return repr(v) if not isinstance(v, str) else "s:" + v


def _take(X: Any, idx: np.ndarray) -> Any:
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


class KernelPrior:
    """JOIN kernel K = (C + C^6) / 2, C = 1 - (L1 numeric rank distance + 0.5 #unequal codes) /
    max(1, p_active) (or weighted by tree-ARD weights summing to 1); centred by the training column
    means, each row's mean and the grand mean.
    Binary: GP-Laplace-style prior G = logit(d) + a Kc_q v, (I + a h Kc) v = y - d, a = pi^2 /
    (3 div), h = d (1 - d).
    Multiclass: K-class Laplace prior G_c = c_c + a Kc_q v_c, (I + a h_c Kc) v_c = I(y=c) - p_c,
    solved simultaneously via one eigendecomposition of Kc.
    Regression: kernel ridge with the intercept-aware LOO choice of a on {0} + 29 log-spaced values
    in [1e-3, 100], G = mean y + a Kc_q v."""

    def __init__(
        self,
        xn: np.ndarray,
        xc: np.ndarray,
        y: np.ndarray,
        task: str,
        f1: bool,
        n_classes: int = 0,
        num_weights: np.ndarray | None = None,
        cat_weights: np.ndarray | None = None,
    ) -> None:
        n = len(y)
        self.task = task
        self.num_act = np.flatnonzero(np.ptp(xn, axis=0) > 0) if xn.shape[1] else np.zeros(0, dtype=int)
        self.cat_act = np.flatnonzero(np.ptp(xc, axis=0) > 0) if xc.shape[1] else np.zeros(0, dtype=int)
        self.sorted = [np.sort(xn[:, j]) for j in self.num_act]
        self.n = n
        self.p = max(1, len(self.num_act) + len(self.cat_act))
        self.w_num = np.asarray(num_weights, dtype=np.float64) if num_weights is not None else None
        self.w_cat = np.asarray(cat_weights, dtype=np.float64) if cat_weights is not None else None
        self.c_vec: np.ndarray | None = None
        self.U = self._coords(xn)
        self.V = xc[:, self.cat_act].astype(np.float64) if len(self.cat_act) else np.zeros((n, 0))
        K = np.empty((n, n))
        for s, e in self._blocks(n, self.U.shape[1] + self.V.shape[1]):
            K[s:e] = self._gram(self.U[s:e], self.V[s:e])
        self.row = K.mean(axis=0)
        self.avg = float(self.row.mean())
        div = 1.0 - self.avg
        self.a = 0.0
        self.v: np.ndarray = np.zeros(n)
        if task == "bin":
            d = float(np.mean(y))
            self.c = float(_logit(min(max(d, 1e-6), 1.0 - 1e-6)))
            h = d * (1.0 - d)
            if div <= 1e-12 or h <= 0.0:
                return
            self.a = math.pi**2 / (3.0 * div)
            Kc = K - self.row[None, :] - self.row[:, None] + self.avg
            A = self.a * h * Kc
            A[np.diag_indices(n)] += 1.0
            # The prototype solves by CG (rtol 1e-7, <= 500 steps); n <= 1000: an exact solve.
            self.v = np.linalg.solve(A, y - d)
        elif task == "mc":
            y_int = y.astype(np.int64)
            k_cls = int(n_classes)
            p_c = np.clip(np.bincount(y_int, minlength=k_cls) / float(n), 1e-6, 1.0 - 1e-6)
            c_vec = np.log(p_c)
            self.c_vec = c_vec - float(c_vec.mean())
            self.c = 0.0
            if div <= 1e-12:
                self.v = np.zeros((n, k_cls), dtype=np.float64)
                return
            self.a = math.pi**2 / (3.0 * div)
            Kc = K - self.row[None, :] - self.row[:, None] + self.avg
            lam, Ue = np.linalg.eigh(0.5 * (Kc + Kc.T))
            lam = np.maximum(lam, 0.0)
            v_mc = np.empty((n, k_cls), dtype=np.float64)
            for c_idx in range(k_cls):
                h_c = float(p_c[c_idx] * (1.0 - p_c[c_idx]))
                r_c = (y_int == c_idx).astype(np.float64) - float(p_c[c_idx])
                v_mc[:, c_idx] = Ue @ ((Ue.T @ r_c) / (1.0 + self.a * h_c * lam))
            self.v = v_mc
        else:
            self.c = float(np.mean(y))
            if div <= 1e-12:
                return
            Kc = K - self.row[None, :] - self.row[:, None] + self.avg
            self.a, self.v = _krr_loo(Kc, y, f1)

    def _coords(self, xn: np.ndarray) -> np.ndarray:
        if not len(self.num_act):
            return np.zeros((len(xn), 0))
        out = np.empty((len(xn), len(self.num_act)))
        for k, j in enumerate(self.num_act):
            v = self.sorted[k]
            out[:, k] = (np.searchsorted(v, xn[:, j]) + np.searchsorted(v, xn[:, j], side="right")) / (2.0 * self.n)
        return out

    def _blocks(self, m: int, p: int) -> list[tuple[int, int]]:
        # Row blocks of the m x n x p distance temporaries, ~2.5e5 elements (2 MB) each. Each row's
        # sum over the p columns is the same reduction whatever the block: bit-identical to one
        # block. Issue #56: one block took n^2 p x 8 bytes per temporary (318 x 318 x 177: 143 MB,
        # several alive at once; 1000 rows: 1.4 GB).
        step = max(1, 250_000 // max(self.n, 1) // max(p, 1))
        return [(s, min(s + step, m)) for s in range(0, m, step)]

    def _gram(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        if self.w_num is not None or self.w_cat is not None:
            dist = np.zeros((len(U), self.n), dtype=np.float64)
            if U.shape[1] and self.w_num is not None:
                dist = (np.abs(U[:, None, :] - self.U[None, :, :]) * self.w_num[None, None, :]).sum(axis=2)
            if V.shape[1] and self.w_cat is not None:
                dist = dist + 0.5 * ((V[:, None, :] != self.V[None, :, :]) * self.w_cat[None, None, :]).sum(axis=2)
            C = 1.0 - dist
            return (C + C**6) * 0.5
        dist = np.abs(U[:, None, :] - self.U[None, :, :]).sum(axis=2) if U.shape[1] else np.zeros((len(U), self.n))
        if V.shape[1]:
            dist = dist + 0.5 * (V[:, None, :] != self.V[None, :, :]).sum(axis=2)
        C = 1.0 - dist / self.p
        return (C + C**6) * 0.5

    def predict(self, xn: np.ndarray, xc: np.ndarray) -> np.ndarray:
        m = len(xn)
        if self.task == "mc":
            assert self.c_vec is not None
            if self.a == 0.0:
                return np.broadcast_to(self.c_vec[None, :], (m, len(self.c_vec))).copy()
            U = self._coords(xn)
            V = xc[:, self.cat_act].astype(np.float64) if len(self.cat_act) else np.zeros((m, 0))
            out_mc = np.empty((m, self.v.shape[1]), dtype=np.float64)
            for s, e in self._blocks(m, U.shape[1] + V.shape[1]):
                G = self._gram(U[s:e], V[s:e])
                G = G - G.mean(axis=1, keepdims=True) - self.row[None, :] + self.avg
                out_mc[s:e] = self.c_vec[None, :] + self.a * (G @ self.v)
            out_mc -= out_mc.mean(axis=1, keepdims=True)
            return out_mc
        if self.a == 0.0:
            return np.full(m, self.c)
        U = self._coords(xn)
        V = xc[:, self.cat_act].astype(np.float64) if len(self.cat_act) else np.zeros((m, 0))
        out = np.empty(m)
        for s, e in self._blocks(m, U.shape[1] + V.shape[1]):
            G = self._gram(U[s:e], V[s:e])
            G = G - G.mean(axis=1, keepdims=True) - self.row[None, :] + self.avg
            out[s:e] = self.c + self.a * (G @ self.v)
        return out


def _tree_ard_weights(
    est_tree: Any,
    is_cat: list[bool],
    xn: np.ndarray,
    xc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Smooth Bayesian ARD weights from a fitted tree's gain importances (zero leakage: caller
    passes the inner-fold tree for OOF and the full tree for test)."""
    imp = getattr(est_tree, "feature_importances_gain_", None)
    if imp is None:
        return None
    imp = np.asarray(imp, dtype=np.float64)
    if imp.size != len(is_cat) or not (imp.sum() > 0.0):
        return None
    p_all = max(len(is_cat), 1)
    w_all = (np.maximum(imp, 0.0) / float(imp.sum())) + (0.5 / float(p_all))
    num_act = np.flatnonzero(np.ptp(xn, axis=0) > 0) if xn.shape[1] else np.zeros(0, dtype=int)
    cat_act = np.flatnonzero(np.ptp(xc, axis=0) > 0) if xc.shape[1] else np.zeros(0, dtype=int)
    num_cols = [j for j, c in enumerate(is_cat) if not c]
    cat_cols = [j for j, c in enumerate(is_cat) if c]
    wn = w_all[[num_cols[k] for k in num_act]] if len(num_act) else np.zeros(0, dtype=np.float64)
    wc = w_all[[cat_cols[k] for k in cat_act]] if len(cat_act) else np.zeros(0, dtype=np.float64)
    s = float(wn.sum() + wc.sum())
    if not (s > 0.0):
        return None
    return wn / s, wc / s


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _krr_loo(Kc: np.ndarray, y: np.ndarray, f1: bool) -> tuple[float, np.ndarray]:
    n = len(y)
    yc = y - float(np.mean(y))
    lam, Ue = np.linalg.eigh(0.5 * (Kc + Kc.T))
    lam = np.maximum(lam, 0.0)
    uty = Ue.T @ yc
    U2 = Ue * Ue
    grid = np.concatenate(([0.0], np.geomspace(1e-3, 100.0, 29)))
    best_a, best_v = 0.0, yc.copy()
    best = math.inf if f1 else float(np.mean(yc * yc))
    for a in grid:
        if a <= 0.0:
            loo = float(np.mean((yc * (n / max(n - 1.0, 1.0))) ** 2))
            if loo < best:
                best, best_a, best_v = loo, 0.0, yc.copy()
            continue
        inv_d = 1.0 / (1.0 + a * lam)
        v = Ue @ (uty * inv_d)
        dd = U2 @ inv_d - (1.0 / n if f1 else 0.0)
        if float(np.min(dd)) < 1e-9:
            continue
        loo = float(np.mean((v / dd) ** 2))
        if loo < best:
            best, best_a, best_v = loo, float(a), v
    # G = mean y + a Kc_q v with v = (I + a Kc)^-1 yc; the a = 0 candidate gives G = mean y.
    return best_a, best_v


# ---------------------------------------------------------------------------------------------
# Folds and the blend weight.


def stratified_folds(y: np.ndarray, seed: int, task: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(8800 + seed)
    if task == "bin":
        p1 = rng.permutation(np.where(y > 0.5)[0])
        p0 = rng.permutation(np.where(y <= 0.5)[0])
        f1 = np.concatenate([p1[: len(p1) // 2], p0[: len(p0) // 2]])
        f2 = np.concatenate([p1[len(p1) // 2 :], p0[len(p0) // 2 :]])
        return f1, f2
    if task == "mc":
        y_int = y.astype(np.int64)
        a_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        n_a = n_b = 0
        for c_val in np.unique(y_int):
            pc = rng.permutation(np.where(y_int == c_val)[0])
            half = len(pc) // 2
            lo, hi = pc[:half], pc[half:]
            if len(hi) > len(lo) and n_a < n_b:
                a_parts.append(hi)
                b_parts.append(lo)
                n_a += len(hi)
                n_b += len(lo)
            else:
                a_parts.append(lo)
                b_parts.append(hi)
                n_a += len(lo)
                n_b += len(hi)
        return np.concatenate(a_parts), np.concatenate(b_parts)
    order = np.argsort(y, kind="mergesort")
    a: list[int] = []
    b: list[int] = []
    for i in range(0, len(order), 2):
        if i + 1 < len(order):
            if rng.random() < 0.5:
                a.append(int(order[i]))
                b.append(int(order[i + 1]))
            else:
                b.append(int(order[i]))
                a.append(int(order[i + 1]))
        else:
            (a if len(a) <= len(b) else b).append(int(order[i]))
    return np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def blend_weight_root(f: np.ndarray, g: np.ndarray, y: np.ndarray) -> float:
    """b2: the root of D . (sigmoid(F + w D) - y) on [0, 0.5] (0 / 0.5 at a signed end)."""
    d = g - f

    def deriv(w: float) -> float:
        return float(d @ (_sigmoid(f + w * d) - y))

    if deriv(0.0) >= 0.0:
        return 0.0
    if deriv(0.5) <= 0.0:
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if deriv(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


def blend_weight_safe(f: np.ndarray, g: np.ndarray, y: np.ndarray) -> float:
    """The original R6 SAFE rule: likelihood-weighted average of w in {0, 0.5}."""
    grid = np.array([0.0, 0.5])
    z = f[:, None] + (g - f)[:, None] * grid
    ll = y @ z - np.logaddexp(0.0, z).sum(axis=0)
    ll = ll - ll.max()
    p = np.exp(ll)
    return float(grid @ (p / p.sum()))


def _log_softmax(z: np.ndarray) -> np.ndarray:
    zm = z - z.max(axis=1, keepdims=True)
    return zm - np.log(np.exp(zm).sum(axis=1, keepdims=True))


def blend_weight_mc(f: np.ndarray, diff: np.ndarray, y_int: np.ndarray) -> float:
    """Exact 1D convex root of multiclass OOF log-loss derivative on [0, 0.5]."""
    n = len(y_int)
    rows = np.arange(n)

    def deriv(w: float) -> float:
        p = np.exp(_log_softmax(f + w * diff))
        p[rows, y_int] -= 1.0
        return float(np.sum(p * diff))

    if deriv(0.0) >= 0.0:
        return 0.0
    if deriv(0.5) <= 0.0:
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if deriv(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


def _row_loss(task: str, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    if task == "bin":
        return np.logaddexp(0.0, z) - y * z
    if task == "mc":
        ls = _log_softmax(z)
        return -ls[np.arange(len(y)), y.astype(np.int64)]
    return (y - z) ** 2


def _eval_blend(
    task: str,
    y_arr: np.ndarray,
    oof_f: np.ndarray,
    oof_g: np.ndarray,
    toks: set[str],
    n_classes: int,
) -> tuple[float, float, float, float, np.ndarray]:
    """Compute (w, r, t_diff, mean_loss, diff_dir) for one OOF kernel prediction."""
    n = len(y_arr)
    vref = 1.0
    if task == "bin":
        d = float(np.mean(y_arr))
        p_oof = _sigmoid(oof_f)
        r = float(min(1.0, float(np.mean(p_oof * (1.0 - p_oof))) / max(1e-12, d * (1.0 - d))))
        cand = oof_f + r * (oof_g - oof_f)
        w = blend_weight_root(oof_f, cand, y_arr) if "b2" in toks else blend_weight_safe(oof_f, cand, y_arr)
        diff_dir = cand - oof_f
    elif task == "mc":
        y_int = y_arr.astype(np.int64)
        p_bar = np.bincount(y_int, minlength=n_classes) / float(n)
        p_oof = np.exp(_log_softmax(oof_f))
        r = float(
            min(
                1.0,
                float(np.mean(1.0 - np.sum(p_oof * p_oof, axis=1)))
                / max(1e-12, float(1.0 - np.sum(p_bar * p_bar))),
            )
        )
        diff_dir = r * (oof_g - oof_f)
        w = blend_weight_mc(oof_f, diff_dir, y_int)
    else:
        r = 1.0
        diff_dir = oof_g - oof_f
        den = float(diff_dir @ diff_dir)
        vy = float(np.var(y_arr))
        vref = vy if vy > 0.0 and math.isfinite(vy) else 1.0
        w = (
            float(np.clip((y_arr - oof_f) @ diff_dir / max(den, 1e-18 * vref), 0.0, 0.5))
            if den > 1e-18 * vref
            else 0.0
        )
    l0 = _row_loss(task, y_arr, oof_f)
    if w > 0.0:
        lw = _row_loss(task, y_arr, oof_f + w * diff_dir)
        dl = lw - l0
        se = float(np.std(dl, ddof=1)) / math.sqrt(max(n, 1))
        t_diff = -float(np.mean(dl)) / se if se > 1e-15 * (1.0 if task != "reg" else vref) else 0.0
        mean_loss = float(np.mean(lw))
    else:
        t_diff = 0.0
        mean_loss = float(np.mean(l0))
    return float(w), float(r), float(t_diff), mean_loss, diff_dir


def run(
    est: Any,
    task: str,
    X: Any,
    y_orig: np.ndarray,
    y_arr: np.ndarray,
    is_cat: list[bool],
    eval_set: Any,
    toks: set[str],
    categorical_feature: Any = "infer",
    eval_sample_weight: Any = None,
    n_classes: int = 0,
) -> dict[str, Any] | None:
    """Cross-fitted blend for a fitted estimator; returns the state stored as est._l10 (None:
    the lever did not run). Inner fits are clones of `est` (same parameters and random_state)."""
    if getattr(est, "_fit_keyed", False):  # fit(groups= / time=): no row cross-fitting (SPEC)
        return None
    n = len(y_arr)
    f5 = "f5" in toks
    use_ard_opt = "ard" in toks
    if n > N_CAP:
        return None
    if task == "mc":
        y_int = y_arr.astype(np.int64)
        if n < 4 or n_classes < 3 or int(np.min(np.bincount(y_int, minlength=n_classes))) < 2:
            return None
    elif f5 and (n < 4 or (task == "bin" and min(y_arr.sum(), n - y_arr.sum()) < 2)):
        return None
    seed = int(est.random_state) if est.random_state is not None else 0
    feats = _Features(X, is_cat)
    xn, xc = feats.transform(X, unknown_own=f5)
    f_a, f_b = stratified_folds(y_arr, seed, task)
    oof_f: np.ndarray
    oof_g: np.ndarray
    oof_g_ard: np.ndarray | None
    oof_c: np.ndarray
    if task == "mc":
        oof_f = np.zeros((n, n_classes), dtype=np.float64)
        oof_g = np.zeros((n, n_classes), dtype=np.float64)
        oof_g_ard = np.zeros((n, n_classes), dtype=np.float64) if use_ard_opt else None
        oof_c = np.zeros((n, n_classes), dtype=np.float64)
    else:
        oof_f = np.zeros(n)
        oof_g = np.zeros(n)
        oof_g_ard = np.zeros(n) if use_ard_opt else None
        oof_c = np.zeros(n)  # g0: the constant model fitted on the other half
    best_full = int(est.best_iteration_)
    inner_k: list[int] = []  # MITER_EXP_V41 diagnostics: the inner fits' RAW depths
    for tr, ho in ((f_a, f_b), (f_b, f_a)):
        inner = est.__class__(**est.get_params())
        inner._l10_inner = True
        kw: dict[str, Any] = {}
        if "b1" in toks:
            inner.set_params(learning_rate=LR_INNER, n_estimators=max(1, math.ceil(math.log(len(tr)) / LR_INNER)),
                             early_stopping_rounds=None)
        else:
            inner.set_params(learning_rate=LR_INNER, n_estimators=min(600, max(80, best_full)),
                             early_stopping_rounds=25)
            if eval_set:
                kw["eval_set"] = eval_set
                kw["eval_sample_weight"] = eval_sample_weight
        Xtr = _take(X, tr)
        # MITER_EXP_V41=l10k (research): the inner fits grow the outer fit's RELAY RAW depth.
        v41 = {t.strip() for t in os.environ.get("MITER_EXP_V41", "").split(",")}
        k_out = int(getattr(est, "_v41_outer_k", 0) or 0)
        set_k = "l10k" in v41 and k_out > 0
        if set_k:
            os.environ["MITER_V41_RAWK"] = str(k_out)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                inner.fit(Xtr, np.asarray(y_orig)[tr], categorical_feature=categorical_feature, **kw)
        finally:
            if set_k:
                os.environ.pop("MITER_V41_RAWK", None)
        inner_k.append(int(getattr(inner, "raw_depth_", 0) or 0))
        oof_f[ho] = inner._predict_raw(_take(X, ho))
        ytr = y_arr[tr]
        if task == "bin":
            d_tr = float(np.clip(np.mean(ytr), 0.5 / len(tr), 1.0 - 0.5 / len(tr)))
            oof_c[ho] = math.log(d_tr / (1.0 - d_tr))
        elif task == "mc":
            p_tr = np.clip(np.bincount(ytr.astype(np.int64), minlength=n_classes) / float(len(tr)), 1e-6, 1.0 - 1e-6)
            lc = np.log(p_tr)
            oof_c[ho] = lc - float(lc.mean())
        else:
            oof_c[ho] = float(np.mean(ytr))
        fk = _Features(Xtr, is_cat)
        xn_tr, xc_tr = fk.transform(Xtr, unknown_own=f5)
        xn_ho, xc_ho = fk.transform(_take(X, ho), unknown_own=f5)
        kp = KernelPrior(xn_tr, xc_tr, y_arr[tr], task, "f1" in toks, n_classes=n_classes)
        oof_g[ho] = kp.predict(xn_ho, xc_ho)
        if use_ard_opt and oof_g_ard is not None:
            aw = _tree_ard_weights(inner, is_cat, xn_tr, xc_tr)
            if aw is not None:
                kp_a = KernelPrior(
                    xn_tr, xc_tr, y_arr[tr], task, "f1" in toks,
                    n_classes=n_classes, num_weights=aw[0], cat_weights=aw[1],
                )
                oof_g_ard[ho] = kp_a.predict(xn_ho, xc_ho)
            else:
                oof_g_ard[ho] = oof_g[ho]
    w, r, t_diff, loss_unif, _ = _eval_blend(task, y_arr, oof_f, oof_g, toks, n_classes)
    ard_used = False
    if use_ard_opt and oof_g_ard is not None:
        w_a, r_a, t_a, loss_ard, _ = _eval_blend(task, y_arr, oof_f, oof_g_ard, toks, n_classes)
        if loss_ard < loss_unif:
            w, r, t_diff = w_a, r_a, t_a
            ard_used = True
    accepted = bool(w > 0.0 and t_diff > 1.0)
    # g0 (research token, V4 audit #2): the blend is calibrated against the cross-fitted trees, so the trees must
    # first beat the constant model by the gate's own rule (t > 1 on the per-row loss differences). On pure
    # noise the fixed-budget inner trees overfit (log loss 0.70 vs 0.65), and any near-flat kernel passed.
    t_trees = 0.0
    if "g0" in toks:
        dc = _row_loss(task, y_arr, oof_f) - _row_loss(task, y_arr, oof_c)
        sc = float(np.std(dc, ddof=1)) / math.sqrt(max(n, 1))
        floor = 1e-15 * (1.0 if task != "reg" else float(np.var(y_arr)) or 1.0)
        t_trees = -float(np.mean(dc)) / sc if sc > floor else 0.0
        accepted = accepted and t_trees > 1.0
    full: KernelPrior | None = None
    if accepted:
        aw_full = _tree_ard_weights(est, is_cat, xn, xc) if ard_used else None
        if aw_full is None:
            ard_used = False
        full = KernelPrior(
            xn, xc, y_arr, task, "f1" in toks, n_classes=n_classes,
            num_weights=aw_full[0] if aw_full is not None else None,
            cat_weights=aw_full[1] if aw_full is not None else None,
        )
    val_tree_loss: float | None = None
    val_blend_loss: float | None = None
    valgate_rejected = False
    if accepted and "valgate" in toks and eval_set and len(eval_set) >= 1:
        X_va, y_va_raw = eval_set[0]
        if X_va is not None and y_va_raw is not None and len(y_va_raw) > 0:
            raw_va = np.asarray(est._predict_raw(X_va), dtype=np.float64)
            xn_va, xc_va = feats.transform(X_va, unknown_own=f5)
            assert full is not None
            g_va = np.asarray(full.predict(xn_va, xc_va), dtype=np.float64)
            blend_va = raw_va + float(w) * float(r) * (g_va - raw_va)
            y_va_in = np.asarray(y_va_raw)
            w_va: np.ndarray | None = None
            if eval_sample_weight is not None and len(eval_sample_weight) >= 1 and eval_sample_weight[0] is not None:
                w_va = np.asarray(eval_sample_weight[0], dtype=np.float64)
            if task == "reg":
                y_va = y_va_in.astype(np.float64)
                mask = np.isfinite(y_va)
            else:
                cmap = {c: i for i, c in enumerate(est.classes_)}
                y_va = np.array([cmap.get(v, -1) for v in y_va_in], dtype=np.int64)
                mask = y_va >= 0
                if task == "bin":
                    y_va = y_va.astype(np.float64)
            if bool(np.any(mask)):
                lt = _row_loss(task, y_va[mask], raw_va[mask])
                lb = _row_loss(task, y_va[mask], blend_va[mask])
                if w_va is not None and len(w_va) == len(mask):
                    wm = np.clip(w_va[mask], 0.0, np.inf)
                    wsum = float(np.sum(wm))
                    if wsum > 0.0:
                        val_tree_loss = float(np.sum(wm * lt) / wsum)
                        val_blend_loss = float(np.sum(wm * lb) / wsum)
                if val_tree_loss is None or val_blend_loss is None:
                    val_tree_loss = float(np.mean(lt))
                    val_blend_loss = float(np.mean(lb))
                if not np.isfinite(val_blend_loss) or val_blend_loss >= val_tree_loss:
                    accepted = False
                    valgate_rejected = True
                    full = None
    state: dict[str, Any] = dict(
        w_raw=float(w), w=float(w) if accepted else 0.0, r=r, t_diff=float(t_diff), accepted=accepted,
        feats=feats if accepted else None, prior=full, f5=f5, a=float(full.a) if full is not None else 0.0,
    )
    if use_ard_opt:
        state["ard_used"] = bool(ard_used)
    if "g0" in toks:
        state["t_trees"] = float(t_trees)
    if "valgate" in toks:
        state["valgate_rejected"] = bool(valgate_rejected)
        if val_tree_loss is not None and val_blend_loss is not None:
            state["val_tree_loss"] = float(val_tree_loss)
            state["val_blend_loss"] = float(val_blend_loss)
    if os.environ.get("MITER_EXP_V41", "") not in ("", "0"):
        state["inner_k"] = inner_k
    return state


def apply(state: dict[str, Any], X: Any, raw: np.ndarray) -> np.ndarray:
    """raw + w r (G(X) - raw) for an accepted blend."""
    if not state or not state.get("accepted"):
        return raw
    xn, xc = state["feats"].transform(X, unknown_own=state["f5"])
    g = state["prior"].predict(xn, xc)
    return raw + state["w"] * state["r"] * (g - raw)


_STATE_VERSION = 1


def to_json(state: dict[str, Any]) -> str:
    """The accepted blend as a versioned JSON text (Model.kernel_prior, written by save_model).
    Floats go through Python's repr, so a load gives back the same predictions bit for bit."""
    import json

    f: _Features = state["feats"]
    p: KernelPrior = state["prior"]
    prior_d: dict[str, Any] = {
        "task": p.task, "n": p.n, "p": p.p, "a": p.a, "c": p.c, "avg": p.avg,
        "num_act": [int(j) for j in p.num_act], "cat_act": [int(j) for j in p.cat_act],
        "sorted": [s.tolist() for s in p.sorted], "U": p.U.tolist(), "V": p.V.tolist(),
        "row": p.row.tolist(), "v": p.v.tolist(),
    }
    if p.c_vec is not None:
        prior_d["c_vec"] = p.c_vec.tolist()
    if p.w_num is not None:
        prior_d["w_num"] = p.w_num.tolist()
    if p.w_cat is not None:
        prior_d["w_cat"] = p.w_cat.tolist()
    out = {
        "version": _STATE_VERSION,
        "w": state["w"], "r": state["r"], "f5": bool(state["f5"]),
        "info": {k: state[k] for k in ("w_raw", "t_diff", "accepted", "a", "t_trees", "ard_used", "valgate_rejected", "val_tree_loss", "val_blend_loss") if k in state},
        "features": {"is_cat": f.is_cat, "med": f.med, "dicts": f.dicts},
        "prior": prior_d,
    }
    return json.dumps(out, separators=(",", ":"))


def from_json(text: str) -> dict[str, Any]:
    """Inverse of to_json; refuses an unknown version."""
    import json

    d = json.loads(text)
    if d.get("version") != _STATE_VERSION:
        raise ValueError(f"kernel_prior version {d.get('version')!r} is not supported (expected {_STATE_VERSION})")
    f = _Features.__new__(_Features)
    f.is_cat = list(d["features"]["is_cat"])
    f.med = [float(x) for x in d["features"]["med"]]
    f.dicts = [{str(k): int(v) for k, v in m.items()} for m in d["features"]["dicts"]]
    q = d["prior"]
    p = KernelPrior.__new__(KernelPrior)
    p.task, p.n, p.p = q["task"], int(q["n"]), int(q["p"])
    p.a, p.c, p.avg = float(q["a"]), float(q["c"]), float(q["avg"])
    p.c_vec = np.asarray(q["c_vec"], dtype=np.float64) if "c_vec" in q else None
    p.w_num = np.asarray(q["w_num"], dtype=np.float64) if "w_num" in q else None
    p.w_cat = np.asarray(q["w_cat"], dtype=np.float64) if "w_cat" in q else None
    p.num_act = np.asarray(q["num_act"], dtype=int)
    p.cat_act = np.asarray(q["cat_act"], dtype=int)
    p.sorted = [np.asarray(s, dtype=np.float64) for s in q["sorted"]]
    p.U = np.asarray(q["U"], dtype=np.float64).reshape(p.n, len(p.num_act))
    p.V = np.asarray(q["V"], dtype=np.float64).reshape(p.n, len(p.cat_act))
    p.row = np.asarray(q["row"], dtype=np.float64)
    p.v = np.asarray(q["v"], dtype=np.float64)
    state = dict(d["info"])
    state.update(w=float(d["w"]), r=float(d["r"]), f5=bool(d["f5"]), accepted=True, feats=f, prior=p)
    return state
