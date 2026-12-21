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
# nys = scalable Nystrom landmark L10 blend for 1000 < n <= 50000; nys_res = post-tree residual Nystrom smoothing;
# nys_matern = use smooth Matern-3/2 kernel inside NystromKernelPrior instead of JOIN.
# hyb2 = native 2-basis hybrid (Sym + Leafwise); hyb3 = 3-basis (+ ARD-Nystrom Matern-3/2);
# hyb4 = 4-basis (+ ARD-Nystrom JOIN); tau2 = James-Stein shrinkage threshold tau=2.0 (default 1.5).
_EXTRA = ("g0", "mc", "ard", "valgate", "nys", "nys_res", "nys_matern", "hyb2", "hyb3", "hyb4", "tau2")
N_CAP = 1000
N_CAP_NYS = 50000
M_NYS = 512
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
    if not hasattr(X, "iloc") and hasattr(getattr(X, "table", None), "column"):  # miter.data._ArrowFrame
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


class NystromKernelPrior:
    """Scalable Nystrom landmark approximation of the rank-space JOIN or Matern-3/2 kernel.
    Supports exact Woodbury LOO ridge regression and Woodbury Laplace binary/multiclass fits
    in O(n m^2) time and O(n m) memory (m <= M_NYS). Works for both direct prior and residual
    smoothing (is_residual=True fits target residuals directly)."""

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
        kernel: str = "join",
        seed: int = 0,
        m_landmarks: int = M_NYS,
        is_residual: bool = False,
    ) -> None:
        n = len(y)
        self.task = task
        self.kernel = kernel
        self.is_residual = is_residual
        self.num_act = np.flatnonzero(np.ptp(xn, axis=0) > 0) if xn.shape[1] else np.zeros(0, dtype=int)
        self.cat_act = np.flatnonzero(np.ptp(xc, axis=0) > 0) if xc.shape[1] else np.zeros(0, dtype=int)
        self.sorted = [np.sort(xn[:, j]) for j in self.num_act]
        self.n = n
        self.p = max(1, len(self.num_act) + len(self.cat_act))
        self.w_num = np.asarray(num_weights, dtype=np.float64) if num_weights is not None else None
        self.w_cat = np.asarray(cat_weights, dtype=np.float64) if cat_weights is not None else None
        self.c_vec: np.ndarray | None = None
        self.c = 0.0
        self.a = 0.0
        U = self._coords(xn)
        V = xc[:, self.cat_act].astype(np.float64) if len(self.cat_act) else np.zeros((n, 0))
        m = min(m_landmarks, n)
        idx = self._pick_landmarks(y, task, m, seed, is_residual)
        self.Um = U[idx].copy()
        self.Vm = V[idx].copy()
        self.m = len(idx)
        Kmm = np.empty((self.m, self.m), dtype=np.float64)
        for s, e in self._blocks(self.m, self.Um.shape[1] + self.Vm.shape[1]):
            Kmm[s:e] = self._gram(self.Um[s:e], self.Vm[s:e])
        em, Um_eig = np.linalg.eigh(0.5 * (Kmm + Kmm.T))
        emax = float(em.max()) if em.size else 0.0
        keep_m = em > max(1e-8 * emax, 1e-12)
        if not np.any(keep_m):
            self.proj = np.zeros((self.m, 0), dtype=np.float64)
            self.phi_mean = np.zeros(0, dtype=np.float64)
            self.coef: np.ndarray = np.zeros((0, n_classes) if (task == "mc") else 0, dtype=np.float64)
            return
        self.proj = Um_eig[:, keep_m] / np.sqrt(em[keep_m])
        r_dim = self.proj.shape[1]
        Phi = self._embed(U, V)
        self.phi_mean = Phi.mean(axis=0)
        Phi_c = Phi - self.phi_mean[None, :]
        diag_var = float(np.mean(np.sum(Phi_c * Phi_c, axis=1)))
        div = max(diag_var, 1e-12)
        G_mat = Phi_c.T @ Phi_c
        lam, W_eig = np.linalg.eigh(0.5 * (G_mat + G_mat.T))
        lam = np.maximum(lam, 0.0)
        lmax = float(lam.max()) if lam.size else 0.0
        keep_r = lam > max(1e-10 * lmax, 1e-15)
        if not np.any(keep_r) or div <= 1e-12:
            self.coef = np.zeros((r_dim, n_classes) if (task == "mc") else r_dim, dtype=np.float64)
            return
        lam = lam[keep_r]
        W_eig = W_eig[:, keep_r]
        if is_residual or task == "reg":
            if task == "mc" and is_residual:
                ym_vec = y.mean(axis=0)
                self.c_vec = ym_vec
                yc_mat = y - ym_vec[None, :]
                coef_mc = np.empty((r_dim, n_classes), dtype=np.float64)
                a_sum = 0.0
                for c_idx in range(n_classes):
                    a_c, w_c = self._woodbury_loo_1d(Phi_c, W_eig, lam, yc_mat[:, c_idx], f1)
                    coef_mc[:, c_idx] = w_c
                    a_sum += a_c
                self.a = a_sum / float(max(n_classes, 1))
                self.coef = coef_mc
            else:
                self.c = float(np.mean(y))
                yc = y - self.c
                self.a, self.coef = self._woodbury_loo_1d(Phi_c, W_eig, lam, yc, f1)
        elif task == "bin":
            d = float(np.mean(y))
            self.c = float(_logit(min(max(d, 1e-6), 1.0 - 1e-6)))
            h = d * (1.0 - d)
            if h <= 0.0:
                self.coef = np.zeros(r_dim, dtype=np.float64)
                return
            self.a = math.pi**2 / (3.0 * div)
            rhs = W_eig.T @ (Phi_c.T @ (y - d))
            self.coef = W_eig @ ((self.a * rhs) / (1.0 + self.a * h * lam))
        else:
            y_int = y.astype(np.int64)
            counts = np.bincount(y_int, minlength=n_classes).astype(np.float64)
            p_c = np.clip(counts / float(n), 1e-6, 1.0 - 1e-6)
            lc = np.log(p_c)
            self.c_vec = lc - float(lc.mean())
            self.a = math.pi**2 / (3.0 * div)
            coef_mc = np.empty((r_dim, n_classes), dtype=np.float64)
            for c_idx in range(n_classes):
                h_c = float(p_c[c_idx] * (1.0 - p_c[c_idx]))
                r_c = (y_int == c_idx).astype(np.float64) - float(p_c[c_idx])
                rhs_c = W_eig.T @ (Phi_c.T @ r_c)
                coef_mc[:, c_idx] = W_eig @ ((self.a * rhs_c) / (1.0 + self.a * h_c * lam))
            self.coef = coef_mc

    @staticmethod
    def _pick_landmarks(
        y: np.ndarray, task: str, m: int, seed: int, is_residual: bool
    ) -> np.ndarray:
        n = len(y)
        if m >= n:
            return np.arange(n, dtype=np.int64)
        rng = np.random.default_rng(8800 + seed)
        if not is_residual and task in ("bin", "mc") and y.ndim == 1:
            y_int = y.astype(np.int64)
            parts: list[np.ndarray] = []
            classes, cnts = np.unique(y_int, return_counts=True)
            alloc = np.maximum(1, np.round(m * cnts / float(n)).astype(np.int64))
            for c_val, k_c in zip(classes, alloc, strict=True):
                idx_c = np.where(y_int == c_val)[0]
                k_take = min(int(k_c), len(idx_c))
                parts.append(rng.choice(idx_c, size=k_take, replace=False))
            sel = np.concatenate(parts)
            if len(sel) > m:
                sel = rng.choice(sel, size=m, replace=False)
            elif len(sel) < m:
                rem = np.setdiff1d(np.arange(n, dtype=np.int64), sel, assume_unique=True)
                sel = np.concatenate([sel, rng.choice(rem, size=min(m - len(sel), len(rem)), replace=False)])
            return np.sort(sel)
        return np.sort(rng.choice(n, size=m, replace=False))

    @staticmethod
    def _woodbury_loo_1d(
        Phi_c: np.ndarray,
        W_eig: np.ndarray,
        lam: np.ndarray,
        yc: np.ndarray,
        f1: bool,
    ) -> tuple[float, np.ndarray]:
        n = len(yc)
        r_dim = Phi_c.shape[1]
        sy = W_eig.T @ (Phi_c.T @ yc)
        Q = Phi_c @ (W_eig / np.sqrt(lam)[None, :])
        Q2 = Q * Q
        grid = np.concatenate(([0.0], np.geomspace(1e-3, 100.0, 29)))
        best_a = 0.0
        best_coef = np.zeros(r_dim, dtype=np.float64)
        best = math.inf if f1 else float(np.mean(yc * yc))
        inv_n = (1.0 / float(n)) if f1 else 0.0
        for a in grid:
            if a <= 0.0:
                loo = float(np.mean((yc * (n / max(n - 1.0, 1.0))) ** 2))
                if loo < best:
                    best, best_a, best_coef = loo, 0.0, np.zeros(r_dim, dtype=np.float64)
                continue
            shrink = (a * lam) / (1.0 + a * lam)
            h_diag = Q2 @ shrink + inv_n
            denom = 1.0 - h_diag
            if float(np.min(denom)) < 1e-6:
                continue
            coef = W_eig @ ((a * sy) / (1.0 + a * lam))
            resid = yc - (Phi_c @ coef)
            loo = float(np.mean((resid / denom) ** 2))
            if loo < best:
                best, best_a, best_coef = loo, float(a), coef
        return best_a, best_coef

    def _coords(self, xn: np.ndarray) -> np.ndarray:
        if not len(self.num_act):
            return np.zeros((len(xn), 0), dtype=np.float64)
        out = np.empty((len(xn), len(self.num_act)), dtype=np.float64)
        for k, j in enumerate(self.num_act):
            v = self.sorted[k]
            out[:, k] = (np.searchsorted(v, xn[:, j]) + np.searchsorted(v, xn[:, j], side="right")) / (2.0 * self.n)
        return out

    def _blocks(self, m_rows: int, p_cols: int) -> list[tuple[int, int]]:
        step = max(1, 250_000 // max(self.m, 1) // max(p_cols, 1))
        return [(s, min(s + step, m_rows)) for s in range(0, m_rows, step)]

    def _gram(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        if self.kernel == "matern32":
            if self.w_num is not None or self.w_cat is not None:
                d2 = np.zeros((len(U), self.m), dtype=np.float64)
                if U.shape[1] and self.w_num is not None:
                    nz = np.flatnonzero(self.w_num > 0.0)
                    if nz.size:
                        diff = U[:, None, nz] - self.Um[None, :, nz]
                        d2 = ((diff * diff) * self.w_num[None, None, nz]).sum(axis=2)
                if V.shape[1] and self.w_cat is not None:
                    nzc = np.flatnonzero(self.w_cat > 0.0)
                    if nzc.size:
                        d2 = d2 + 0.5 * ((V[:, None, nzc] != self.Vm[None, :, nzc]) * self.w_cat[None, None, nzc]).sum(axis=2)
                r = np.sqrt(3.0 * np.maximum(d2, 0.0))
                return (1.0 + r) * np.exp(-r)
            d2 = np.zeros((len(U), self.m), dtype=np.float64)
            if U.shape[1]:
                diff = U[:, None, :] - self.Um[None, :, :]
                d2 = (diff * diff).sum(axis=2)
            if V.shape[1]:
                d2 = d2 + 0.5 * (V[:, None, :] != self.Vm[None, :, :]).sum(axis=2)
            r = np.sqrt(3.0 * np.maximum(d2, 0.0) / float(self.p))
            return (1.0 + r) * np.exp(-r)
        if self.w_num is not None or self.w_cat is not None:
            dist = np.zeros((len(U), self.m), dtype=np.float64)
            if U.shape[1] and self.w_num is not None:
                nz = np.flatnonzero(self.w_num > 0.0)
                if nz.size:
                    diff = U[:, None, nz] - self.Um[None, :, nz]
                    dist = (np.abs(diff) * self.w_num[None, None, nz]).sum(axis=2)
            if V.shape[1] and self.w_cat is not None:
                nzc = np.flatnonzero(self.w_cat > 0.0)
                if nzc.size:
                    dist = dist + 0.5 * ((V[:, None, nzc] != self.Vm[None, :, nzc]) * self.w_cat[None, None, nzc]).sum(axis=2)
            C = np.clip(1.0 - dist, 0.0, 1.0)
            return (C + C**6) * 0.5
        dist = np.abs(U[:, None, :] - self.Um[None, :, :]).sum(axis=2) if U.shape[1] else np.zeros((len(U), self.m))
        if V.shape[1]:
            dist = dist + 0.5 * (V[:, None, :] != self.Vm[None, :, :]).sum(axis=2)
        C = np.clip(1.0 - dist / float(self.p), 0.0, 1.0)
        return (C + C**6) * 0.5

    def _embed(self, U: np.ndarray, V: np.ndarray) -> np.ndarray:
        m_rows = len(U)
        out = np.empty((m_rows, self.proj.shape[1]), dtype=np.float64)
        for s, e in self._blocks(m_rows, U.shape[1] + V.shape[1]):
            out[s:e] = self._gram(U[s:e], V[s:e]) @ self.proj
        return out

    def predict(self, xn: np.ndarray, xc: np.ndarray) -> np.ndarray:
        m_rows = len(xn)
        if self.task == "mc":
            assert self.c_vec is not None
            if self.a == 0.0 or self.proj.shape[1] == 0:
                return np.broadcast_to(self.c_vec[None, :], (m_rows, len(self.c_vec))).copy()
            U = self._coords(xn)
            V = xc[:, self.cat_act].astype(np.float64) if len(self.cat_act) else np.zeros((m_rows, 0))
            Phi_c = self._embed(U, V) - self.phi_mean[None, :]
            out_mc = self.c_vec[None, :] + (Phi_c @ self.coef)
            out_mc -= out_mc.mean(axis=1, keepdims=True)
            return out_mc
        if self.a == 0.0 or self.proj.shape[1] == 0:
            return np.full(m_rows, self.c, dtype=np.float64)
        U = self._coords(xn)
        V = xc[:, self.cat_act].astype(np.float64) if len(self.cat_act) else np.zeros((m_rows, 0))
        Phi_c = self._embed(U, V) - self.phi_mean[None, :]
        return self.c + (Phi_c @ self.coef)


def _eval_res_step(
    task: str,
    y_arr: np.ndarray,
    oof_f: np.ndarray,
    oof_g: np.ndarray,
    n_classes: int,
) -> tuple[float, float, float]:
    """Exact 1D line search for additive residual smoothing raw + gamma * g_res."""
    n = len(y_arr)
    vref = 1.0
    if task == "bin":
        def deriv_b(w: float) -> float:
            return float(oof_g @ (_sigmoid(oof_f + w * oof_g) - y_arr))
        if deriv_b(0.0) >= 0.0:
            gamma = 0.0
        elif deriv_b(4.0) <= 0.0:
            gamma = 4.0
        else:
            lo, hi = 0.0, 4.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if deriv_b(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-12:
                    break
            gamma = 0.5 * (lo + hi)
    elif task == "mc":
        y_int = y_arr.astype(np.int64)
        rows = np.arange(n)
        def deriv_m(w: float) -> float:
            p = np.exp(_log_softmax(oof_f + w * oof_g))
            p[rows, y_int] -= 1.0
            return float(np.sum(p * oof_g))
        if deriv_m(0.0) >= 0.0:
            gamma = 0.0
        elif deriv_m(4.0) <= 0.0:
            gamma = 4.0
        else:
            lo, hi = 0.0, 4.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if deriv_m(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-12:
                    break
            gamma = 0.5 * (lo + hi)
    else:
        den = float(oof_g @ oof_g)
        vy = float(np.var(y_arr))
        vref = vy if vy > 0.0 and math.isfinite(vy) else 1.0
        gamma = (
            float(np.clip((y_arr - oof_f) @ oof_g / max(den, 1e-18 * vref), 0.0, 1.5))
            if den > 1e-18 * vref
            else 0.0
        )
    l0 = _row_loss(task, y_arr, oof_f)
    if gamma > 0.0:
        lw = _row_loss(task, y_arr, oof_f + gamma * oof_g)
        dl = lw - l0
        se = float(np.std(dl, ddof=1)) / math.sqrt(max(n, 1))
        t_diff = -float(np.mean(dl)) / se if se > 1e-15 * (1.0 if task != "reg" else vref) else 0.0
        mean_loss = float(np.mean(lw))
    else:
        t_diff = 0.0
        mean_loss = float(np.mean(l0))
    return float(gamma), float(t_diff), mean_loss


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
    use_nys = "nys" in toks
    use_nys_res = "nys_res" in toks
    nys_kernel = "matern32" if "nys_matern" in toks else "join"
    is_nys_size = n > N_CAP and n <= N_CAP_NYS
    if n > N_CAP_NYS:
        return None
    if is_nys_size and not (use_nys or use_nys_res):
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
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]] = []
    for fi_idx, (tr, ho) in enumerate(((f_a, f_b), (f_b, f_a))):
        inner = est.__class__(**est.get_params())
        inner._l10_inner = True
        kw: dict[str, Any] = {}
        if "b1" in toks:
            inner.set_params(learning_rate=LR_INNER, n_estimators=max(1, math.ceil(math.log(len(tr)) / LR_INNER)),
                             early_stopping_rounds=None)
        elif is_nys_size:
            inner.set_params(learning_rate=LR_INNER, n_estimators=min(400, max(80, best_full // 3)),
                             early_stopping_rounds=25)
            if eval_set:
                kw["eval_set"] = eval_set
                kw["eval_sample_weight"] = eval_sample_weight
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
        if use_nys_res and (is_nys_size or not use_nys):
            fold_cache.append((tr, ho, xn_tr, xc_tr, xn_ho, xc_ho, inner))
        else:
            if is_nys_size:
                kp_nys = NystromKernelPrior(
                    xn_tr, xc_tr, y_arr[tr], task, "f1" in toks,
                    n_classes=n_classes, kernel=nys_kernel, seed=seed + fi_idx * 17,
                )
                oof_g[ho] = kp_nys.predict(xn_ho, xc_ho)
                if use_ard_opt and oof_g_ard is not None:
                    aw = _tree_ard_weights(inner, is_cat, xn_tr, xc_tr)
                    if aw is not None:
                        kp_a_nys = NystromKernelPrior(
                            xn_tr, xc_tr, y_arr[tr], task, "f1" in toks,
                            n_classes=n_classes, num_weights=aw[0], cat_weights=aw[1],
                            kernel=nys_kernel, seed=seed + fi_idx * 17,
                        )
                        oof_g_ard[ho] = kp_a_nys.predict(xn_ho, xc_ho)
                    else:
                        oof_g_ard[ho] = oof_g[ho]
            else:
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
    is_res_mode = bool(use_nys_res and (is_nys_size or not use_nys))
    mode = "res" if is_res_mode else "blend"
    ard_used = False
    if is_res_mode:
        # Build OOF working residuals once all oof_f are filled.
        if task == "reg":
            resid_all = y_arr - oof_f
        elif task == "bin":
            resid_all = y_arr - _sigmoid(oof_f)
        else:
            p_all = np.exp(_log_softmax(oof_f))
            oh = np.zeros_like(p_all)
            oh[np.arange(n), y_arr.astype(np.int64)] = 1.0
            resid_all = oh - p_all
        for fi_idx, (tr, ho, xn_tr, xc_tr, xn_ho, xc_ho, inner) in enumerate(fold_cache):
            kp_r = NystromKernelPrior(
                xn_tr, xc_tr, resid_all[tr], task, "f1" in toks,
                n_classes=n_classes, kernel=nys_kernel, seed=seed + fi_idx * 17, is_residual=True,
            )
            oof_g[ho] = kp_r.predict(xn_ho, xc_ho)
            if use_ard_opt and oof_g_ard is not None:
                aw = _tree_ard_weights(inner, is_cat, xn_tr, xc_tr)
                if aw is not None:
                    kp_ra = NystromKernelPrior(
                        xn_tr, xc_tr, resid_all[tr], task, "f1" in toks,
                        n_classes=n_classes, num_weights=aw[0], cat_weights=aw[1],
                        kernel=nys_kernel, seed=seed + fi_idx * 17, is_residual=True,
                    )
                    oof_g_ard[ho] = kp_ra.predict(xn_ho, xc_ho)
                else:
                    oof_g_ard[ho] = oof_g[ho]
        w, t_diff, loss_unif = _eval_res_step(task, y_arr, oof_f, oof_g, n_classes)
        r = 1.0
        if use_ard_opt and oof_g_ard is not None:
            w_a, t_a, loss_ard = _eval_res_step(task, y_arr, oof_f, oof_g_ard, n_classes)
            if loss_ard < loss_unif:
                w, t_diff = w_a, t_a
                ard_used = True
    else:
        w, r, t_diff, loss_unif, _ = _eval_blend(task, y_arr, oof_f, oof_g, toks, n_classes)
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
    full: KernelPrior | NystromKernelPrior | None = None
    if accepted:
        aw_full = _tree_ard_weights(est, is_cat, xn, xc) if ard_used else None
        if aw_full is None:
            ard_used = False
        if is_res_mode:
            if task == "reg":
                y_fit_full = y_arr - oof_f
            elif task == "bin":
                y_fit_full = y_arr - _sigmoid(oof_f)
            else:
                p_all = np.exp(_log_softmax(oof_f))
                oh = np.zeros_like(p_all)
                oh[np.arange(n), y_arr.astype(np.int64)] = 1.0
                y_fit_full = oh - p_all
            full = NystromKernelPrior(
                xn, xc, y_fit_full, task, "f1" in toks, n_classes=n_classes,
                num_weights=aw_full[0] if aw_full is not None else None,
                cat_weights=aw_full[1] if aw_full is not None else None,
                kernel=nys_kernel, seed=seed, is_residual=True,
            )
        elif is_nys_size:
            full = NystromKernelPrior(
                xn, xc, y_arr, task, "f1" in toks, n_classes=n_classes,
                num_weights=aw_full[0] if aw_full is not None else None,
                cat_weights=aw_full[1] if aw_full is not None else None,
                kernel=nys_kernel, seed=seed,
            )
        else:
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
            blend_va = (raw_va + float(w) * float(r) * g_va) if mode == "res" else (raw_va + float(w) * float(r) * (g_va - raw_va))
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
        mode=mode,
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
    """raw + w r (G(X) - raw) for blend mode, or raw + w r G(X) for residual mode."""
    if not state or not state.get("accepted"):
        return raw
    xn, xc = state["feats"].transform(X, unknown_own=state["f5"])
    g = state["prior"].predict(xn, xc)
    if state.get("mode") == "res":
        return raw + state["w"] * state["r"] * g
    return raw + state["w"] * state["r"] * (g - raw)


_STATE_VERSION = 1
_STATE_VERSION_NYS = 2


def to_json(state: dict[str, Any]) -> str:
    """The accepted blend as a versioned JSON text (Model.kernel_prior, written by save_model).
    Floats go through Python's repr, so a load gives back the same predictions bit for bit."""
    import json

    f: _Features = state["feats"]
    p = state["prior"]
    is_nys = isinstance(p, NystromKernelPrior)
    mode = str(state.get("mode", "blend"))
    if is_nys:
        prior_d: dict[str, Any] = {
            "kind": "nystrom", "kernel": p.kernel, "is_residual": bool(p.is_residual),
            "task": p.task, "n": p.n, "m": p.m, "p": p.p, "a": p.a, "c": p.c,
            "num_act": [int(j) for j in p.num_act], "cat_act": [int(j) for j in p.cat_act],
            "sorted": [s.tolist() for s in p.sorted],
            "Um": p.Um.tolist(), "Vm": p.Vm.tolist(),
            "proj": p.proj.tolist(), "phi_mean": p.phi_mean.tolist(), "coef": p.coef.tolist(),
        }
    else:
        prior_d = {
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
    ver = _STATE_VERSION_NYS if (is_nys or mode != "blend") else _STATE_VERSION
    out: dict[str, Any] = {
        "version": ver,
        "w": state["w"], "r": state["r"], "f5": bool(state["f5"]),
        "info": {k: state[k] for k in ("w_raw", "t_diff", "accepted", "a", "t_trees", "ard_used", "valgate_rejected", "val_tree_loss", "val_blend_loss") if k in state},
        "features": {"is_cat": f.is_cat, "med": f.med, "dicts": f.dicts},
        "prior": prior_d,
    }
    if ver == _STATE_VERSION_NYS:
        out["mode"] = mode
    return json.dumps(out, separators=(",", ":"))


def from_json(text: str) -> dict[str, Any]:
    """Inverse of to_json; refuses an unknown version."""
    import json

    d = json.loads(text)
    ver = d.get("version")
    if ver not in (_STATE_VERSION, _STATE_VERSION_NYS):
        raise ValueError(f"kernel_prior version {ver!r} is not supported (expected {_STATE_VERSION} or {_STATE_VERSION_NYS})")
    f = _Features.__new__(_Features)
    f.is_cat = list(d["features"]["is_cat"])
    f.med = [float(x) for x in d["features"]["med"]]
    f.dicts = [{str(k): int(v) for k, v in m.items()} for m in d["features"]["dicts"]]
    q = d["prior"]
    if q.get("kind") == "nystrom":
        pn = NystromKernelPrior.__new__(NystromKernelPrior)
        pn.task, pn.kernel, pn.is_residual = q["task"], str(q["kernel"]), bool(q["is_residual"])
        pn.n, pn.m, pn.p = int(q["n"]), int(q["m"]), int(q["p"])
        pn.a, pn.c = float(q["a"]), float(q["c"])
        pn.c_vec = np.asarray(q["c_vec"], dtype=np.float64) if "c_vec" in q else None
        pn.w_num = np.asarray(q["w_num"], dtype=np.float64) if "w_num" in q else None
        pn.w_cat = np.asarray(q["w_cat"], dtype=np.float64) if "w_cat" in q else None
        pn.num_act = np.asarray(q["num_act"], dtype=int)
        pn.cat_act = np.asarray(q["cat_act"], dtype=int)
        pn.sorted = [np.asarray(s, dtype=np.float64) for s in q["sorted"]]
        pn.Um = np.asarray(q["Um"], dtype=np.float64).reshape(pn.m, len(pn.num_act))
        pn.Vm = np.asarray(q["Vm"], dtype=np.float64).reshape(pn.m, len(pn.cat_act))
        pn.proj = np.asarray(q["proj"], dtype=np.float64)
        pn.phi_mean = np.asarray(q["phi_mean"], dtype=np.float64)
        pn.coef = np.asarray(q["coef"], dtype=np.float64)
        prior_obj: KernelPrior | NystromKernelPrior = pn
    else:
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
        prior_obj = p
    state = dict(d["info"])
    state.update(
        w=float(d["w"]), r=float(d["r"]), f5=bool(d["f5"]), accepted=True,
        feats=f, prior=prior_obj, mode=str(d.get("mode", "blend")),
    )
    return state


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum w = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = int(ind[cond][-1])
    theta = float(cssv[cond][-1]) / float(rho)
    return np.maximum(v - theta, 0.0)


def _solve_simplex_weights(task: str, y_va: np.ndarray, preds_va: list[np.ndarray], w_va: np.ndarray | None) -> np.ndarray:
    """Minimize exact convex eval_set loss over the probability simplex."""
    m = len(preds_va)
    if m <= 1:
        return np.ones(m, dtype=np.float64)
    if w_va is not None and len(w_va) == len(y_va):
        wm = np.clip(w_va, 0.0, np.inf)
        ws = float(wm.sum())
        wn = (wm / ws) if ws > 0.0 else None
    else:
        wn = None

    def obj_fn(w: np.ndarray) -> float:
        z = np.zeros_like(preds_va[0], dtype=np.float64)
        for wi, pi in zip(w, preds_va, strict=True):
            if wi != 0.0:
                z += wi * pi
        rl = _row_loss(task, y_va, z)
        return float(np.sum(wn * rl)) if wn is not None else float(np.mean(rl))

    def grad_fn(w: np.ndarray) -> np.ndarray:
        z = np.zeros_like(preds_va[0], dtype=np.float64)
        for wi, pi in zip(w, preds_va, strict=True):
            if wi != 0.0:
                z += wi * pi
        if task == "reg":
            resid = 2.0 * (z - y_va)
        elif task == "bin":
            resid = _sigmoid(z) - y_va
        else:
            p = np.exp(_log_softmax(z))
            p[np.arange(len(y_va)), y_va.astype(np.int64)] -= 1.0
            resid = p
        if wn is not None:
            resid = resid * (wn[:, None] if resid.ndim == 2 else wn)
        else:
            resid = resid / float(max(len(y_va), 1))
        return np.array([float(np.sum(resid * pi)) for pi in preds_va], dtype=np.float64)

    try:
        from scipy.optimize import minimize

        res = minimize(
            obj_fn,
            np.full(m, 1.0 / float(m)),
            jac=grad_fn,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"ftol": 1e-12, "maxiter": 200},
        )
        if res.success and np.all(np.isfinite(res.x)):
            return _project_simplex(np.asarray(res.x, dtype=np.float64))
    except Exception:
        pass
    # Zero-dependency projected gradient descent fallback.
    w = np.full(m, 1.0 / float(m), dtype=np.float64)
    best_w, best_l = w.copy(), obj_fn(w)
    step = 0.5
    for _ in range(120):
        g = grad_fn(w)
        gn = float(np.linalg.norm(g))
        if gn < 1e-12:
            break
        w_try = _project_simplex(w - (step / max(gn, 1.0)) * g)
        l_try = obj_fn(w_try)
        if l_try < best_l:
            w, best_w, best_l = w_try, w_try.copy(), l_try
            step = min(2.0, step * 1.2)
        else:
            step *= 0.5
            if step < 1e-8:
                break
    return best_w


def run_hybrid(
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
    base_va_raw: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Native multi-basis statistical hybrid:
    Basis 0: est (Symmetric BRD + exact L10 if accepted on n <= 1000).
    Basis 1: native C++ leafwise GBDT fitted strictly on X_tr (eval_set for early stopping only).
    Basis 2 (hyb3/hyb4): ARD-Nystrom Matern-3/2 fitted strictly on X_tr (0 extra trees).
    Basis 3 (hyb4): ARD-Nystrom JOIN fitted strictly on X_tr (0 extra trees).
    Exact convex simplex weights on eval_set[0], shrunk toward e_0 via Empirical-Bayes
    James-Stein shrinkage: s = max(0, 1 - (tau / t)^2) when t > tau else 0."""
    if getattr(est, "_fit_keyed", False):
        return None
    if not eval_set or len(eval_set) < 1:
        return None
    X_va, y_va_raw = eval_set[0]
    if X_va is None or y_va_raw is None or len(y_va_raw) < 20:
        return None
    n = len(y_arr)
    if n < 30:
        return None
    use_nys3 = "hyb3" in toks or "hyb4" in toks
    use_nys4 = "hyb4" in toks
    tau = 2.0 if "tau2" in toks else 1.5
    seed = int(est.random_state) if est.random_state is not None else 0

    # Prepare validation targets & mask.
    y_va_in = np.asarray(y_va_raw)
    w_va_all: np.ndarray | None = None
    if eval_sample_weight is not None and len(eval_sample_weight) >= 1 and eval_sample_weight[0] is not None:
        w_va_all = np.asarray(eval_sample_weight[0], dtype=np.float64)
    if task == "reg":
        y_va = y_va_in.astype(np.float64)
        mask = np.isfinite(y_va)
    else:
        cmap = {c: i for i, c in enumerate(est.classes_)}
        y_va = np.array([cmap.get(v, -1) for v in y_va_in], dtype=np.int64)
        mask = y_va >= 0
        if task == "bin":
            y_va = y_va.astype(np.float64)
    if int(np.sum(mask)) < 20:
        return None
    y_va_m = y_va[mask]
    w_va_m = w_va_all[mask] if (w_va_all is not None and len(w_va_all) == len(mask)) else None

    if base_va_raw is None:
        base_va_raw = np.asarray(est._predict_raw_trees(X_va), dtype=np.float64)
        if getattr(est, "_l10", None):
            base_va_raw = apply(est._l10, X_va, base_va_raw)
    preds_va: list[np.ndarray] = [base_va_raw[mask]]
    names: list[str] = ["sym"]

    # Basis 1: native C++ leafwise GBDT.
    lw_params = est.get_params()
    lw_params.update(
        grow_policy="leafwise",
        num_leaves=(31 if n <= 1000 else 63),
        min_data_in_leaf=max(5, min(20, n // 40)),
        feature_fraction=0.8,
        lambda_l2=2.0,
        n_estimators=min(5000, int(lw_params.get("n_estimators", 5000))),
        random_state=seed + 100,
    )
    lw_est = est.__class__(**lw_params)
    lw_est._hyb_inner = True
    lw_est._l10_inner = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lw_est.fit(
            X, y_orig,
            categorical_feature=categorical_feature,
            eval_set=eval_set,
            eval_sample_weight=eval_sample_weight,
        )
    lw_va = np.asarray(lw_est._predict_raw_trees(X_va), dtype=np.float64)
    if np.all(np.isfinite(lw_va)):
        preds_va.append(lw_va[mask])
        names.append("lw")
    else:
        lw_est = None

    # Basis 2/3: fast ARD-Nystrom priors fitted strictly on X_tr (0 extra trees).
    l10_exact_accepted = bool(getattr(est, "_l10", None) and est._l10.get("accepted") and not isinstance(est._l10.get("prior"), NystromKernelPrior))
    feats: _Features | None = None
    nys_priors: list[NystromKernelPrior] = []
    if (use_nys3 or use_nys4) and n <= N_CAP_NYS and not l10_exact_accepted:
        can_mc = task != "mc" or (n_classes >= 3 and int(np.min(np.bincount(y_arr.astype(np.int64), minlength=n_classes))) >= 2)
        can_bin = task != "bin" or min(float(y_arr.sum()), float(n - y_arr.sum())) >= 2.0
        if can_mc and can_bin:
            feats = _Features(X, is_cat)
            xn_tr, xc_tr = feats.transform(X, unknown_own=True)
            xn_va, xc_va = feats.transform(X_va, unknown_own=True)
            aw = _tree_ard_weights(est, is_cat, xn_tr, xc_tr)
            wn = aw[0] if aw is not None else None
            wc = aw[1] if aw is not None else None
            kernels = ["matern32"] + (["join"] if use_nys4 else [])
            for kern in kernels:
                kp = NystromKernelPrior(
                    xn_tr, xc_tr, y_arr, task, True,
                    n_classes=n_classes, num_weights=wn, cat_weights=wc,
                    kernel=kern, seed=seed,
                )
                g_va = np.asarray(kp.predict(xn_va, xc_va), dtype=np.float64)
                if np.all(np.isfinite(g_va)):
                    preds_va.append(g_va[mask])
                    nys_priors.append(kp)
                    names.append("nys_" + kern)

    if len(preds_va) < 2:
        return None
    w_star = _solve_simplex_weights(task, y_va_m, preds_va, w_va_m)
    z0 = preds_va[0]
    zs = np.zeros_like(z0, dtype=np.float64)
    for wi, pi in zip(w_star, preds_va, strict=True):
        if wi != 0.0:
            zs += wi * pi
    l0 = _row_loss(task, y_va_m, z0)
    ls = _row_loss(task, y_va_m, zs)
    dl = l0 - ls
    if w_va_m is not None:
        wm = np.clip(w_va_m, 0.0, np.inf)
        sw = float(wm.sum())
        sw2 = float(np.sum(wm * wm))
        if sw > 0.0 and sw2 > 0.0:
            mean_d = float(np.sum(wm * dl) / sw)
            n_eff = (sw * sw) / sw2
            var_d = float(np.sum(wm * (dl - mean_d) ** 2) / sw) * n_eff / max(n_eff - 1.0, 1.0)
            se_d = math.sqrt(max(var_d, 0.0) / max(n_eff, 1.0))
        else:
            mean_d, se_d = 0.0, 0.0
    else:
        mean_d = float(np.mean(dl))
        se_d = float(np.std(dl, ddof=1)) / math.sqrt(max(len(dl), 1))
    vy = float(np.var(y_va_m)) if task == "reg" else 1.0
    floor = 1e-15 * (vy if (vy > 0.0 and math.isfinite(vy)) else 1.0)
    t_stat = (mean_d / se_d) if se_d > floor else 0.0
    shrink = max(0.0, 1.0 - (tau / t_stat) ** 2) if t_stat > tau else 0.0
    w_eff = np.zeros(len(preds_va), dtype=np.float64)
    w_eff[0] = 1.0
    if shrink > 0.0:
        e0 = np.zeros(len(preds_va), dtype=np.float64)
        e0[0] = 1.0
        w_eff = e0 + shrink * (w_star - e0)
    accepted = bool(shrink > 0.0 and float(w_eff[0]) < 1.0 - 1e-12)
    return {
        "accepted": accepted,
        "names": names,
        "w_star": [float(x) for x in w_star],
        "w_eff": [float(x) for x in w_eff],
        "t_stat": float(t_stat),
        "shrink": float(shrink),
        "tau": float(tau),
        "lw_est": lw_est if (accepted and lw_est is not None and "lw" in names and w_eff[names.index("lw")] > 0.0) else None,
        "feats": feats if (accepted and nys_priors) else None,
        "nys_priors": nys_priors if accepted else [],
    }


def apply_hybrid(state: dict[str, Any], X: Any, base_raw: np.ndarray) -> np.ndarray:
    """Apply accepted multi-basis James-Stein convex blend on raw scores."""
    if not state or not state.get("accepted"):
        return base_raw
    names: list[str] = state["names"]
    w_eff: list[float] = state["w_eff"]
    out = w_eff[0] * base_raw
    if "lw" in names and state.get("lw_est") is not None:
        wi = w_eff[names.index("lw")]
        if wi > 0.0:
            out = out + wi * np.asarray(state["lw_est"]._predict_raw_trees(X), dtype=np.float64)
    priors: list[NystromKernelPrior] = state.get("nys_priors") or []
    if priors and state.get("feats") is not None:
        xn, xc = state["feats"].transform(X, unknown_own=True)
        for kp in priors:
            nm = "nys_" + kp.kernel
            if nm in names:
                wi = w_eff[names.index(nm)]
                if wi > 0.0:
                    out = out + wi * np.asarray(kp.predict(xn, xc), dtype=np.float64)
    return out
