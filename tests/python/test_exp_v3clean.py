"""v3-clean (notes/v3clean): three fixes on the BRD engine's research switches.

1. MITER_EXP_MC=shex on 16-bit leaf ids: exact for every shared fit (K <= 64, depth <= 8; was K * 2^depth <= 256).
   A K = 15, depth-8 tree's levels against a numpy brute force of the joint Newton gain.
2. MITER_EXP_BRD=pairall: the pair screen sees every numeric column (was the first 64 in column order).
3. The inert switches under BRD=core: wy no longer needs MITER_EXP_A1, mccal no longer needs MITER_EXP_MAXT, so the
   NEW env can be written without B2 / OBL_QBINS / A1 / MAXT (bit-identical models).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor

_KEYS = [
    "MITER_EXP_UGAIN",
    "MITER_EXP_A2",
    "MITER_EXP_B2",
    "MITER_EXP_EBCAT",
    "MITER_EXP_QB",
    "MITER_EXP_OBL_QBINS",
    "MITER_EXP_A1",
    "MITER_EXP_MAXT",
    "MITER_EXP_SMALLH",
    "MITER_EXP_BRD",
    "MITER_EXP_MC",
]
_BRD = "units,phi,catsc,mccal,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix"
# BeyondArena's NEW env (notes/ba_v2/new_arm.txt) with obledge,catfix.
_NEW = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_OBL_QBINS": "1",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_BRD": _BRD,
}
# The same engine with only the switches that act.
_MIN = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_BRD": _BRD.replace("mccal,", ""),
}


@contextmanager
def _env(keys: dict[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in _KEYS}
    for k in _KEYS:
        os.environ.pop(k, None)
    os.environ.update(keys)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------------------------- 3. inert switches


def _data(kind: str, n: int = 700, p: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    lin = X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + 0.3 * rng.normal(size=n)
    if kind == "reg":
        return X, lin
    if kind == "bin":
        return X, (lin + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, np.digitize(lin, np.quantile(lin, [0.2, 0.4, 0.6, 0.8]))


@pytest.mark.parametrize("kind", ["bin", "reg", "mc", "mc_shex"])
def test_minimal_env_is_bit_identical(kind: str) -> None:
    X, y = _data(kind.split("_")[0])
    extra = {"MITER_EXP_MC": "shex"} if kind == "mc_shex" else {}
    cls = MiterRegressor if kind == "reg" else MiterClassifier
    kw = dict(n_estimators=40, n_jobs=1, random_state=2, early_stopping_rounds=None)
    out = []
    for env in (_NEW, _MIN):
        with _env({**env, **extra}):
            m = cls(**kw).fit(X, y)
            out.append(m.predict(X) if kind == "reg" else m.predict_proba(X))
    np.testing.assert_array_equal(out[0], out[1])


def test_wy_without_a1_and_mccal_without_maxt() -> None:
    X, y = _data("bin", n=200)
    with _env({**_MIN, "MITER_EXP_BRD": "units,mccal,core"}):
        MiterClassifier(n_estimators=3, n_jobs=1, early_stopping_rounds=None).fit(X, y)
    with _env({"MITER_EXP_UGAIN": "pq", "MITER_EXP_BRD": "units,mccal"}), pytest.raises(
        ValueError, match="mccal needs MITER_EXP_MAXT or wy"
    ):
        MiterClassifier(n_estimators=3, n_jobs=1, early_stopping_rounds=None).fit(X, y)
    with _env({"MITER_EXP_BRD": "core"}), pytest.raises(ValueError, match="wy / core need MITER_EXP_UGAIN=pq"):
        MiterClassifier(n_estimators=3, n_jobs=1, early_stopping_rounds=None).fit(X, y)


def test_wy_without_a1_equals_a1_sf() -> None:
    # Unset A1 under wy ranks as A1=sf (what BeyondArena ran); an explicit A1 is still honoured.
    X, y = _data("bin", n=600, p=8, seed=4)
    kw = dict(n_estimators=40, n_jobs=1, random_state=0, early_stopping_rounds=None)
    res = {}
    for a1 in (None, "sf"):
        env = dict(_MIN)
        if a1 is not None:
            env["MITER_EXP_A1"] = a1
        with _env(env):
            res[a1] = MiterClassifier(**kw).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(res[None], res["sf"])


# ---------------------------------------------------------------------------------------------- 2. pairall


def _xor_wide(p: int, cols: tuple[int, int], n: int = 1200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (((X[:, cols[0]] > 0) ^ (X[:, cols[1]] > 0)) ^ (rng.random(n) < 0.1)).astype(int)
    return X, y


def _fit_pair(brd: str, X: Any, y: Any, **kw: Any) -> Any:
    params: dict[str, Any] = dict(n_estimators=30, random_state=1, n_jobs=1, early_stopping_rounds=None, m_mult=0)
    params.update(kw)
    with _env({**_MIN, "MITER_EXP_BRD": brd}):
        return MiterClassifier(**params).fit(X, y).predict_proba(X)


def test_pairall_needs_pair() -> None:
    X, y = _xor_wide(8, (0, 1), n=200)
    with pytest.raises(ValueError, match="pairall needs pair"):
        _fit_pair("units,phi,core,pairall", X, y, n_estimators=2)


def test_pairall_same_as_pair_up_to_64_columns() -> None:
    X, y = _xor_wide(40, (3, 30))
    a = _fit_pair("units,phi,core,pair", X, y)
    b = _fit_pair("units,phi,core,pair,pairall", X, y)
    np.testing.assert_array_equal(a, b)


def test_pairall_finds_an_interaction_beyond_column_64() -> None:
    # The XOR pair (70, 90) is beyond the old cap: without pairall no single split and no screened pair has
    # evidence; with it the screen seeds the pair (all 120 columns fit the work budget at 1200 rows).
    X, y = _xor_wide(120, (70, 90))
    Xt, yt = _xor_wide(120, (70, 90), n=3000, seed=9)

    def ll(brd: str) -> float:
        with _env({**_MIN, "MITER_EXP_BRD": brd}):
            m = MiterClassifier(n_estimators=60, random_state=1, n_jobs=1, early_stopping_rounds=None, m_mult=0)
            pr = np.clip(m.fit(X, y).predict_proba(Xt)[:, 1], 1e-9, 1 - 1e-9)
        return float(-np.mean(yt * np.log(pr) + (1 - yt) * np.log(1 - pr)))

    base = ll("units,phi,core,pair")
    fix = ll("units,phi,core,pair,pairall")
    assert fix < base - 0.05


def test_pairall_thread_and_run_determinism() -> None:
    X, y = _xor_wide(300, (200, 250), n=2000, seed=3)  # beyond the budget: the main-effect selection runs
    a = _fit_pair("units,phi,core,pair,pairall", X, y, n_jobs=1, n_estimators=15)
    b = _fit_pair("units,phi,core,pair,pairall", X, y, n_jobs=4, n_estimators=15)
    c = _fit_pair("units,phi,core,pair,pairall", X, y, n_jobs=1, n_estimators=15)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


# ---------------------------------------------------------------------------------------------- 1. shex, any K


def _softmax_gh(y: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """The engine's float32 softmax g, h at the prior scores (log class frequencies), unit weights."""
    p = np.bincount(y, minlength=K) / len(y)
    s = np.log(np.clip(p, 1e-15, 1.0))
    e = np.exp(s - s.max())
    p = e / e.sum()
    Y = (y[:, None] == np.arange(K)[None, :]).astype(np.float64)
    g = (p[None, :] - Y).astype(np.float32).astype(np.float64)
    h = (np.maximum(2.0 * p * (1.0 - p), 1e-16)[None, :] * np.ones_like(Y)).astype(np.float32).astype(np.float64)
    return g, h


def _brute_force_tree(X: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int, lam: float) -> list[tuple[int, float]]:
    """Greedy symmetric growth, every level's split = argmax over (feature, cut) of the joint gain
    sum_{leaf, class} [G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)] (a leaf with an empty side adds 0)."""
    n, K = g.shape
    leaf = np.zeros(n, dtype=np.int64)
    levels: list[tuple[int, float]] = []
    for d in range(depth):
        L = 1 << d
        G = np.stack([np.bincount(leaf, g[:, k], L) for k in range(K)], 1)
        H = np.stack([np.bincount(leaf, h[:, k], L) for k in range(K)], 1)
        C = np.bincount(leaf, minlength=L)
        parent = G * G / (H + lam)
        best = (-np.inf, -1, 0.0)
        for f in range(X.shape[1]):
            for t in np.unique(X[:, f])[:-1]:
                left = X[:, f] <= t
                GL = np.stack([np.bincount(leaf[left], g[left, k], L) for k in range(K)], 1)
                HL = np.stack([np.bincount(leaf[left], h[left, k], L) for k in range(K)], 1)
                CL = np.bincount(leaf[left], minlength=L)
                ok = (CL > 0) & (C - CL > 0)
                GR, HR = G - GL, H - HL
                gain = (GL * GL / (HL + lam) + GR * GR / (HR + lam) - parent)[ok].sum()
                if ok.any() and gain > best[0]:
                    best = (gain, f, t)
        if not best[0] > 0.0:
            break
        levels.append((best[1], float(best[0])))
        leaf = 2 * leaf + (X[:, best[1]] > best[2]).astype(np.int64)
    return levels


@pytest.mark.parametrize("K", [15, 9])
def test_shex_exact_beyond_256_cells_matches_brute_force(K: int) -> None:
    # K = 15 at depth 8 has 15 x 256 = 3840 (class, leaf) cells: it was the sketch with 8-bit leaf ids.
    rng = np.random.default_rng(21 + K)
    n, depth, lam = 3000, 8, 0.7
    X = rng.integers(0, 12, size=(n, 3)).astype(np.float64)
    y = ((X[:, 0] + 2 * X[:, 1] + (X[:, 2] > 5)).astype(np.int64) * K) // 36
    y = np.where(rng.random(n) < 0.3, rng.integers(0, K, n), y)
    assert len(np.unique(y)) == K
    with _env({"MITER_EXP_MC": "shex"}):
        m = MiterClassifier(
            n_estimators=1,
            max_depth=depth,
            m_mult=0,
            min_data_in_leaf=1,
            min_sum_hessian_in_leaf=0.0,
            lambda_l2=lam,
            early_stopping_rounds=None,
            multiclass_trees="shared",
            honest_min_depth="off",
            random_state=0,
            n_jobs=1,
        ).fit(X, y)
    g, h = _softmax_gh(y, K)
    levels = _brute_force_tree(X, g, h, depth, lam)
    assert len(levels) == depth
    ref = np.zeros(X.shape[1])
    for f, gain in levels:
        ref[f] += gain
    got = np.asarray(m.feature_importances_gain_, dtype=np.float64) / K  # a shared round counts once per class
    np.testing.assert_allclose(got, ref, rtol=1e-9)


def test_shex_large_k_no_fallback_warning_and_differs_from_sketch() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(900, 9))
    y = np.argmax(X + 0.8 * rng.normal(size=(900, 9)), axis=1)
    kw = dict(n_estimators=20, max_depth=6, random_state=0, early_stopping_rounds=None, multiclass_trees="shared",
              n_jobs=1)
    old = {k: os.environ.pop(k, None) for k in _KEYS}
    try:
        p_sketch = MiterClassifier(**kw).fit(X, y).predict_proba(X)
        os.environ["MITER_EXP_MC"] = "shex"
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # 9 x 64 = 576 cells: exact, no fallback warning
            p_exact = MiterClassifier(**kw).fit(X, y).predict_proba(X)
    finally:
        os.environ.pop("MITER_EXP_MC", None)
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v
    assert not np.array_equal(p_exact, p_sketch)
    assert np.all(np.isfinite(p_exact))


@pytest.mark.parametrize("env", [{}, _MIN])
def test_shex_large_k_thread_and_run_determinism(env: dict[str, str]) -> None:
    rng = np.random.default_rng(5)
    n, K = 2500, 12
    X = rng.normal(size=(n, 8))
    y = np.argmax(X[:, :4] @ rng.normal(size=(4, K)) + rng.normal(size=(n, K)), 1)
    kw = dict(n_estimators=8, max_depth=8, random_state=0, early_stopping_rounds=None, multiclass_trees="shared")
    with _env({**env, "MITER_EXP_MC": "shex"}):
        a = MiterClassifier(n_jobs=1, **kw).fit(X, y).predict_proba(X)
        b = MiterClassifier(n_jobs=4, **kw).fit(X, y).predict_proba(X)
        c = MiterClassifier(n_jobs=1, **kw).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)
