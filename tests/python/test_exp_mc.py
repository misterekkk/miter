"""MITER_EXP_MC=shex (research switch, off by default; notes/miter_v2/PORT_MC.md): shared multiclass trees
scored by the exact joint Newton gain sum_k [G_kL^2/(H_kL+lam) + G_kR^2/(H_kR+lam) - G_k^2/(H_k+lam)] instead of
the random-projection sketch. The gain against a numpy brute force, K = 2 against the binary gain, weights and
NaN, no-op scopes, exactness beyond 256 (class, leaf) cells, determinism and the BRD switches."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, _core

_NEW2 = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_OBL_QBINS": "1",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_BRD": "units,phi,catsc,mccal,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge",
}
_ALL_EXP = [*_NEW2, "MITER_EXP_MC"]


@contextmanager
def _env(keys: dict[str, str | None]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in _ALL_EXP}
    for k in _ALL_EXP:
        os.environ.pop(k, None)
    for k, v in keys.items():
        if v is not None:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _SoftmaxClassifier(MiterClassifier):
    """Two classes on the softmax objective (the estimator picks the binary one for K = 2)."""

    def _encode_targets(self, y: Any, *, is_fit: bool) -> Any:
        out = super()._encode_targets(y, is_fit=is_fit)
        if is_fit:
            self._objective = _core.Objective.Multiclass
        return out


def _one_split(cls: type = MiterClassifier, **kw: Any) -> Any:
    """One round, one level, no oblique candidates: the root's gain is the reported split gain."""
    base = dict(
        n_estimators=1,
        max_depth=1,
        m_mult=0,
        min_data_in_leaf=1,
        min_sum_hessian_in_leaf=0.0,
        early_stopping_rounds=None,
        multiclass_trees="shared",
        random_state=0,
        n_jobs=1,
        honest_min_depth="off",
    )
    base.update(kw)
    return cls(**base)


def _ref_joint_gain(x: np.ndarray, y: np.ndarray, w: np.ndarray, K: int, lam: float) -> float:
    """Brute force: the best joint Newton gain of a single cut of x (NaN left, right or alone), on the
    engine's float32 gradients at the prior scores."""
    p = np.array([w[y == k].sum() for k in range(K)]) / w.sum()
    s = np.log(np.clip(p, 1e-15, 1.0))
    e = np.exp(s - s.max())
    p = e / e.sum()
    Y = (y[:, None] == np.arange(K)[None, :]).astype(np.float64)
    g = (w[:, None] * (p[None, :] - Y)).astype(np.float32).astype(np.float64)
    h = (w[:, None] * np.maximum(2.0 * p * (1.0 - p), 1e-16)[None, :] * np.ones_like(Y))
    h = h.astype(np.float32).astype(np.float64)
    G, H = g.sum(0), h.sum(0)
    parent = np.sum(G * G / (H + lam))
    nan = np.isnan(x)
    vals = np.unique(x[~nan])
    best = -np.inf

    def gain(left: np.ndarray) -> float:
        if left.sum() == 0 or (~left).sum() == 0:
            return -np.inf
        gl, hl = g[left].sum(0), h[left].sum(0)
        gr, hr = G - gl, H - hl
        return float(np.sum(gl * gl / (hl + lam) + gr * gr / (hr + lam)) - parent)

    for t in vals[:-1]:
        cut = x <= t
        best = max(best, gain(cut & ~nan), gain(cut | nan))
    if nan.any():
        best = max(best, gain(~nan))
    return best


@pytest.mark.parametrize("K", [3, 5])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("with_nan", [False, True])
def test_joint_gain_matches_numpy(K: int, weighted: bool, with_nan: bool) -> None:
    rng = np.random.default_rng(10 + K + 2 * weighted + 4 * with_nan)
    n = 400
    x = rng.integers(0, 12, n).astype(np.float64)
    y = np.where(rng.random(n) < 0.6, (x.astype(int) * K) // 12, rng.integers(0, K, n))
    if with_nan:
        x[rng.random(n) < 0.12] = np.nan
        y[np.isnan(x)] = 0
    w = rng.uniform(0.2, 3.0, n) if weighted else np.ones(n)
    lam = 0.7
    with _env({"MITER_EXP_MC": "shex"}):
        m = _one_split(lambda_l2=lam).fit(x[:, None], y, sample_weight=w if weighted else None)
    got = float(m.feature_importances_gain_[0]) / K  # a shared round counts once per class
    ref = _ref_joint_gain(x, y, w, K, lam)
    assert ref > 0.0
    assert got == pytest.approx(ref, rel=1e-9)


def test_sketch_gain_differs_from_exact() -> None:
    # The check above would pass vacuously if the switch did nothing: the sketch scores another gain.
    rng = np.random.default_rng(3)
    n = 400
    x = rng.integers(0, 12, n).astype(np.float64)
    y = (x.astype(int) * 3) // 12
    with _env({}):
        m = _one_split(lambda_l2=0.7).fit(x[:, None], y)
    assert float(m.feature_importances_gain_[0]) / 3 != pytest.approx(
        _ref_joint_gain(x, y, np.ones(n), 3, 0.7), rel=1e-3
    )


def test_k2_joint_gain_equals_binary_gain() -> None:
    # K = 2 softmax: g_1 = -g_0, h_1 = h_0 = 2 p (1 - p), so at lambda = 0 the joint gain
    # 2 G^2 / (2 p(1-p) n) is the binary log-loss gain G^2 / H with H = p (1 - p): the same split.
    rng = np.random.default_rng(5)
    n = 500
    x = rng.normal(size=n)
    y = (x + 0.8 * rng.normal(size=n) > 0.3).astype(int)
    with _env({"MITER_EXP_MC": "shex"}):
        mc = _one_split(_SoftmaxClassifier, lambda_l2=0.0).fit(x[:, None], y)
    with _env({}):
        b = _one_split(lambda_l2=0.0).fit(x[:, None], y)
    gm = float(mc.feature_importances_gain_[0]) / 2  # a shared round counts once per class
    gb = float(b.feature_importances_gain_[0])
    assert gm > 0.0
    assert gm == pytest.approx(gb, rel=1e-5)  # float32 softmax vs sigmoid gradients


def _mc_data(n: int = 900, K: int = 4, seed: int = 0, cats: bool = False) -> tuple[Any, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, max(6, K)))
    y = np.argmax(X[:, :K] + 0.8 * rng.normal(size=(n, K)), axis=1)
    if not cats:
        return X, y
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])
    df["c"] = pd.Categorical(np.where(rng.random(n) < 0.7, y * 3 + rng.integers(0, 3, n), 99).astype(str))
    return df, y


def _fit(X: Any, y: np.ndarray, **kw: Any) -> Any:
    base = dict(n_estimators=30, random_state=0, early_stopping_rounds=None, multiclass_trees="shared", n_jobs=1)
    base.update(kw)
    return MiterClassifier(**base).fit(X, y)


def test_off_is_unchanged_and_noops() -> None:
    X, y = _mc_data()
    with _env({}):
        p_off = _fit(X, y).predict_proba(X)
        p_pc = _fit(X, y, multiclass_trees="per_class").predict_proba(X)
        Xb, yb = X, (y > 1).astype(int)
        p_bin = _fit(Xb, yb).predict_proba(Xb)
    with _env({"MITER_EXP_MC": "0"}):
        assert np.array_equal(_fit(X, y).predict_proba(X), p_off)
    with _env({"MITER_EXP_MC": "shex"}):
        with pytest.warns(RuntimeWarning, match="MITER_EXP_MC=shex has no effect"):
            assert np.array_equal(_fit(X, y, multiclass_trees="per_class").predict_proba(X), p_pc)
        assert np.array_equal(_fit(Xb, yb).predict_proba(Xb), p_bin)
        p_on = _fit(X, y).predict_proba(X)
    assert not np.array_equal(p_on, p_off)


def test_bad_value_raises() -> None:
    X, y = _mc_data(n=200)
    with _env({"MITER_EXP_MC": "exact"}), pytest.raises(ValueError, match="MITER_EXP_MC"):
        _fit(X, y)


def test_beyond_256_cells_is_exact() -> None:
    # 9 classes x 2^5 leaves = 288 cells: with 8-bit leaf ids this was the sketch with a warning; with 16-bit ids
    # (notes/v3clean) every shared fit is exact: no warning, and not the sketch's model.
    X, y = _mc_data(n=900, K=9, seed=2)
    with _env({}):
        p_sketch = _fit(X, y, max_depth=5).predict_proba(X)
    with _env({"MITER_EXP_MC": "shex"}), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p5 = _fit(X, y, max_depth=5).predict_proba(X)
        p4 = _fit(X, y, max_depth=4).predict_proba(X)
    assert not np.array_equal(p5, p_sketch)
    assert np.all(np.isfinite(p5)) and np.all(np.isfinite(p4))


@pytest.mark.parametrize("env", [{}, _NEW2])
def test_thread_and_run_determinism(env: dict[str, str]) -> None:
    X, y = _mc_data(n=1200, K=5, seed=4, cats=True)
    with _env({**env, "MITER_EXP_MC": "shex"}), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p1 = _fit(X, y, n_jobs=1).predict_proba(X)
        p1b = _fit(X, y, n_jobs=1).predict_proba(X)
        p4 = _fit(X, y, n_jobs=4).predict_proba(X)
    assert np.array_equal(p1, p1b)
    assert np.array_equal(p1, p4)
    assert np.all(np.isfinite(p1))


def test_exact_beats_sketch_on_signal() -> None:
    # The pilot's direction (notes/mc_kxk/pilot_k3b): the exact score fits a K-class signal better than
    # one random projection per round.
    X, y = _mc_data(n=1500, K=5, seed=6)
    Xt, yt = _mc_data(n=1500, K=5, seed=7)

    def loss(p: np.ndarray, yy: np.ndarray) -> float:
        return float(-np.mean(np.log(p[np.arange(len(yy)), yy])))

    with _env({}):
        l_sk = loss(_fit(X, y, n_estimators=150).predict_proba(Xt), yt)
    with _env({"MITER_EXP_MC": "shex"}):
        l_ex = loss(_fit(X, y, n_estimators=150).predict_proba(Xt), yt)
    assert l_ex < l_sk


def test_grouped_categorical_is_ordered_across_classes() -> None:
    # Softmax gradients sum to 0 over the classes, so the pooled G / H key is 0 for every category;
    # shex orders the categories along their leading class-direction instead. A column that names
    # the class through 12 categories must be the root split.
    rng = np.random.default_rng(8)
    n = 1200
    y = rng.integers(0, 4, n)
    df = pd.DataFrame(
        {
            "c": pd.Categorical((y * 3 + rng.integers(0, 3, n)).astype(str)),
            "x": rng.normal(size=n),
        }
    )
    with _env({"MITER_EXP_MC": "shex"}):
        m = _one_split(max_cat_to_onehot=2, max_ctr_complexity=0).fit(df, y)
    imp = m.feature_importances_gain_
    assert imp[0] > 0.0 and imp[1] == 0.0
