"""MITER_EXP_HUBER (research switch, off by default): regression gradients of a robust loss ("hub" Huber, "phub"
pseudo-Huber) with delta_t = 1.345 * 1.4826 * MAD of the current training residuals and the IRLS hessian
psi(r) / r. Checked against a numpy reference, for thread / run determinism and for being off when unset."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor


@contextmanager
def _env(keys: dict[str, str | None]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in keys}
    for k, v in keys.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _heavy(n: int = 301, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    y[:15] += 40 * rng.standard_t(1, size=15)
    return y


def _ref_one_leaf(y: np.ndarray, mode: str, lam: float, lr: float) -> float:
    """numpy: one round, one leaf (no split possible), leaf = -lr G / (H + lambda) on the robust g, h."""
    f0 = y.mean()
    d = f0 - y
    r = y - f0
    sigma = 1.4826 * np.median(np.abs(r - np.median(r)))
    delta = 1.345 * sigma
    if mode == "hub":
        psi = np.clip(d, -delta, delta)
        w = np.where(np.abs(d) > delta, delta / np.maximum(np.abs(d), 1e-300), 1.0)
    else:
        s = np.sqrt(1 + (d / delta) ** 2)
        psi, w = d / s, 1 / s
    g = psi.astype(np.float32).astype(float).sum()
    h = w.astype(np.float32).astype(float).sum()
    return float(f0 - lr * g / (h + lam))


@pytest.mark.parametrize("mode", ["hub", "phub"])
def test_one_leaf_matches_numpy(mode: str) -> None:
    y = _heavy()
    X = pd.DataFrame({"c": np.zeros(len(y))})
    with _env({"MITER_EXP_HUBER": mode}):
        m = MiterRegressor(
            n_estimators=1,
            learning_rate=0.5,
            lambda_l2=1.0,
            n_jobs=1,
            early_stopping_rounds=None,
        ).fit(X, y)
    pred = m.predict(X)
    np.testing.assert_allclose(pred, _ref_one_leaf(y, mode, 1.0, 0.5), rtol=1e-9)
    # The robust leaf moves less towards the outliers than the squared-loss leaf (which does not move: G = 0).
    assert abs(pred[0] - np.median(y)) < abs(y.mean() - np.median(y))


# The BeyondArena NEW engine env (notes/ba_v2/new_arm.txt) + obledge, catfix: the engine the switch was tested on.
_BA_NEW = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_OBL_QBINS": "1",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_BRD": "units,phi,catsc,mccal,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix",
}


def _data(n: int = 3000) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(n, 6))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c"] = pd.Categorical(rng.integers(0, 9, size=n).astype(str))
    y = X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.3 * rng.standard_t(2, size=n)
    return df, y


def test_off_is_unchanged() -> None:
    X, y = _data(800)
    with _env({"MITER_EXP_HUBER": None}):
        a = (
            MiterRegressor(n_estimators=30, n_jobs=1, early_stopping_rounds=None)
            .fit(X, y)
            .predict(X)
        )
    with _env({"MITER_EXP_HUBER": "0"}):
        b = (
            MiterRegressor(n_estimators=30, n_jobs=1, early_stopping_rounds=None)
            .fit(X, y)
            .predict(X)
        )
    with _env({"MITER_EXP_HUBER": "hub"}):
        c = (
            MiterRegressor(n_estimators=30, n_jobs=1, early_stopping_rounds=None)
            .fit(X, y)
            .predict(X)
        )
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("mode", ["hub", "phub"])
def test_thread_and_run_determinism(mode: str) -> None:
    X, y = _data()
    env = dict(_BA_NEW, MITER_EXP_HUBER=mode)
    with _env(env):
        preds = [
            MiterRegressor(
                n_estimators=40, n_jobs=j, random_state=7, early_stopping_rounds=None
            )
            .fit(X, y)
            .predict(X)
            for j in (1, 1, 4)
        ]
    np.testing.assert_array_equal(preds[0], preds[1])
    np.testing.assert_array_equal(preds[0], preds[2])
    assert np.all(np.isfinite(preds[0]))


def test_classification_ignores_switch() -> None:
    X, y = _data(600)
    yb = (y > np.median(y)).astype(int)
    with _env({"MITER_EXP_HUBER": None}):
        a = (
            MiterClassifier(n_estimators=20, n_jobs=1, early_stopping_rounds=None)
            .fit(X, yb)
            .predict_proba(X)
        )
    with _env({"MITER_EXP_HUBER": "hub"}):
        b = (
            MiterClassifier(n_estimators=20, n_jobs=1, early_stopping_rounds=None)
            .fit(X, yb)
            .predict_proba(X)
        )
    np.testing.assert_array_equal(a, b)


def test_invalid_value_raises() -> None:
    X, y = _data(200)
    with (
        _env({"MITER_EXP_HUBER": "huber"}),
        pytest.raises(ValueError, match="MITER_EXP_HUBER"),
    ):
        MiterRegressor(n_estimators=2, n_jobs=1, early_stopping_rounds=None).fit(X, y)
