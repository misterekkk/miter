"""MITER_EXP_BRD=catbin (research switch, off by default; notes/catbin): for a Bernoulli / softmax loss catanova's test
is the score (Pearson) form G^2 / H, referred to the scaled chi-square with the level's pooled kurtosis (sign kept) and
cell sizes in rows; squared loss keeps catpool. Checked here: the token needs catpool, it changes binary and multiclass
fits, regression fits are catpool's bit for bit, and fits are the same on 1 and 4 threads. Parity with the numpy
reference is a gtest (ExpCat.ScoreMatchesReference, notes/catbin/cat_bin_ref.py)."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

_ENV = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_MC": "shex",
}
_BASE = "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,pairall"


@contextmanager
def _env(brd: str) -> Iterator[None]:
    keys = {**_ENV, "MITER_EXP_BRD": brd}
    old = {k: os.environ.get(k) for k in [*keys, *(k for k in os.environ if k.startswith("MITER_EXP_"))]}
    for k in old:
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


def _lisbon(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Small regression with heavy-tailed noise and a 24-level column (~6 rows per level)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    c = rng.integers(0, 24, n)
    d = rng.integers(0, 5, n)
    y = 50 * X[:, 0] + 30 * rng.standard_t(3, 24)[c] + 20 * (d == 1) + 40 * rng.standard_t(3, n)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    df["c"] = pd.Categorical(c)
    df["d"] = pd.Categorical(d)
    return df, y


def _binary(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    c = rng.integers(0, 30, n)
    z = 0.8 * X[:, 0] + 0.6 * (X[:, 1] > 0) * (c % 3 == 0) + 0.4 * (c == 2)
    y = (z + rng.logistic(size=n) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c"] = pd.Categorical(c)
    return df, y


def _pred(brd: str, X: Any, y: Any, reg: bool, **kw: Any) -> np.ndarray:
    params: dict[str, Any] = dict(n_estimators=60, learning_rate=0.05, random_state=3, n_jobs=1,
                                  early_stopping_rounds=None, k_proj=0, lambda_l2=1.0)
    params.update(kw)
    with _env(brd):
        if reg:
            return MiterRegressor(**params).fit(X, y).predict(X)
        return MiterClassifier(**params).fit(X, y).predict_proba(X)


def _multi(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Three classes (one rare) and 3-level columns, website-like."""
    rng = np.random.default_rng(seed)
    C = rng.integers(0, 3, size=(n, 5))
    X = rng.normal(size=(n, 2))
    z1 = 0.8 * (C[:, 0] == 0) - 0.5 * (C[:, 1] == 2) + 0.5 * X[:, 0]
    z2 = -2.0 + 0.9 * (C[:, 2] == 1) + 0.6 * (C[:, 0] == 2) * (C[:, 3] == 1)
    lo = np.stack([np.zeros(n), z1, z2], 1) + rng.gumbel(size=(n, 3))
    y = lo.argmax(1)
    df = pd.DataFrame(X, columns=["x0", "x1"])
    for j in range(5):
        df[f"c{j}"] = pd.Categorical(C[:, j])
    return df, y


ON = _BASE + ",catanova,paircat,catpool"


def test_catbin_needs_catpool() -> None:
    X, y = _binary(300, 1)
    with pytest.raises(ValueError, match="catbin needs catpool"):
        _pred(_BASE + ",catanova,catbin", X, y, reg=False)


@pytest.mark.parametrize("kind", ["bin", "mc"])
def test_catbin_acts_and_is_thread_count_independent(kind: str) -> None:
    X, y = _binary(1500, 2) if kind == "bin" else _multi(1200, 4)
    a = _pred(ON + ",catbin", X, y, reg=False, n_jobs=1)
    np.testing.assert_array_equal(a, _pred(ON + ",catbin", X, y, reg=False, n_jobs=4))
    assert not np.array_equal(a, _pred(ON, X, y, reg=False))


def test_catbin_regression_is_catpool() -> None:
    X, y = _lisbon(150, 1)
    np.testing.assert_array_equal(_pred(ON + ",catbin", X, y, reg=True), _pred(ON, X, y, reg=True))
