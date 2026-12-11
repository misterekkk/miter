"""MITER_EXP_BRD=catpool (research switch, off by default; notes/catpool): catanova's leaf x category test spends the
main effect's degrees of freedom as the empirical-Bayes shrinkage of the levels does. Checked here: the token needs
catanova, it acts at depth >= 1 (a categorical regression with rare levels), and the fit is the same on 1 and 4
threads. Parity with the numpy reference is a gtest (ExpCat.PoolDfMatchesReference, notes/catpool/cat_pool_ref.py)."""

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


def test_catpool_needs_catanova() -> None:
    X, y = _lisbon(150, 1)
    with pytest.raises(ValueError, match="catpool needs catanova"):
        _pred(_BASE + ",catpool", X, y, reg=True)


@pytest.mark.parametrize("reg", [True, False])
def test_catpool_acts_and_is_thread_count_independent(reg: bool) -> None:
    X, y = _lisbon(150, 1) if reg else _binary(1500, 2)
    on = _BASE + ",catanova,paircat,catpool"
    a = _pred(on, X, y, reg=reg, n_jobs=1)
    np.testing.assert_array_equal(a, _pred(on, X, y, reg=reg, n_jobs=4))
    assert not np.array_equal(a, _pred(_BASE + ",catanova,paircat", X, y, reg=reg))
