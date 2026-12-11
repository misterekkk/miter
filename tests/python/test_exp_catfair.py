"""MITER_EXP_BRD=catanova / paircat on the v3 base (BASE_L1 tokens, notes/v3rerun/run1.py): thread-count
independence (issue #36: the ANOVA once read the stale histogram cells of empty leaves, website-like n = 2000 gave
max |dp| 0.02-0.03 between 1 and 4 threads) and that regfaith already carries pbox's kurtosis into the ANOVA (an
extra pbox token is inert). The ANOVA's empty-leaf parity with the prototype is a gtest
(ExpCat.EmptyLeafCellsReadAsZeros, reference notes/catfair/cat_ref_empty.py)."""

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


def _website(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12))
    c = rng.integers(0, 6, n)
    b = rng.integers(0, 2, n)
    z = 0.8 * X[:, 0] + 0.6 * (X[:, 1] > 0.5) * X[:, 2] + 0.5 * (c == 2) - 0.3 * b
    y = (z + rng.logistic(size=n) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(12)])
    df["c"] = pd.Categorical(c)
    df["b"] = pd.Categorical(b)
    return df, y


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


def _pred(brd: str, X: Any, y: Any, reg: bool = False, **kw: Any) -> np.ndarray:
    params: dict[str, Any] = dict(n_estimators=60, learning_rate=0.05, random_state=3, n_jobs=1,
                                  early_stopping_rounds=None, k_proj=0, lambda_l2=1.0)
    params.update(kw)
    with _env(brd):
        if reg:
            return MiterRegressor(**params).fit(X, y).predict(X)
        return MiterClassifier(**params).fit(X, y).predict_proba(X)


@pytest.mark.parametrize(("extra", "kw"), [(",catanova", {}), (",catanova,paircat", {}),
                                           (",catanova,paircat", {"max_depth": 8})])
def test_catanova_thread_count_independent(extra: str, kw: dict[str, Any]) -> None:
    X, y = _website(2000, 4)
    a = _pred(_BASE + extra, X, y, n_jobs=1, **kw)
    b = _pred(_BASE + extra, X, y, n_jobs=4, **kw)
    np.testing.assert_array_equal(a, b)


def test_catanova_acts_on_the_base() -> None:
    X, y = _website(2000, 4)
    assert not np.array_equal(_pred(_BASE, X, y), _pred(_BASE + ",catanova", X, y))


def test_regression_thread_count_independent_and_pbox_in_regfaith() -> None:
    X, y = _lisbon(150, 1)
    a = _pred(_BASE + ",catanova,paircat", X, y, reg=True, n_jobs=1)
    b = _pred(_BASE + ",catanova,paircat", X, y, reg=True, n_jobs=4)
    np.testing.assert_array_equal(a, b)
    # regfaith = ksmyth + welch + pbox: pbox's kurtosis already reaches the ANOVA, the token adds nothing.
    np.testing.assert_array_equal(a, _pred(_BASE + ",catanova,paircat,pbox", X, y, reg=True))
    # ... and it acts: regfaith without pbox (ksmyth, welch) fits differently.
    no_pbox = _BASE.replace("regfaith", "ksmyth,welch") + ",catanova,paircat"
    assert not np.array_equal(a, _pred(no_pbox, X, y, reg=True))
