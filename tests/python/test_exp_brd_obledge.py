"""MITER_EXP_BRD=obledge (research switch, off by default; notes/brd_speed/fix): each oblique candidate's hybrid
edges come from a systematic sample of at most 2048 of the level's valid projections; histogram and gain stay on
all rows. The sample rule itself is a gtest (tests/cpp/test_brd_speed.cpp); here: the token's checks, no change at
<= 2048 rows, an effect above, and thread-count independence."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from miter import MiterRegressor

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_SMALLH": "1",
}
_OBL = "obl,core,oblraw,oblnan0,oblfine"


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


def _data(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = X[:, 0] + X[:, 1] + 0.5 * np.sin(2 * X[:, 2]) + 0.3 * rng.normal(size=n)
    return X, y


def _fit(brd: str, X: Any, y: Any, **kw: Any) -> MiterRegressor:
    params: dict[str, Any] = dict(n_estimators=20, max_depth=6, random_state=1, n_jobs=1, early_stopping_rounds=None,
                                  grow_policy="symmetric", lambda_l2=1.0)
    params.update(kw)
    m = MiterRegressor(**params)
    with _env({**_BASE, "MITER_EXP_BRD": brd}):
        m.fit(X, y)
    return m


def test_needs_obl() -> None:
    X, y = _data(200)
    with pytest.raises(ValueError, match="obledge"):
        _fit("core,obledge", X, y, n_estimators=2)


def test_no_change_up_to_2048_rows() -> None:
    X, y = _data(2000)
    a = _fit(_OBL, X, y).predict(X)
    b = _fit(_OBL + ",obledge", X, y).predict(X)
    np.testing.assert_array_equal(a, b)


def test_acts_above_2048_rows() -> None:
    X, y = _data(6000, seed=2)
    a = _fit(_OBL, X, y).predict(X)
    b = _fit(_OBL + ",obledge", X, y).predict(X)
    assert not np.array_equal(a, b)
    # Only the edges are approximate: the fit stays as good (training RMSE within 2 %).
    ra, rb = np.sqrt(np.mean((a - y) ** 2)), np.sqrt(np.mean((b - y) ** 2))
    assert rb < 1.02 * ra


def test_thread_count_independent() -> None:
    X, y = _data(6000, seed=3)
    a = _fit(_OBL + ",obledge", X, y, n_jobs=1).predict(X)
    b = _fit(_OBL + ",obledge", X, y, n_jobs=4).predict(X)
    np.testing.assert_array_equal(a, b)
