"""MITER_EXP_BRD=pair (research switch, off by default): the BRD v2.1 within-leaf 2-way interaction screen
(piece 4, numeric part; notes/miter_v2/PORT_CORE.md). The statistic's parity with the prototype is a gtest
(tests/cpp/test_exp_pair.cpp); here: the token's checks and its effect on an XOR target."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from miter import MiterClassifier

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_SMALLH": "1",
}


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


def _xor(n: int = 1200, p: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (((X[:, 0] > 0) ^ (X[:, 1] > 0)) ^ (rng.random(n) < 0.1)).astype(int)
    return X, y


def _fit(brd: str, X: Any, y: Any, **kw: Any) -> MiterClassifier:
    params: dict[str, Any] = dict(n_estimators=30, max_depth=6, random_state=1, n_jobs=1, early_stopping_rounds=None,
                                  grow_policy="symmetric", m_mult=0)
    params.update(kw)
    m = MiterClassifier(**params)
    with _env({**_BASE, "MITER_EXP_BRD": brd}):
        m.fit(X, y)
    return m


def test_needs_wy() -> None:
    X, y = _xor(200)
    with pytest.raises(ValueError, match="pair needs wy"):
        _fit("units,pair", X, y, n_estimators=2)


def test_pair_acts_on_xor() -> None:
    """Axis splits only (m_mult=0): the screen seeds the XOR columns where no single split has evidence."""
    X, y = _xor()
    a = _fit("units,phi,core", X, y).predict_proba(X)
    b = _fit("units,phi,core,pair", X, y).predict_proba(X)
    assert not np.array_equal(a, b)


def test_thread_count_independent() -> None:
    X, y = _xor(3000, 10, seed=3)
    a = _fit("units,phi,core,pair", X, y, n_jobs=1).predict_proba(X)
    b = _fit("units,phi,core,pair", X, y, n_jobs=4).predict_proba(X)
    np.testing.assert_array_equal(a, b)
