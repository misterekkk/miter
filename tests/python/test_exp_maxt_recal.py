"""MITER_EXP_MAXT recal=1 (exp/widediag): SFLIP shadows re-run at trees 1, 2, 4, 8, ... instead of tree 0 only."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from miter import MiterClassifier

BASE_ENV = {"MITER_EXP_B2": "sf", "MITER_EXP_UGAIN": "pq"}


@contextmanager
def _env(maxt: str) -> Iterator[None]:
    keys = {"MITER_EXP_MAXT": maxt, **BASE_ENV}
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _pred(maxt: str, n_estimators: int = 40) -> np.ndarray:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 30))
    X[:, 5:] = (X[:, 5:] > 1.2).astype(float)  # many sparse binary columns
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.6 * rng.normal(size=500) > 0.3).astype(int)
    with _env(maxt):
        m = MiterClassifier(
            n_estimators=n_estimators, random_state=1, n_jobs=1, max_depth=6
        ).fit(X, y)
    return m.predict_proba(X)[:, 1]


def test_recal0_is_the_default() -> None:
    np.testing.assert_array_equal(_pred("kappa=1"), _pred("kappa=1,recal=0"))


def test_first_tree_is_unchanged() -> None:
    # tree 0 is calibrated in both modes; recal only re-runs the shadows from tree 1 on
    np.testing.assert_array_equal(_pred("kappa=1", 1), _pred("kappa=1,recal=1", 1))


def test_recal_changes_a_long_fit_and_is_deterministic() -> None:
    a = _pred("kappa=1,recal=1")
    assert np.all(np.isfinite(a))
    np.testing.assert_array_equal(a, _pred("kappa=1,recal=1"))
    assert not np.array_equal(a, _pred("kappa=1"))


def test_bad_recal_raises() -> None:
    with pytest.raises(ValueError, match="recal"):
        _pred("kappa=1,recal=2")
