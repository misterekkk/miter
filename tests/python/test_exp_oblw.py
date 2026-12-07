"""MITER_EXP_OBLW (research switch, exp/widediag): history-weighted feature choice ("w") and one-Newton-step
gradient weights ("g") for oblique candidates of symmetric trees."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor


@contextmanager
def _env(value: str | None) -> Iterator[None]:
    old = os.environ.get("MITER_EXP_OBLW")
    if value is None:
        os.environ.pop("MITER_EXP_OBLW", None)
    else:
        os.environ["MITER_EXP_OBLW"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MITER_EXP_OBLW", None)
        else:
            os.environ["MITER_EXP_OBLW"] = old


def _data(n: int = 600, p: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, p))
    X[:, 1] = X[:, 0] + 0.3 * rng.normal(size=n)
    X[::11, 3] = np.nan
    y = ((X[:, 0] - X[:, 1]) + 0.4 * X[:, 2] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y


def _pred(value: str | None, est: type = MiterClassifier, **kw: object) -> np.ndarray:
    X, y = _data()
    if est is MiterRegressor:
        y = y + 0.1 * X[:, 2]
    params: dict[str, object] = dict(n_estimators=40, random_state=2, n_jobs=1)
    params.update(kw)
    with _env(value):
        m = est(**params).fit(X, y)
    return m.predict_proba(X)[:, 1] if est is MiterClassifier else m.predict(X)


def test_unset_and_zero_are_identical() -> None:
    np.testing.assert_array_equal(_pred(None), _pred("0"))


@pytest.mark.parametrize("value", ["w", "g", "wg"])
def test_modes_change_the_fit_and_are_deterministic(value: str) -> None:
    a = _pred(value)
    assert np.all(np.isfinite(a))
    np.testing.assert_array_equal(a, _pred(value))
    assert not np.array_equal(a, _pred(None))


@pytest.mark.parametrize("value", ["w", "g", "wg"])
def test_modes_run_on_regression_and_threads(value: str) -> None:
    a = _pred(value, MiterRegressor)
    assert np.all(np.isfinite(a))
    np.testing.assert_array_equal(_pred(value, n_jobs=1), _pred(value, n_jobs=2))


def test_no_oblique_means_no_change() -> None:
    np.testing.assert_array_equal(_pred("wg", m_mult=0), _pred(None, m_mult=0))


def test_bad_value_raises() -> None:
    with pytest.raises(ValueError, match="MITER_EXP_OBLW"):
        _pred("x")
