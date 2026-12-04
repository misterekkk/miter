"""MITER_EXP_QHIST (research switch): quantized gradient histograms in symmetric trees."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor


@contextmanager
def _qhist(spec: str | None) -> Iterator[None]:
    old = os.environ.get("MITER_EXP_QHIST")
    if spec is None:
        os.environ.pop("MITER_EXP_QHIST", None)
    else:
        os.environ["MITER_EXP_QHIST"] = spec
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MITER_EXP_QHIST", None)
        else:
            os.environ["MITER_EXP_QHIST"] = old


def _data(kind: str, n: int) -> tuple[np.ndarray, np.ndarray, Any]:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n, 8))
    X[::9, 2] = np.nan
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    if kind == "reg":
        return X, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return X, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    return X, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]), MiterClassifier


def _fit_pred(kind: str, n: int, spec: str | None, **kw: Any) -> np.ndarray:
    X, y, est = _data(kind, n)
    k = int(0.8 * n)
    params: dict[str, Any] = dict(n_estimators=30, random_state=1, n_jobs=1)
    params.update(kw)
    with _qhist(spec):
        m = est(**params).fit(X[:k], y[:k], eval_set=[(X[k:], y[k:])])
    out: np.ndarray = m.predict_proba(X) if est is MiterClassifier else m.predict(X)
    return out


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_integer_kernels_equal_double_kernels(kind: str) -> None:
    # The packed integer histograms are the dequantized gradients' double histograms, bit for bit.
    for n in (600, 40000):
        a = _fit_pred(kind, n, "bits=5,int=1")
        b = _fit_pred(kind, n, "bits=5,int=0")
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_thread_count_independent(kind: str) -> None:
    a = _fit_pred(kind, 40000, "bits=6", n_jobs=1)
    b = _fit_pred(kind, 40000, "bits=6", n_jobs=4)
    np.testing.assert_array_equal(a, b)


def test_off_is_unchanged_and_on_changes_the_model() -> None:
    base = _fit_pred("bin", 2000, None)
    np.testing.assert_array_equal(base, _fit_pred("bin", 2000, "0"))
    q = _fit_pred("bin", 2000, "bits=6")
    assert not np.array_equal(base, q)
    # Same quality ballpark: 6-bit gradients move the probabilities only a little.
    assert np.mean(np.abs(base - q)) < 0.05


def test_renew_and_bagging_run() -> None:
    a = _fit_pred("bin", 3000, "bits=4,renew=0", bagging_fraction=0.7)
    b = _fit_pred("bin", 3000, "bits=4,renew=1", bagging_fraction=0.7)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert not np.array_equal(a, b)


def test_bad_spec_raises() -> None:
    X, y, est = _data("reg", 200)
    for spec in ("bits=1", "bits=16", "foo=1"):
        with _qhist(spec), pytest.raises(Exception, match="MITER_EXP_QHIST"):
            est(n_estimators=2).fit(X, y)
