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


def _mixed(n: int, seed: int = 3) -> tuple[Any, np.ndarray]:
    """Numeric, sparse mutually exclusive (EFB), low- and high-cardinality categorical columns."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 4))
    num[::13, 1] = np.nan
    which = rng.integers(0, 4, size=n)
    sparse = np.zeros((n, 4))
    sparse[np.arange(n), which] = rng.normal(size=n) + 2.0
    lo = rng.integers(0, 3, size=n)
    hi = rng.integers(0, 60, size=n)
    hi2 = rng.integers(0, 25, size=n)
    eff = rng.normal(size=60)
    s = num[:, 0] + np.nan_to_num(num[:, 1]) * 0.5 + sparse[:, 2] * 0.4 + 0.6 * lo + eff[hi]
    s = s + 0.3 * (hi2 % 3)
    X = pd.DataFrame(np.hstack([num, sparse]), columns=[f"x{i}" for i in range(8)])
    X["lo"] = pd.Categorical(lo)
    X["hi"] = pd.Categorical(hi)
    X["hi2"] = pd.Categorical(hi2)
    return X, s + 0.5 * rng.normal(size=n)


def _fit_mixed(kind: str, n: int, spec: str | None, **kw: Any) -> np.ndarray:
    X, s = _mixed(n)
    k = int(0.8 * n)
    if kind == "reg":
        y: np.ndarray = s
        est: Any = MiterRegressor
    elif kind == "bin":
        y = (s > np.median(s)).astype(int)
        est = MiterClassifier
    else:
        y = np.digitize(s, np.quantile(s, [0.25, 0.5, 0.75]))
        est = MiterClassifier
    params: dict[str, Any] = dict(n_estimators=12, random_state=1, n_jobs=1)
    params.update(kw)
    with _qhist(spec):
        m = est(**params).fit(X.iloc[:k], y[:k], eval_set=[(X.iloc[k:], y[k:])])
    out: np.ndarray = m.predict_proba(X) if est is MiterClassifier else m.predict(X)
    return out


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_integer_kernels_equal_double_kernels_ctr_efb_cat(kind: str) -> None:
    # CTR, categorical, EFB and single-feature histograms, the sampled oblique refit: integer
    # kernels give the double kernels' sums of the dequantized gradients.
    for n, kw in ((900, {}), (40000, {"oblique_sample_rows": 4000})):
        a = _fit_mixed(kind, n, "bits=6,int=1", **kw)
        b = _fit_mixed(kind, n, "bits=6,int=0", **kw)
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_thread_count_independent_ctr_efb_cat(kind: str) -> None:
    kw = {"oblique_sample_rows": 4000}
    a = _fit_mixed(kind, 40000, "bits=5", n_jobs=1, **kw)
    b = _fit_mixed(kind, 40000, "bits=5", n_jobs=4, **kw)
    np.testing.assert_array_equal(a, b)


def test_single_feature_waves() -> None:
    # One numeric feature: the chunk-wave path (several threads) and the plain one agree.
    rng = np.random.default_rng(5)
    n = 70000
    X = rng.normal(size=(n, 1))
    y = (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    out = []
    for spec, nj in (("bits=6,int=1", 1), ("bits=6,int=1", 4), ("bits=6,int=0", 4)):
        with _qhist(spec):
            m = MiterClassifier(n_estimators=8, random_state=1, n_jobs=nj).fit(X, y)
        out.append(m.predict_proba(X))
    np.testing.assert_array_equal(out[0], out[1])
    np.testing.assert_array_equal(out[0], out[2])


def test_trace_and_auto_bits(capfd: pytest.CaptureFixture[str]) -> None:
    # trace=1 prints one line per tree; integer kernels are on at this size.
    _fit_pred("bin", 3000, "bits=6,trace=1", n_estimators=3)
    err = capfd.readouterr().err
    lines = [ln for ln in err.splitlines() if ln.startswith("qhist tree=")]
    assert len(lines) == 3
    assert all(" bits=6 int=1 " in ln for ln in lines)
    # auto=1 with bits=15 on non-unit hessians lowers the bits until the packed fields fit.
    _fit_pred("bin", 20000, "bits=15,auto=1,trace=1", n_estimators=2)
    err = capfd.readouterr().err
    lines = [ln for ln in err.splitlines() if ln.startswith("qhist tree=")]
    assert len(lines) == 2
    assert all(" int=1 " in ln and " bits=15 " not in ln for ln in lines)
    # Without auto the same spec falls back to the double kernels.
    _fit_pred("bin", 20000, "bits=15,trace=1", n_estimators=2)
    err = capfd.readouterr().err
    assert all(" bits=15 int=0 " in ln for ln in err.splitlines() if ln.startswith("qhist tree="))
