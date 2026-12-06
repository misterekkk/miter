"""MITER_EXP_LOO_F (research switch): leave-one-out training-score update, symmetric trees."""

from __future__ import annotations

import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor
from sklearn.metrics import log_loss


@contextmanager
def _env(value: str | None, **extra: str) -> Iterator[None]:
    keys = {"MITER_EXP_LOO_F": value, **extra}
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


def _data(kind: str, n: int) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(n, 6))
    X[::7, 2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))
    df["c_big"] = pd.Categorical(rng.integers(0, 9, size=n).astype(str))
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    s = s + 0.4 * (df["c_big"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc":  # 3 classes: one tree per class
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    # 5 classes: shared multiclass trees
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, -0.3, 0.3, 1.0]), MiterClassifier


def _fit(kind: str, n: int, value: str | None, extra: dict[str, str] | None = None, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(n_estimators=25, random_state=3, n_jobs=1)
    params.update(kw)
    with _env(value, **(extra or {})):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


KINDS = ["reg", "bin", "mc", "mc5"]


@pytest.mark.parametrize("kind", KINDS)
def test_off_unchanged_on_changes_later_trees_only(kind: str) -> None:
    base = _pred(_fit(kind, 800, None), kind, 800)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 800, "0"), kind, 800))
    assert not np.array_equal(base, _pred(_fit(kind, 800, "1"), kind, 800))
    # The first round's trees see the same gradients and store the normal leaves.
    np.testing.assert_array_equal(
        _pred(_fit(kind, 800, None, n_estimators=1), kind, 800),
        _pred(_fit(kind, 800, "1", n_estimators=1), kind, 800),
    )


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5"])
def test_thread_count_independent(kind: str) -> None:
    a = _pred(_fit(kind, 40000, "1", n_jobs=1, n_estimators=12), kind, 40000)
    b = _pred(_fit(kind, 40000, "1", n_jobs=4, n_estimators=12), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["bin", "mc", "mc5"])
def test_validation_loss_uses_the_stored_leaves(kind: str) -> None:
    X, y, _ = _data(kind, 1200)
    with _env("1"):
        m = MiterClassifier(n_estimators=30, random_state=3, n_jobs=1, early_stopping_rounds=None).fit(
            X.iloc[:900], y[:900], eval_set=[(X.iloc[900:], y[900:])]
        )
    p = m.predict_proba(X.iloc[900:])
    assert abs(m.val_loss_[-1] - log_loss(y[900:], p, labels=np.unique(y))) < 1e-6


@pytest.mark.filterwarnings("ignore:.*grow_policy='leafwise':RuntimeWarning")
def test_honest_bagging_and_leafwise() -> None:
    # Binary <= 1,000 rows: H3 on; LOO_F still changes the fit.
    assert not np.array_equal(_pred(_fit("bin", 900, None), "bin", 900), _pred(_fit("bin", 900, "1"), "bin", 900))
    a = _fit("bin", 3000, "1", bagging_fraction=0.7)
    assert np.isfinite(_pred(a, "bin", 3000)).all()
    lw = dict(grow_policy="leafwise")
    np.testing.assert_array_equal(
        _pred(_fit("bin", 1500, None, **lw), "bin", 1500), _pred(_fit("bin", 1500, "1", **lw), "bin", 1500)
    )


def test_one_row_leaves_do_not_move() -> None:
    # Depth 1, min_data_in_leaf 1, lambda tiny: a leaf with one row gives that row a 0 update, so after one
    # tree its training score is still the prior. Checked through record_train_loss: finite and defined.
    X = np.r_[np.zeros(30), [10.0]].reshape(-1, 1)
    y = np.r_[np.zeros(30), [5.0]]
    with _env("1"):
        m = MiterRegressor(n_estimators=3, max_depth=1, min_data_in_leaf=1, lambda_l2=1e-6, learning_rate=1.0,
                           random_state=1, n_jobs=1, m_mult=0, record_train_loss=True).fit(X, y)
    assert np.isfinite(m.train_loss_).all()
    with _env(None):
        b = MiterRegressor(n_estimators=3, max_depth=1, min_data_in_leaf=1, lambda_l2=1e-6, learning_rate=1.0,
                           random_state=1, n_jobs=1, m_mult=0, record_train_loss=True).fit(X, y)
    # BASE fits the lone row; LOO_F leaves its residual: the training loss stays higher.
    assert m.train_loss_[0] > b.train_loss_[0]


def test_save_load_and_pickle(tmp_path) -> None:  # type: ignore[no-untyped-def]
    m = _fit("bin", 900, "1")
    p = _pred(m, "bin", 900)
    f = tmp_path / "m.json"
    m.save_model(str(f))
    np.testing.assert_array_equal(p, _pred(MiterClassifier.load_model(str(f)), "bin", 900))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 900))


@pytest.mark.parametrize("value", ["2", "yes", "-1"])
def test_bad_value_raises(value: str) -> None:
    with pytest.raises(Exception, match="MITER_EXP_LOO_F"):
        _fit("bin", 300, value)


def test_qhist_combination_raises() -> None:
    with pytest.raises(Exception, match="MITER_EXP_LOO_F"):
        _fit("bin", 300, "1", {"MITER_EXP_QHIST": "6"})


@pytest.mark.parametrize("kind", KINDS)
def test_composes_with_ugain_and_a2(kind: str) -> None:
    # Each combination runs, differs from LOO_F alone, and a 1-round model still equals the same switches
    # without LOO_F (the stored leaves do not depend on it).
    loo = _pred(_fit(kind, 800, "1"), kind, 800)
    for extra in ({"MITER_EXP_UGAIN": "1"}, {"MITER_EXP_A2": "1"}, {"MITER_EXP_UGAIN": "1", "MITER_EXP_A2": "soft"}):
        both = _pred(_fit(kind, 800, "1", extra), kind, 800)
        assert np.isfinite(both).all()
        assert not np.array_equal(loo, both)
        np.testing.assert_array_equal(
            _pred(_fit(kind, 800, None, extra, n_estimators=1), kind, 800),
            _pred(_fit(kind, 800, "1", extra, n_estimators=1), kind, 800),
        )


def test_thread_count_independent_with_ugain_and_a2() -> None:
    extra = {"MITER_EXP_UGAIN": "1", "MITER_EXP_A2": "1"}
    for kind in ("reg", "mc5"):
        a = _pred(_fit(kind, 40000, "1", extra, n_jobs=1, n_estimators=8), kind, 40000)
        b = _pred(_fit(kind, 40000, "1", extra, n_jobs=4, n_estimators=8), kind, 40000)
        np.testing.assert_array_equal(a, b)
