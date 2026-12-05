"""MITER_EXP_LVL (research switch): row resampling for the symmetric split search, per level or tree."""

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

_KEYS = ("MITER_EXP_LVL", "MITER_EXP_LVL_RATE", "MITER_EXP_LVL_TEMP", "MITER_EXP_LVL_MIN_ROWS")


@contextmanager
def _env(**kw: str | None) -> Iterator[None]:
    keys = {k: kw.get(k.removeprefix("MITER_EXP_").lower()) for k in _KEYS}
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
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # K1 splits
    df["c_big"] = pd.Categorical(rng.integers(0, 9, size=n).astype(str))  # CTR splits
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    s = s + 0.4 * (df["c_big"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc":  # 3 classes: one tree per class
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    # 5 classes: shared multiclass trees (auto from 4 classes)
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, -0.3, 0.3, 1.0]), MiterClassifier


def _fit(kind: str, n: int, lvl: str | None, env: dict[str, str] | None = None, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(n_estimators=25, random_state=3, n_jobs=1)
    params.update(kw)
    with _env(lvl=lvl, **(env or {})):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


MODES = ["bern", "mvs", "bayes", "bern_tree", "mvs_tree", "bayes_tree"]


@pytest.mark.parametrize("kind", ["reg", "bin", "mc", "mc5"])
def test_off_is_unchanged_and_on_changes_the_model(kind: str) -> None:
    base = _pred(_fit(kind, 800, None), kind, 800)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 800, "0"), kind, 800))
    preds = {}
    for mode in MODES:
        preds[mode] = _pred(_fit(kind, 800, mode), kind, 800)
        assert np.isfinite(preds[mode]).all()
        assert not np.array_equal(base, preds[mode])
    # Per level and per tree are different draws.
    for k in ("bern", "mvs", "bayes"):
        assert not np.array_equal(preds[k], preds[k + "_tree"])


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5"])
@pytest.mark.parametrize("mode", ["bern", "mvs", "bayes"])
def test_thread_count_independent(kind: str, mode: str) -> None:
    # 40k rows: the parallel axis, categorical, oblique and CTR paths run.
    a = _pred(_fit(kind, 40000, mode, n_jobs=1, n_estimators=12), kind, 40000)
    b = _pred(_fit(kind, 40000, mode, n_jobs=4, n_estimators=12), kind, 40000)
    np.testing.assert_array_equal(a, b)


def test_identity_weights_agree() -> None:
    # Every path that keeps all rows with weight 1 gives the same model: rate 1, fewer rows than
    # MIN_ROWS (CatBoost keeps every row below 100), Bayesian temperature 0.
    ref = _pred(_fit("bin", 600, "bern", {"lvl_rate": "1"}), "bin", 600)
    for lvl, env in [
        ("mvs", {"lvl_rate": "1"}),
        ("bern", {"lvl_min_rows": "1000"}),
        ("mvs_tree", {"lvl_min_rows": "1000"}),
        ("bayes", {"lvl_temp": "0"}),
    ]:
        np.testing.assert_array_equal(ref, _pred(_fit("bin", 600, lvl, env), "bin", 600))
    # 80 rows < 100: Bernoulli keeps every row by default, Bayesian still reweights.
    small = _pred(_fit("bin", 80, "bern", {"lvl_rate": "1"}), "bin", 80)
    np.testing.assert_array_equal(small, _pred(_fit("bin", 80, "bern"), "bin", 80))
    assert not np.array_equal(small, _pred(_fit("bin", 80, "bayes"), "bin", 80))


def test_rate_and_temperature_change_the_model() -> None:
    a = _pred(_fit("bin", 900, "bern", {"lvl_rate": "0.5"}), "bin", 900)
    assert not np.array_equal(a, _pred(_fit("bin", 900, "bern"), "bin", 900))
    b = _pred(_fit("bin", 900, "bayes", {"lvl_temp": "2"}), "bin", 900)
    assert not np.array_equal(b, _pred(_fit("bin", 900, "bayes"), "bin", 900))


def test_honest_bagging_and_leafwise() -> None:
    # Binary <= 1,000 rows: H3 (honest_min_depth auto) is on; with it off the model differs.
    h3 = _pred(_fit("bin", 900, "bern"), "bin", 900)
    assert not np.array_equal(h3, _pred(_fit("bin", 900, "bern", honest_min_depth="off"), "bin", 900))
    a = _fit("bin", 3000, "mvs", bagging_fraction=0.7)
    assert np.isfinite(_pred(a, "bin", 3000)).all()
    # Leaf-wise trees are not changed by the switch.
    lw = dict(grow_policy="leafwise")
    np.testing.assert_array_equal(
        _pred(_fit("bin", 1500, None, **lw), "bin", 1500),
        _pred(_fit("bin", 1500, "bayes", **lw), "bin", 1500),
    )


def test_leaf_values_use_all_rows() -> None:
    # A depth-1 regression stump with lambda 0 and lr 1: whatever split the sample picked, each
    # leaf value is the mean of all rows that fall into it (not the sample's weighted mean).
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 1))
    y = X[:, 0] + rng.normal(size=400)
    with _env(lvl="bayes", lvl_temp="3"):
        m = MiterRegressor(
            n_estimators=1, max_depth=1, learning_rate=1.0, lambda_l2=0.0, random_state=1, n_jobs=1, m_mult=0
        ).fit(X, y)
    p = m.predict(X)
    assert len(np.unique(p)) == 2
    for v in np.unique(p):
        rows = p == v
        assert abs(v - y[rows].mean()) < 1e-4


def test_save_load_and_pickle(tmp_path) -> None:  # type: ignore[no-untyped-def]
    m = _fit("bin", 900, "mvs")
    p = _pred(m, "bin", 900)
    f = tmp_path / "m.json"
    m.save_model(str(f))
    np.testing.assert_array_equal(p, _pred(MiterClassifier.load_model(str(f)), "bin", 900))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 900))


@pytest.mark.parametrize(
    ("lvl", "env"),
    [
        ("yes", {}),
        ("bern_level", {}),
        ("bern", {"lvl_rate": "0"}),
        ("bern", {"lvl_rate": "1.5"}),
        ("bern", {"lvl_rate": "x"}),
        ("bayes", {"lvl_temp": "-1"}),
        ("mvs", {"lvl_min_rows": "2.5"}),
    ],
)
def test_bad_spec_raises(lvl: str, env: dict[str, str]) -> None:
    with pytest.raises(Exception, match="MITER_EXP_LVL"):
        _fit("bin", 300, lvl, env)


def test_qhist_combination_raises() -> None:
    os.environ["MITER_EXP_QHIST"] = "6"
    try:
        with pytest.raises(Exception, match="MITER_EXP_LVL"):
            _fit("bin", 300, "bern")
    finally:
        os.environ.pop("MITER_EXP_QHIST", None)
