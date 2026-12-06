"""MITER_EXP_A2 (research switch): Wiener / James-Stein leaf shrink (1 - Q/G^2)_+ or G^2/(G^2+Q), symmetric trees."""

from __future__ import annotations

import json
import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor


@contextmanager
def _env(value: str | None, **extra: str | None) -> Iterator[None]:
    keys = {"MITER_EXP_A2": value, **extra}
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
        return df, s + 0.3 * rng.standard_t(3, size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc":  # 3 classes: one tree per class
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    # 5 classes: shared multiclass trees
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, -0.3, 0.3, 1.0]), MiterClassifier


def _fit(kind: str, n: int, value: str | None, extra: dict[str, str | None] | None = None, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(n_estimators=25, random_state=3, n_jobs=1)
    params.update(kw)
    with _env(value, **(extra or {})):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


def _trees(m: Any, tmp_path: Any) -> list[dict[str, Any]]:
    f = tmp_path / "m.json"
    m.save_model(str(f))
    trees: list[dict[str, Any]] = json.loads(f.read_text())["trees"]
    return trees


KINDS = ["reg", "bin", "mc", "mc5"]


@pytest.mark.parametrize("kind", KINDS)
def test_off_unchanged_on_changes_the_model(kind: str) -> None:
    base = _pred(_fit(kind, 800, None), kind, 800)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 800, "0"), kind, 800))
    hard = _pred(_fit(kind, 800, "1"), kind, 800)
    soft = _pred(_fit(kind, 800, "soft"), kind, 800)
    assert not np.array_equal(base, hard)
    assert not np.array_equal(base, soft)
    assert not np.array_equal(hard, soft)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("ugain", [None, "1"])
def test_one_round_same_structure_smaller_leaves(kind: str, ugain: str | None, tmp_path: Any) -> None:
    # A2 changes the leaf values only: one round has the same splits, and every leaf is shrunk towards 0
    # (factor in [0, 1]); the soft factor G^2/(G^2+Q) >= the hard one (1 - Q/G^2)_+.
    extra = {"MITER_EXP_UGAIN": ugain}
    trees = {v: _trees(_fit(kind, 800, v, extra, n_estimators=1), tmp_path) for v in (None, "1", "soft")}
    for t_base, t_hard, t_soft in zip(trees[None], trees["1"], trees["soft"], strict=True):
        assert t_base["levels"] == t_hard["levels"] == t_soft["levels"]
        b = np.abs(np.asarray(t_base["leaf_values"]))
        h = np.abs(np.asarray(t_hard["leaf_values"]))
        s = np.abs(np.asarray(t_soft["leaf_values"]))
        assert (h <= b * (1 + 1e-12)).all() and (s <= b * (1 + 1e-12)).all()
        assert (h <= s * (1 + 1e-12)).all()
        assert (h < b).any()


def test_one_row_leaves_are_zeroed_by_the_hard_form(tmp_path: Any) -> None:
    # A lone outlier in its own leaf: Q = g^2 = G^2, so the hard factor is 0 and the leaf stores 0;
    # the soft factor is 1/2.
    X = np.r_[np.zeros(30), [10.0]].reshape(-1, 1)
    y = np.r_[np.zeros(30), [5.0]]
    vals = {}
    for v in (None, "1", "soft"):
        with _env(v):
            m = MiterRegressor(
                n_estimators=1, max_depth=1, min_data_in_leaf=1, lambda_l2=0.0, learning_rate=1.0,
                random_state=1, n_jobs=1, m_mult=0,
            ).fit(X, y)
        vals[v] = np.asarray(_trees(m, tmp_path)[0]["leaf_values"])
    lone = int(np.argmax(np.abs(vals[None])))
    assert vals[None][lone] != 0.0
    assert vals["1"][lone] == 0.0
    np.testing.assert_allclose(vals["soft"][lone], vals[None][lone] / 2, rtol=1e-12)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5"])
def test_thread_count_independent(kind: str) -> None:
    for v in ("1", "soft"):
        a = _pred(_fit(kind, 40000, v, n_jobs=1, n_estimators=10), kind, 40000)
        b = _pred(_fit(kind, 40000, v, n_jobs=4, n_estimators=10), kind, 40000)
        np.testing.assert_array_equal(a, b)


def test_honest_bagging_and_leafwise() -> None:
    # Binary <= 1,000 rows: H3 on (leaf values and Q on all rows); bagging; leaf-wise ignores the switch.
    assert not np.array_equal(_pred(_fit("bin", 900, None), "bin", 900), _pred(_fit("bin", 900, "1"), "bin", 900))
    a = _fit("bin", 3000, "1", bagging_fraction=0.7)
    assert np.isfinite(_pred(a, "bin", 3000)).all()
    lw = dict(grow_policy="leafwise")
    np.testing.assert_array_equal(
        _pred(_fit("bin", 1500, None, **lw), "bin", 1500), _pred(_fit("bin", 1500, "1", **lw), "bin", 1500)
    )


def test_sample_weights() -> None:
    # Q squares the weighted gradient; weights change the shrunk model and keep it finite.
    X, y, _ = _data("reg", 900)
    w = np.random.default_rng(1).uniform(0.2, 3.0, size=len(y))
    with _env("1"):
        a = MiterRegressor(n_estimators=20, random_state=3, n_jobs=1).fit(X, y).predict(X)
        b = MiterRegressor(n_estimators=20, random_state=3, n_jobs=1).fit(X, y, sample_weight=w).predict(X)
    assert np.isfinite(b).all()
    assert not np.array_equal(a, b)


def test_save_load_and_pickle(tmp_path: Any) -> None:
    for kind, est in (("bin", MiterClassifier), ("mc5", MiterClassifier), ("reg", MiterRegressor)):
        m = _fit(kind, 900, "1")
        p = _pred(m, kind, 900)
        for ext in ("json", "bin"):
            f = tmp_path / f"m.{ext}"
            m.save_model(str(f))
            np.testing.assert_array_equal(p, _pred(est.load_model(str(f)), kind, 900))
        np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), kind, 900))


@pytest.mark.parametrize("value", ["2", "hard", "yes", "-1"])
def test_bad_value_raises(value: str) -> None:
    with pytest.raises(Exception, match="MITER_EXP_A2"):
        _fit("bin", 300, value)


def test_qhist_combination_raises() -> None:
    with pytest.raises(Exception, match="MITER_EXP_A2"):
        _fit("bin", 300, "1", {"MITER_EXP_QHIST": "6"})
