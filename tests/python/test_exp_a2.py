"""MITER_EXP_A2 (research switch): Wiener / James-Stein leaf shrink (1 - Q/G^2)_+ or G^2/(G^2+Q), symmetric trees."""

from __future__ import annotations

import json
import os
import pickle
import warnings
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


@pytest.mark.filterwarnings("ignore:.*grow_policy='leafwise':RuntimeWarning")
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


def _a2_factor(mode: int, G: float, Q: float) -> float:
    g2 = G * G
    if not g2 > 0:
        return 1.0
    q = max(Q, 0.0)
    f = 1 - q / g2 if mode == 1 else g2 / (g2 + q)
    return min(max(f, 0.0), 1.0)


def _leaf_groups(raw: np.ndarray) -> list[np.ndarray]:
    # Rows of one leaf share one raw prediction (one round); group by it.
    keys = [tuple(r) for r in np.round(np.atleast_2d(raw.T).T, 9)]
    groups: dict[tuple[float, ...], list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    return [np.asarray(v) for v in groups.values()]


@pytest.mark.parametrize("value", ["1", "soft"])
def test_leaf_values_by_hand_binary_weights_h3(value: str, tmp_path: Any) -> None:
    # One round, binary, sample weights (some 0), H3 from depth 0: every stored leaf must be
    # -lr G / (H + lambda) * factor(G, Q) with G, H, Q over all the leaf's rows and Q = sum (w r)^2
    # (r = p - y). Q = sum w r^2 (the unweighted-square error) gives errors ~1e-3 and fails.
    mode = 1 if value == "1" else 2
    rng = np.random.default_rng(5)
    n = 900
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + rng.logistic(size=n) > 0).astype(int)
    w = rng.exponential(size=n)
    w[::13] = 0.0
    lr, lam = 0.3, 1.0
    with _env(value):
        m = MiterClassifier(
            n_estimators=1, learning_rate=lr, lambda_l2=lam, max_depth=4, min_data_in_leaf=5, honest_min_depth=0,
            n_jobs=1, early_stopping_rounds=None, random_state=2,
        ).fit(X, y, sample_weight=w)
    f = tmp_path / "m.json"
    m.save_model(str(f))
    init = json.loads(f.read_text())["init_score"]
    p0 = 1 / (1 + np.exp(-init))
    r = p0 - y
    g = (w * r).astype(np.float32).astype(float)
    h = (w * p0 * (1 - p0)).astype(np.float32).astype(float)
    pr = m.predict_proba(X)[:, 1]
    leaf = np.log(pr / (1 - pr)) - init
    groups = _leaf_groups(leaf)
    assert len(groups) >= 4
    err = wrong = 0.0
    for idx in groups:
        G, H = g[idx].sum(), h[idx].sum()
        got = leaf[idx[0]]
        err = max(err, abs(-lr * G / (H + lam) * _a2_factor(mode, G, (g[idx] ** 2).sum()) - got))
        q_wrong = (w[idx] * r[idx] ** 2).sum()
        wrong = max(wrong, abs(-lr * G / (H + lam) * _a2_factor(mode, G, q_wrong) - got))
    assert err < 1e-8
    assert wrong > 1e-5  # the check tells the two Q forms apart


@pytest.mark.parametrize("value", ["1", "soft"])
def test_leaf_values_by_hand_shared_multiclass(value: str, tmp_path: Any) -> None:
    # One shared round (K = 5), sample weights: class k's leaf value uses class k's own G, H and
    # Q = sum (w (p_k - y_k))^2 over the leaf's rows (not the sketch gradient).
    mode = 1 if value == "1" else 2
    rng = np.random.default_rng(6)
    n, K = 3000, 5
    X = rng.normal(size=(n, 5))
    y = np.digitize(X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=n), [-1.5, -0.5, 0.5, 1.5])
    w = rng.exponential(size=n)
    w[::11] = 0.0
    lr, lam = 0.3, 1.0
    with _env(value):
        m = MiterClassifier(
            n_estimators=1, learning_rate=lr, lambda_l2=lam, max_depth=4, min_data_in_leaf=5,
            n_jobs=1, early_stopping_rounds=None, random_state=2,
        ).fit(X, y, sample_weight=w)
    f = tmp_path / "m.json"
    m.save_model(str(f))
    d = json.loads(f.read_text())
    assert len(d["trees"]) == 1  # one vector tree: shared multiclass
    init = np.asarray(d["init_scores"])
    e = np.exp(init - init.max())
    p0 = e / e.sum()
    Y = np.eye(K)[y]
    r = p0[None, :] - Y
    g = (w[:, None] * r).astype(np.float32).astype(float)
    h = (w[:, None] * np.maximum(2 * p0 * (1 - p0), 1e-16)[None, :] * np.ones((n, 1))).astype(np.float32).astype(float)
    lp = np.log(m.predict_proba(X))
    rel = (lp - lp[:, :1]) - (init - init[0])  # leaf value differences to class 0 (softmax drops the shift)
    groups = _leaf_groups(rel)
    assert len(groups) >= 4
    err = wrong = 0.0
    for idx in groups:
        v = np.empty(K)
        vw = np.empty(K)
        for c in range(K):
            G, H = g[idx, c].sum(), h[idx, c].sum()
            v[c] = -lr * G / (H + lam) * _a2_factor(mode, G, (g[idx, c] ** 2).sum())
            vw[c] = -lr * G / (H + lam) * _a2_factor(mode, G, (w[idx] * r[idx, c] ** 2).sum())
        got = rel[idx[0]]
        err = max(err, float(np.abs((v - v[0]) - got).max()))
        wrong = max(wrong, float(np.abs((vw - vw[0]) - got).max()))
    assert err < 5e-8
    assert wrong > 1e-5


@pytest.mark.filterwarnings("ignore:.*grow_policy='leafwise':RuntimeWarning")
def test_switch_values_validated_for_leafwise_and_valid_ones_warn() -> None:
    lw = dict(grow_policy="leafwise")
    for key, bad in (("MITER_EXP_A2", "SOFT"), ("MITER_EXP_A2", "bogus"), ("MITER_EXP_LOO_F", "true"),
                     ("MITER_EXP_UGAIN", "3")):
        with pytest.raises(Exception, match=key):
            _fit("bin", 300, None, {key: bad}, **lw)
    base = _pred(_fit("bin", 600, None, **lw), "bin", 600)
    for key, good in (("MITER_EXP_A2", "1"), ("MITER_EXP_LOO_F", "1"), ("MITER_EXP_UGAIN", "1")):
        with pytest.warns(RuntimeWarning, match=key):
            m = _fit("bin", 600, None, {key: good}, **lw)
        np.testing.assert_array_equal(base, _pred(m, "bin", 600))
    # Symmetric trees and switches set to 0 do not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _fit("bin", 300, "1")
        _fit("bin", 300, "0", **lw)
