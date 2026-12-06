"""MITER_EXP_CATROUTE: routing of categorical codes a split never saw in training (research switch).

A categorical split stores the codes that had no training rows where it was chosen ("absent": a
level seen elsewhere but not in this node, OTHER, MISSING without training NaN) and the left weight
of its training mass. A row with such a code goes down both children and gets the weighted mixture
of the two subtrees (src/core/categorical.hpp cat_route_fill, src/model/evaluator.cpp). Training is
unchanged: the trees are the same as without the switch, only prediction and the stored weights
differ. Unset, nothing changes at all (benchmarks/ci/model_hashes.py)."""

from __future__ import annotations

import json
import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import _extract_mixed_predict_inputs

KEY = "MITER_EXP_CATROUTE"
GROWS = ["symmetric", "leafwise"]


@contextmanager
def _env(val: str | None) -> Iterator[None]:
    old = os.environ.get(KEY)
    if val is None:
        os.environ.pop(KEY, None)
    else:
        os.environ[KEY] = val
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(KEY, None)
        else:
            os.environ[KEY] = old


def _levels(n_levels: int) -> list[str]:
    return [f"l{v}" for v in range(n_levels)]


def _synthetic(seed: int, n: int, n_levels: int = 40, n_seen: int = 25, nan_rate: float = 0.0):
    """Level effects from N(0, 1); training sees only the first `n_seen` levels. Test rows draw from
    every level, so a share of them hold a level training never saw (known truth: its effect)."""
    rng = np.random.default_rng(seed)
    eff = rng.normal(size=n_levels)
    cats = _levels(n_levels)

    def frame(lv: np.ndarray, x: np.ndarray, nan: np.ndarray) -> pd.DataFrame:
        v = np.array([cats[i] for i in lv], dtype=object)
        v[nan] = None
        return pd.DataFrame({"x": x, "c": pd.Categorical(v, categories=cats)})

    lv = rng.integers(0, n_seen, n)
    x = rng.normal(size=n)
    nan = rng.random(n) < nan_rate
    y = np.where(nan, 0.0, eff[lv]) + 0.5 * x + rng.normal(scale=0.5, size=n)
    lt = rng.integers(0, n_levels, 2000)
    xt = rng.normal(size=2000)
    Xt = frame(lt, xt, np.zeros(2000, dtype=bool))
    yt = eff[lt] + 0.5 * xt
    return frame(lv, x, nan), y, Xt, yt, lt >= n_seen


def _fit(grow: str, X: pd.DataFrame, y: np.ndarray, val: str | None, **kw: Any) -> miter.MiterRegressor:
    params: dict[str, Any] = dict(n_estimators=60, grow_policy=grow, random_state=1, n_jobs=1,
                                  early_stopping_rounds=None, max_ctr_complexity=0)
    fit_kw = {k: kw.pop(k) for k in ("eval_set",) if k in kw}
    params.update(kw)
    with _env(val):
        return miter.MiterRegressor(**params).fit(X, y, **fit_kw)


def _json(m: Any, fmt: int = 0) -> dict[str, Any]:
    return json.loads(_core.model_to_json(m._model, fmt))


def _evaluator(est: Any, X: pd.DataFrame) -> np.ndarray:
    n, num, vocab, idx = _extract_mixed_predict_inputs(X, est._model, fitted_on_dataframe=True)
    return np.asarray(_core.predict_raw_mixed(est._model, n, num, vocab, idx, 0)).reshape(n, -1)


# ---- an independent reference: the recursion over the JSON (categorical-only models) ----

def _codes(model: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    names = model["cat_features"][0]
    K = len(names)
    pos = {s: i for i, s in enumerate(names)}
    return np.array([K + 1 if v is None or (isinstance(v, float) and np.isnan(v)) else pos.get(v, K)
                     for v in X["c"].astype(object)])


def _ref_tree(tree: dict[str, Any], code: int) -> float:
    def split(node: dict[str, Any]) -> tuple[int, float]:  # 0 left, 1 right, 2 both
        if code in node.get("absent_categories", []):
            return 2, node["absent_left"]
        return (0 if code in node["left_categories"] else 1), 0.0

    if "levels" in tree:
        levels, leaves = tree["levels"], tree["leaf_values"]

        def lv(d: int, leaf: int) -> float:
            if d == len(levels):
                return float(leaves[leaf])
            way, w = split(levels[d])
            if way == 2:
                a = w * lv(d + 1, leaf << 1)
                b = (1.0 - w) * lv(d + 1, (leaf << 1) | 1)
                return a + b
            return lv(d + 1, (leaf << 1) | way)

        return lv(0, 0)
    nodes = tree["nodes"]

    def walk(i: int) -> float:
        node = nodes[i]
        if node["kind"] == "leaf":
            return float(node["leaf_value"])
        way, w = split(node)
        if way == 2:
            a = w * walk(node["left_child"])
            b = (1.0 - w) * walk(node["right_child"])
            return a + b
        return walk(node["left_child"] if way == 0 else node["right_child"])

    return walk(0)


def _reference(est: Any, X: pd.DataFrame) -> np.ndarray:
    model = _json(est)
    assert all(n["kind"] == "categorical" for t in model["trees"] for n in t.get("levels", []))
    codes = _codes(model, X)
    out = np.full(len(X), float(model["init_score"]))
    for tree in model["trees"]:
        out = out + np.array([_ref_tree(tree, int(c)) for c in codes])
    return out


def _cat_only(seed: int, n: int, train_nan: bool):
    rng = np.random.default_rng(seed)
    cats = _levels(12)
    lv = rng.integers(0, 8, n)  # levels 8..11 never in training
    v = np.array([cats[i] for i in lv], dtype=object)
    if train_nan:
        v[rng.random(n) < 0.1] = None
    y = (lv % 4) * 1.0 + 0.3 * (lv > 4) + rng.normal(scale=0.3, size=n)
    X = pd.DataFrame({"c": pd.Categorical(v, categories=cats)})
    t = np.array([cats[i] for i in range(12)] + [None] * 2, dtype=object)
    Xt = pd.DataFrame({"c": pd.Categorical(t, categories=cats)})
    return X, y, Xt


# ---- tests ----

@pytest.mark.parametrize("grow", GROWS)
@pytest.mark.parametrize("bad", ["2", "yes", "on", "EB"])
def test_switch_values_are_checked(grow: str, bad: str) -> None:
    X, y, *_ = _synthetic(0, 300)
    with pytest.raises(ValueError, match="MITER_EXP_CATROUTE"):
        _fit(grow, X, y, bad, n_estimators=2)


@pytest.mark.parametrize("grow", GROWS)
def test_off_stores_no_routes(grow: str) -> None:
    X, y, *_ = _synthetic(0, 800)
    for val in (None, "0"):
        m = _fit(grow, X, y, val, n_estimators=10)
        text = _core.model_to_json(m._model, 0)
        assert "absent_left" not in text
        assert json.loads(text)["format_version"] in (1, 2, 3)


@pytest.mark.parametrize("grow", GROWS)
@pytest.mark.parametrize("mode", ["1", "eb", "h", "lvl", "lvlh", "rare"])
def test_training_unchanged_and_seen_rows_bit_identical(grow: str, mode: str) -> None:
    X, y, Xt, _, unseen = _synthetic(1, 3000)
    off = _fit(grow, X, y, None)
    on = _fit(grow, X, y, mode)
    # The trees (written without routes) and the training losses are the same.
    assert _core.model_to_json(on._model, 3) == _core.model_to_json(off._model, 3)
    assert on.train_loss_ == off.train_loss_
    assert '"absent_left"' in _core.model_to_json(on._model, 0)
    p_off, p_on = off.predict(Xt), on.predict(Xt)
    if grow == "symmetric":
        # A level of training is present at every level of a symmetric tree it reaches.
        np.testing.assert_array_equal(p_on[~unseen], p_off[~unseen])
    assert np.mean(p_on[unseen] != p_off[unseen]) > 0.5
    np.testing.assert_array_equal(on.predict(X), on.predict(X))


@pytest.mark.parametrize("grow", GROWS)
@pytest.mark.parametrize("train_nan", [False, True])
def test_mixture_equals_reference_recursion(grow: str, train_nan: bool) -> None:
    X, y, Xt = _cat_only(2, 1500, train_nan)
    on = _fit(grow, X, y, "1", n_estimators=15, max_depth=3)
    off = _fit(grow, X, y, None, n_estimators=15, max_depth=3)
    ref = _reference(on, Xt)
    np.testing.assert_allclose(on._predict_raw(Xt).ravel(), ref, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(on._predict_raw(Xt).ravel(), _evaluator(on, Xt).ravel())
    model = _json(on)
    K = len(model["cat_features"][0])
    codes = _codes(model, Xt)
    nan_rows = codes == K + 1
    if train_nan:
        # MISSING had training rows: present wherever it went, routed as learned (no change) in
        # the symmetric trees; levels 8..11 (OTHER) change.
        if grow == "symmetric":
            np.testing.assert_array_equal(on.predict(Xt)[nan_rows], off.predict(Xt)[nan_rows])
    else:
        # MISSING never seen: absent at every split, so marginalized (no longer default_go_left).
        assert np.all(on.predict(Xt)[nan_rows] != off.predict(Xt)[nan_rows])
    assert np.all(on.predict(Xt)[codes == K] != off.predict(Xt)[codes == K])


def test_one_split_by_hand() -> None:
    X, y, Xt = _cat_only(3, 2000, False)
    on = _fit("leafwise", X, y, "h", n_estimators=1, max_depth=1, num_leaves=2)
    tree = _json(on)["trees"][0]
    root, leaves = tree["nodes"][0], tree["nodes"]
    w = root["absent_left"]
    left = leaves[root["left_child"]]["leaf_value"]
    right = leaves[root["right_child"]]["leaf_value"]
    init = _json(on)["init_score"]
    p = on.predict(Xt.iloc[[9]])[0]  # level 9: never in training
    assert 0.0 < w < 1.0
    assert p == pytest.approx(init + (w * left + (1.0 - w) * right), abs=1e-12)
    # Hessian mass (squared error: row counts): the share of training rows sent left.
    codes = _codes(_json(on), X)
    assert w == pytest.approx(np.mean(np.isin(codes, root["left_categories"])), abs=1e-12)


@pytest.mark.parametrize("grow", GROWS)
def test_save_load_and_pickle(grow: str, tmp_path: Path) -> None:
    X, y, Xt, _, _ = _synthetic(4, 1500)
    on = _fit(grow, X, y, "1", n_estimators=20)
    off = _fit(grow, X, y, None, n_estimators=20)
    p = on.predict(Xt)
    path = tmp_path / "m.json"
    on.save_model(str(path))
    assert json.loads(path.read_text())["format_version"] == 4
    with _env(None):  # loading needs no switch
        loaded = miter.MiterRegressor.load_model(str(path))
    np.testing.assert_array_equal(loaded.predict(Xt), p)
    assert _core.model_to_json(loaded._model, 0) == _core.model_to_json(on._model, 0)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(on)).predict(Xt), p)
    # Older formats keep the trees and drop the routes: the model predicts as without the switch.
    old_fmt = 3 if grow == "symmetric" else 1
    on.save_model(str(path), format_version=old_fmt)
    np.testing.assert_array_equal(miter.MiterRegressor.load_model(str(path)).predict(Xt), off.predict(Xt))


def test_routes_need_format_4() -> None:
    X, y, *_ = _synthetic(5, 800)
    on = _fit("symmetric", X, y, "1", n_estimators=5)
    text = _core.model_to_json(on._model, 0).replace('"format_version": 4', '"format_version": 3', 1)
    with pytest.raises(RuntimeError, match="format_version 4"):
        _core.model_from_json(text)
    bad = _core.model_to_json(on._model, 0).replace('"absent_left": 0.', '"absent_left": 1.5', 1)
    with pytest.raises(RuntimeError, match="absent_left"):
        _core.model_from_json(bad)


@pytest.mark.parametrize("grow", GROWS)
def test_threads_do_not_change_anything(grow: str) -> None:
    X, y, Xt, _, _ = _synthetic(6, 30000)
    a = _fit(grow, X, y, "1", n_estimators=15, n_jobs=1)
    b = _fit(grow, X, y, "1", n_estimators=15, n_jobs=4)
    ja, jb = _json(a), _json(b)
    for j in (ja, jb):
        j["params"].pop("n_jobs", None)
    assert ja == jb
    np.testing.assert_array_equal(a.predict(Xt), b.predict(Xt))


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
@pytest.mark.parametrize("mode", ["1", "h"])
def test_lignum_equals_evaluator(mode: str, tmp_path: Path) -> None:
    import test_lignum_parity as P

    n_routes = 0
    for task, grow, q, feat in P.CELLS:
        if feat not in ("categorical", "ctr"):
            continue
        with _env(mode):
            est, Xt = P._fit(task, grow, q, feat)
        n_routes += '"absent_left"' in _core.model_to_json(est._model, 0)
        P._same(est._predict_raw(Xt), P._evaluator(est, Xt))
        if '"absent_left"' in _core.model_to_json(est._model, 0):
            with pytest.raises(Exception, match="absent"):
                _core.LignumPredictor(est._model, 0).save(str(tmp_path / "m.bin"))
    assert n_routes > 0


def test_eval_set_is_scored_without_routes() -> None:
    """Early stopping is part of training: the validation rows are scored by the sets (as without
    the switch), so the validation losses, best_iteration and the trees are the same."""
    X, y, Xt, yt, unseen = _synthetic(7, 2000)
    kw = dict(n_estimators=300, early_stopping_rounds=20, eval_set=[(Xt, yt)])
    on = _fit("symmetric", X, y, "1", **kw)
    off = _fit("symmetric", X, y, None, **kw)
    assert _core.model_to_json(on._model, 3) == _core.model_to_json(off._model, 3)
    assert on.val_loss_ == off.val_loss_
    assert on.best_iteration_ == off.best_iteration_
    assert np.any(on.predict(Xt)[unseen] != off.predict(Xt)[unseen])


@pytest.mark.parametrize("grow", GROWS)
def test_bias_on_unseen_levels_shrinks(grow: str) -> None:
    """Known truth: an unseen level's effect has mean 0 (the prior of all levels). default_go_left
    sends it to the side with more hessian, a biased guess; the mixture is about unbiased."""
    biases: dict[str, list[float]] = {"off": [], "on": []}
    for seed in range(3):
        X, y, Xt, yt, unseen = _synthetic(10 + seed, 3000)
        for name, val in (("off", None), ("on", "1")):
            p = _fit(grow, X, y, val, n_estimators=150).predict(Xt)
            # The model's own centre for a new level: the mean over seen levels' effects.
            centre = np.mean(p[~unseen] - 0.5 * Xt["x"].to_numpy()[~unseen])
            biases[name].append(float(np.mean(p[unseen] - 0.5 * Xt["x"].to_numpy()[unseen]) - centre))
    assert np.mean(np.abs(biases["on"])) < np.mean(np.abs(biases["off"]))
