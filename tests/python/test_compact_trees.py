"""Symmetric trees stored in the oblivious form (the default; opt-out MITER_EXP_COMPACT_TREES=0):
fits, predictions (lignum and miter's evaluator), importances, pickle and JSON equal a fit that
stores full trees; formats 1 / 2 on request; the reader refuses mixed tree objects."""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core


@pytest.fixture(autouse=True)
def _reset_switch() -> Iterator[None]:
    yield
    _core._set_compact_trees(-1)


def _data(n: int = 900, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "small": pd.Categorical(rng.integers(0, 6, n).astype(str)),
            "big": pd.Categorical(rng.integers(0, 40, n).astype(str)),
        }
    )
    X.loc[rng.random(n) < 0.05, "a"] = np.nan
    z = (
        X["a"].fillna(0).to_numpy()
        + X["b"].to_numpy() * X["c"].to_numpy()
        + (X["small"].cat.codes.to_numpy() % 3) * 0.6
        + (X["big"].cat.codes.to_numpy() % 5) * 0.15
        + 0.3 * rng.normal(size=n)
    )
    return X, z


def _labels(z: np.ndarray, k: int) -> np.ndarray:
    return np.digitize(z, np.quantile(z, np.linspace(0, 1, k + 1)[1:-1]))


CASES: list[tuple[str, int, dict[str, Any]]] = [
    ("bin", 2, {}),
    ("bin", 2, {"max_depth": 1}),
    ("bin", 2, {"max_depth": 8, "k_proj": 3}),
    ("reg", 1, {"bagging_fraction": 0.7}),
    ("reg", 1, {"max_depth": 3, "max_ctr_complexity": 3}),
    ("multi", 3, {"multiclass_trees": "per_class"}),
    ("multi", 5, {"multiclass_trees": "shared"}),
    ("multi", 11, {"multiclass_trees": "shared", "max_depth": 7}),
]


def _fit(
    task: str, k: int, kw: dict[str, Any], compact: bool, eval_set: bool = False
) -> Any:
    _core._set_compact_trees(1 if compact else 0)
    X, z = _data()
    y: np.ndarray = z if task == "reg" else _labels(z, k)
    Est = miter.MiterRegressor if task == "reg" else miter.MiterClassifier
    params = {
        "n_estimators": 25,
        "learning_rate": 0.3,
        "random_state": 3,
        "n_jobs": 1,
        **kw,
    }
    if eval_set:
        yv = y.copy()
        yv[::3] = y[::-3][: len(yv[::3])]
        return Est(
            early_stopping_rounds=3,
            n_estimators=200,
            **{k_: v for k_, v in params.items() if k_ != "n_estimators"},
        ).fit(X, y, eval_set=[(X, yv)])
    return Est(early_stopping_rounds=None, **params).fit(X, y)


def _out(m: Any, X: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
    if isinstance(m, miter.MiterClassifier):
        return np.asarray(m.predict_proba(X, num_iteration=num_iteration))
    return np.asarray(m.predict(X, num_iteration=num_iteration))


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    a64 = np.ascontiguousarray(a, dtype=np.float64)
    b64 = np.ascontiguousarray(b, dtype=np.float64)
    return a64.shape == b64.shape and a64.tobytes() == b64.tobytes()


@pytest.mark.parametrize(("task", "k", "kw"), CASES)
@pytest.mark.parametrize("eval_set", [False, True])
def test_compact_fit_equals_full_fit(
    task: str, k: int, kw: dict[str, Any], eval_set: bool, tmp_path: Path
) -> None:
    X, _ = _data()
    full = _fit(task, k, kw, False, eval_set)
    comp = _fit(task, k, kw, True, eval_set)
    jf = _core.model_to_json(full._model)
    jc = _core.model_to_json(comp._model)
    assert json.loads(jf)["format_version"] in (1, 2)
    assert json.loads(jc)["format_version"] == 3
    assert len(jc) < len(jf)
    # The whole fit (splits, gains, CTR tables, leaf values) once expanded back.
    assert _core.model_to_json(_core._model_expand_trees(comp._model)) == jf
    assert comp.best_iteration_ == full.best_iteration_
    assert comp._model.n_trees == full._model.n_trees
    assert comp._model.n_rounds == full._model.n_rounds
    assert comp._model.shared_rounds == full._model.shared_rounds
    assert _same_bits(comp.feature_importances_, full.feature_importances_)
    assert _same_bits(
        comp._model.feature_importances_gain(), full._model.feature_importances_gain()
    )
    ref = _out(full, X)
    assert _same_bits(_out(comp, X), ref)
    rounds = comp._model.n_rounds
    for it in (1, max(1, rounds // 2), rounds):
        assert _same_bits(_out(comp, X, it), _out(full, X, it))
    # miter's own evaluator (the fallback when lignum cannot take a model).
    raw_c = miter.booster._eval_raw(
        comp._model, *miter.booster._prepare_predict_inputs(comp._model, X, True), 0
    )
    raw_f = miter.booster._eval_raw(
        full._model, *miter.booster._prepare_predict_inputs(full._model, X, True), 0
    )
    assert _same_bits(raw_c, raw_f)
    # Pickle and JSON stay compact and exact.
    blob = pickle.dumps(comp)
    assert len(blob) < len(pickle.dumps(full))
    back = pickle.loads(blob)
    assert _core.model_to_json(back._model) == jc
    assert _same_bits(_out(back, X), ref)
    path = str(tmp_path / "m.json")
    comp.save_model(path)
    loaded = type(comp).load_model(path)
    assert _core.model_to_json(loaded._model) == jc
    assert _same_bits(_out(loaded, X), ref)


def test_old_files_load_and_convert_with_the_switch(tmp_path: Path) -> None:
    X, _ = _data()
    for task, k, kw in (CASES[0], CASES[6]):
        full = _fit(task, k, kw, False)
        comp = _fit(task, k, kw, True)
        path = str(tmp_path / "old.json")
        full.save_model(path)  # format 1 / 2, as older miter wrote it
        _core._set_compact_trees(0)
        as_is = type(full).load_model(path)
        assert _core.model_to_json(as_is._model) == _core.model_to_json(full._model)
        _core._set_compact_trees(1)
        converted = type(full).load_model(path)
        assert _core.model_to_json(converted._model) == _core.model_to_json(comp._model)
        assert _same_bits(_out(converted, X), _out(full, X))
        old_pickle = pickle.dumps(full)
        assert _core.model_to_json(
            pickle.loads(old_pickle)._model
        ) == _core.model_to_json(comp._model)


def test_one_and_four_threads() -> None:
    X, z = _data(n=6000, seed=5)
    y = _labels(z, 2)
    models = []
    for nj in (1, 4):
        _core._set_compact_trees(1)
        models.append(
            miter.MiterClassifier(
                n_estimators=20, random_state=1, n_jobs=nj, early_stopping_rounds=None
            ).fit(X, y)
        )
    a, b = models
    ja = json.loads(_core.model_to_json(a._model))
    jb = json.loads(_core.model_to_json(b._model))
    ja["params"]["n_jobs"] = jb["params"]["n_jobs"] = 0
    assert ja == jb
    assert _same_bits(_out(a, X), _out(b, X))


def test_leafwise_models_are_unchanged() -> None:
    X, z = _data()
    y = _labels(z, 2)
    out = []
    for flag in (0, 1):
        _core._set_compact_trees(flag)
        m = miter.MiterClassifier(
            grow_policy="leafwise",
            n_estimators=10,
            random_state=0,
            early_stopping_rounds=None,
        ).fit(X, y)
        out.append(_core.model_to_json(m._model))
    assert out[0] == out[1]
    assert json.loads(out[0])["format_version"] == 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_numeric_only_input_through_both_predictors(dtype: Any) -> None:
    rng = np.random.default_rng(9)
    X = rng.normal(size=(3000, 6)).astype(dtype)
    X[rng.random(X.shape) < 0.03] = np.nan
    y = (np.nan_to_num(X[:, 0]) + X[:, 1] * X[:, 2] > 0).astype(int)
    out = []
    for flag in (0, 1):
        _core._set_compact_trees(flag)
        m = miter.MiterClassifier(
            n_estimators=30, random_state=2, early_stopping_rounds=None
        ).fit(X, y)
        mixed, dense = miter.booster._prepare_predict_inputs(m._model, X, False)
        out.append(
            (m.predict_proba(X), miter.booster._eval_raw(m._model, mixed, dense, 0))
        )
    assert _same_bits(out[0][0], out[1][0])
    assert _same_bits(out[0][1], out[1][1])


def test_compact_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """No override, no environment: symmetric trees are stored oblivious (format 3); the opt-out
    MITER_EXP_COMPACT_TREES=0 stores and loads full trees (format 1 / 2)."""
    monkeypatch.delenv("MITER_EXP_COMPACT_TREES", raising=False)
    _core._set_compact_trees(-1)
    X, z = _data()
    y = _labels(z, 2)
    default = miter.MiterClassifier(n_estimators=10, random_state=0, early_stopping_rounds=None).fit(X, y)
    jd = _core.model_to_json(default._model)
    assert json.loads(jd)["format_version"] == 3
    monkeypatch.setenv("MITER_EXP_COMPACT_TREES", "0")
    off = miter.MiterClassifier(n_estimators=10, random_state=0, early_stopping_rounds=None).fit(X, y)
    jo = _core.model_to_json(off._model)
    assert json.loads(jo)["format_version"] == 1
    assert _core.model_to_json(_core._model_expand_trees(default._model)) == jo
    # A format 3 model loads in the full form with the opt-out, and saves as format 1 again.
    assert _core.model_to_json(_core.model_from_json(jd)) == jo
    assert _core.model_to_json(pickle.loads(pickle.dumps(default))._model) == jo
    monkeypatch.setenv("MITER_EXP_COMPACT_TREES", "1")
    assert _core.model_to_json(_core.model_from_json(jo)) == jd


@pytest.mark.parametrize(("task", "k", "kw"), CASES)
def test_save_legacy_formats(task: str, k: int, kw: dict[str, Any], tmp_path: Path) -> None:
    """save_model(format_version=1 / 2) writes exactly the file a fit with full trees writes."""
    X, _ = _data()
    full = _fit(task, k, kw, False)
    comp = _fit(task, k, kw, True)  # leaves the switch on: files load in the oblivious form
    full_path = tmp_path / "full.json"
    full.save_model(str(full_path))
    full_text = full_path.read_text()
    needed = json.loads(full_text)["format_version"]
    for fmt in (1, 2, 3, None):
        path = tmp_path / f"f{fmt}.json"
        if fmt == 1 and needed == 2:
            with pytest.raises(ValueError, match="format_version 1"):
                comp.save_model(str(path), format_version=fmt)
            continue
        comp.save_model(str(path), format_version=fmt)
        text = path.read_text()
        assert json.loads(text)["format_version"] == (3 if fmt is None else fmt)
        if fmt == needed:
            assert text == full_text
        elif fmt in (1, 2):  # the same trees under the other header
            assert text == full_text.replace(
                f'"format_version": {needed}', f'"format_version": {fmt}', 1
            )
        else:
            assert text == _core.model_to_json(comp._model)
        loaded = type(comp).load_model(str(path))
        assert _core.model_to_json(loaded._model) == _core.model_to_json(comp._model)
        assert _same_bits(_out(loaded, X), _out(full, X))
    # Writing the legacy form leaves the model itself oblivious.
    assert json.loads(_core.model_to_json(comp._model))["format_version"] == 3


def test_save_format_version_checks(tmp_path: Path) -> None:
    m = _fit("bin", 2, {}, True)
    for bad in (0, 4, -1, True, 2.0, "2"):
        with pytest.raises(ValueError, match="format_version"):
            m.save_model(str(tmp_path / "x.json"), format_version=bad)
    for bad_core in (4, -1, 99):
        with pytest.raises(ValueError, match="format_version"):
            _core.model_to_json(m._model, bad_core)
    # Leaf-wise models hold no oblivious trees: every format writes the same trees.
    lw = miter.MiterRegressor(grow_policy="leafwise", n_estimators=5, early_stopping_rounds=None)
    X, z = _data()
    lw.fit(X, z)
    j1 = _core.model_to_json(lw._model)
    assert _core.model_to_json(lw._model, 1) == j1
    assert _core.model_to_json(lw._model, 3) == j1.replace('"format_version": 1', '"format_version": 3', 1)


def _tree_objects(text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    doc = json.loads(text)
    return doc, doc["trees"]


def test_reader_refuses_mixed_tree_forms() -> None:
    """Audit finding 3: a tree object with both `levels` and `nodes` / `n_leaves`, or a level with
    child links, is refused instead of silently ignoring the extra keys."""
    m = _fit("bin", 2, {"max_depth": 3}, True)
    full = _fit("bin", 2, {"max_depth": 3}, False)
    _core._set_compact_trees(1)
    doc, trees = _tree_objects(_core.model_to_json(m._model))
    _, full_trees = _tree_objects(_core.model_to_json(full._model))
    assert "levels" in trees[0] and trees[0]["levels"]
    cases = []
    for key, value in (("nodes", full_trees[0]["nodes"]), ("n_leaves", full_trees[0]["n_leaves"])):
        bad = json.loads(json.dumps(doc))
        bad["trees"][0][key] = value
        cases.append(bad)
    for key, value in (("left_child", 1), ("right_child", 2), ("left_child", 999999)):
        bad = json.loads(json.dumps(doc))
        bad["trees"][0]["levels"][0][key] = value
        cases.append(bad)
    for bad in cases:
        with pytest.raises(RuntimeError):
            _core.model_from_json(json.dumps(bad))
    assert _core.model_to_json(_core.model_from_json(json.dumps(doc))) == _core.model_to_json(m._model)


def test_predictor_cache_flag() -> None:
    """`_cache_predictor = False` (the AutoGluon adapter) keeps no lignum predictor, same output."""
    m = _fit("multi", 5, {"multiclass_trees": "shared"}, True)
    X, _ = _data()
    ref = _out(m, X)
    assert m._lignum_cache
    m._lignum_cache = {}
    m._cache_predictor = False
    assert _same_bits(_out(m, X), ref)
    assert not m._lignum_cache
    back = pickle.loads(pickle.dumps(m))
    assert back._cache_predictor is False
    assert _same_bits(_out(back, X), ref)
    assert not back._lignum_cache
