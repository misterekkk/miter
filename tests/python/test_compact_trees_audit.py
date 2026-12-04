"""Audit of the oblivious tree form (MITER_EXP_COMPACT_TREES): hand-edited format 3 files are
refused or load and predict like their expansion; pickles move across the switch; unseen and
missing categories and all-missing rows predict as with full trees."""

from __future__ import annotations

import copy
import json
import pickle
from collections.abc import Callable, Iterator
from typing import Any

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import _prepare_predict_inputs


@pytest.fixture(autouse=True)
def _reset_switch() -> Iterator[None]:
    yield
    _core._set_compact_trees(-1)


def _data(n: int = 900, seed: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"x{j}": rng.normal(size=n) for j in range(5)})
    X["c"] = pd.Categorical(rng.integers(0, 5, n).astype(str))
    X["h"] = pd.Categorical(rng.integers(0, 50, n).astype(str))
    X.loc[rng.random(n) < 0.1, "x0"] = np.nan
    X.loc[rng.random(n) < 0.05, "c"] = np.nan
    z = (
        X["x0"].fillna(0).to_numpy()
        + X["x1"].to_numpy() * X["x2"].to_numpy()
        + (X["c"].cat.codes.to_numpy() % 3) * 0.5
        + (X["h"].cat.codes.to_numpy() % 7) * 0.2
        + 0.3 * rng.normal(size=n)
    )
    return X, z


def _odd_rows(X: pd.DataFrame) -> pd.DataFrame:
    T = X.copy()
    T["c"] = T["c"].cat.add_categories(["unseen"])
    T.iloc[:15, T.columns.get_loc("c")] = "unseen"
    T.iloc[15:30, T.columns.get_loc("c")] = np.nan
    for c in [c for c in T.columns if c.startswith("x")]:
        T.iloc[30:45, T.columns.get_loc(c)] = np.nan
    return T


COMMON: dict[str, Any] = {
    "n_estimators": 10,
    "learning_rate": 0.3,
    "random_state": 0,
    "early_stopping_rounds": None,
    "max_cat_to_onehot": 8,
    "k_proj": 3,
    "ctr_min_cardinality": 2,
    "max_depth": 4,
    "n_jobs": 1,
}


def _fit(kind: str, compact: bool) -> Any:
    _core._set_compact_trees(1 if compact else 0)
    X, z = _data()
    if kind == "reg":
        return miter.MiterRegressor(**COMMON).fit(X, z)
    if kind == "bin":
        return miter.MiterClassifier(**COMMON).fit(X, (z > np.median(z)).astype(int))
    y = np.digitize(z, np.quantile(z, [0.25, 0.5, 0.75]))
    return miter.MiterClassifier(multiclass_trees=kind, **COMMON).fit(X, y)


def _same_bits(a: Any, b: Any) -> bool:
    a64 = np.ascontiguousarray(a, dtype=np.float64)
    b64 = np.ascontiguousarray(b, dtype=np.float64)
    return a64.shape == b64.shape and a64.tobytes() == b64.tobytes()


def _raw_both(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """miter's evaluator and lignum (None when lignum does not take the model: k > 3 oblique)."""
    mixed, _ = _prepare_predict_inputs(model, X, True)
    assert mixed is not None
    n_rows, num_cols, vocabs, idx = mixed
    ev = np.asarray(_core.predict_raw_mixed(model, n_rows, num_cols, vocabs, idx, 0))
    try:
        lp = _core.LignumPredictor(model, 0)
    except ValueError:
        return ev, None
    return ev, np.asarray(lp.predict_raw_mixed(n_rows, num_cols, vocabs, idx))


Mut = Callable[[dict[str, Any]], None]


def _t0(j: dict[str, Any]) -> dict[str, Any]:
    tree: dict[str, Any] = j["trees"][0]
    return tree


def _set_level(level: dict[str, Any]) -> Mut:
    return lambda j: _t0(j)["levels"].__setitem__(0, copy.deepcopy(level))


REFUSED: dict[str, Mut] = {
    "depth_neg": lambda j: _t0(j).__setitem__("depth", -1),
    "depth_9": lambda j: _t0(j).__setitem__("depth", 9),
    "depth_huge": lambda j: _t0(j).__setitem__("depth", 2**62),
    "depth_float": lambda j: _t0(j).__setitem__("depth", 2.5),
    "levels_plus1": lambda j: _t0(j)["levels"].append(copy.deepcopy(_t0(j)["levels"][0])),
    "levels_minus1": lambda j: _t0(j)["levels"].pop(),
    "leaf_minus1": lambda j: _t0(j)["leaf_values"].pop(),
    "leaf_plus1": lambda j: _t0(j)["leaf_values"].append(0.5),
    "leaf_x5": lambda j: _t0(j).__setitem__("leaf_values", _t0(j)["leaf_values"] * 5),
    "leaf_missing": lambda j: _t0(j).pop("leaf_values"),
    "format_2": lambda j: j.__setitem__("format_version", 2),
    "level_leaf": _set_level({"kind": "leaf", "leaf_value": 1.0}),
    "axis_feature_oob": _set_level(
        {"kind": "axis", "feature": 7, "threshold_u16": 5, "nan_go_left": True, "split_gain": 1.0}
    ),
    "axis_on_categorical": _set_level(
        {"kind": "axis", "feature": 6, "threshold_u16": 5, "nan_go_left": True, "split_gain": 1.0}
    ),
    "category_256": _set_level(
        {
            "kind": "categorical",
            "feature": 5,
            "left_categories": [256],
            "default_go_left": True,
            "split_gain": 1.0,
        }
    ),
    "oblique_k9": _set_level(
        {
            "kind": "oblique",
            "k": 9,
            "features": [0] * 9,
            "weights": [1] * 9,
            "threshold": 0,
            "nan_go_left": True,
            "split_gain": 1.0,
        }
    ),
    "oblique_k4_short": _set_level(
        {
            "kind": "oblique",
            "k": 4,
            "features": [0, 1, 2],
            "weights": [1, 2, 3],
            "threshold": 0,
            "nan_go_left": True,
            "split_gain": 1.0,
        }
    ),
    "ctr_oob": _set_level({"kind": "ctr", "ctr_id": 10**6, "ctr_threshold": 0.5, "split_gain": 1.0}),
}

LOADED: dict[str, Mut] = {
    "depth0": lambda j: _t0(j).update(
        depth=0,
        levels=[],
        leaf_values=_t0(j)["leaf_values"][: len(_t0(j)["leaf_values"]) >> _t0(j)["depth"]],
    ),
    "depth8": lambda j: _t0(j).update(
        depth=8,
        levels=[
            {
                "kind": "axis",
                "feature": q % 5,
                "threshold_u16": 30000 + 100 * q,
                "nan_go_left": bool(q % 2),
                "split_gain": 1.0,
            }
            for q in range(8)
        ],
        leaf_values=[
            0.001 * i for i in range(256 * (len(_t0(j)["leaf_values"]) >> _t0(j)["depth"]))
        ],
    ),
    "categorical_every_level": lambda j: _t0(j).__setitem__(
        "levels",
        [
            {
                "kind": "categorical",
                "feature": 5 + q % 2,
                "left_categories": list(range(q, 40, 3)),
                "default_go_left": bool(q % 2),
                "split_gain": 0.5,
            }
            for q in range(_t0(j)["depth"])
        ],
    ),
    "oblique_k8_every_level": lambda j: _t0(j).__setitem__(
        "levels",
        [
            {
                "kind": "oblique",
                "k": 8 - q % 4,
                "features": [(q + r) % 5 for r in range(8 - q % 4)],
                "weights": [(-1) ** r * (100 + 37 * r) for r in range(8 - q % 4)],
                "threshold": 5 - 3 * q,
                "nan_go_left": bool(q % 2),
                "split_gain": 0.25,
            }
            for q in range(_t0(j)["depth"])
        ],
    ),
    "leafwise_policy": lambda j: j["params"].__setitem__("grow_policy", "leafwise"),
}


@pytest.mark.parametrize("kind", ["bin", "reg", "shared", "per_class"])
def test_hand_edited_format3_files(kind: str) -> None:
    base = json.loads(_core.model_to_json(_fit(kind, True)._model))
    assert base["format_version"] == 3
    X = _odd_rows(_data()[0])
    for _name, fn in REFUSED.items():
        j = copy.deepcopy(base)
        fn(j)
        with pytest.raises(RuntimeError):
            _core.model_from_json(json.dumps(j))
    for name, fn in LOADED.items():
        j = copy.deepcopy(base)
        fn(j)
        text = json.dumps(j)
        for flag in (0, 1):
            _core._set_compact_trees(flag)
            m = _core.model_from_json(text)
            full = _core._model_expand_trees(m)
            ev, lg = _raw_both(m, X)
            ev_f, lg_f = _raw_both(full, X)
            assert _same_bits(ev, ev_f), name
            assert (lg is None) == (lg_f is None), name
            if lg is not None:
                assert _same_bits(lg, lg_f), name
                assert np.allclose(ev, lg, rtol=1e-12, atol=1e-12), name
            assert _same_bits(m.feature_importances_split(), full.feature_importances_split())
            assert _same_bits(m.feature_importances_gain(), full.feature_importances_gain())
            assert _core.model_to_json(_core.model_from_json(_core.model_to_json(m))) == (
                _core.model_to_json(m)
            )


@pytest.mark.parametrize("kind", ["bin", "reg", "shared", "per_class"])
def test_pickle_across_the_switch(kind: str) -> None:
    X = _odd_rows(_data()[0])
    full = _fit(kind, False)
    comp = _fit(kind, True)
    predict = full.predict if kind == "reg" else full.predict_proba
    ref = np.asarray(predict(X))
    for blob, saved_compact in ((pickle.dumps(full), False), (pickle.dumps(comp), True)):
        for flag in (0, 1):
            _core._set_compact_trees(flag)
            back = pickle.loads(blob)
            out = back.predict(X) if kind == "reg" else back.predict_proba(X)
            assert _same_bits(out, ref), (saved_compact, flag)
            fmt = json.loads(_core.model_to_json(back._model))["format_version"]
            # Loaded with the switch on, or saved compact: format 3; otherwise as before.
            assert (fmt == 3) == (saved_compact or flag == 1)
            assert _same_bits(back.feature_importances_, full.feature_importances_)
