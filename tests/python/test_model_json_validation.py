"""Model files that a trained model never produces are rejected at load (found by the fuzzer,
tests/fuzz/fuzz_model_json.cpp): before, such files hung prediction (cycles in a tree), hit undefined
behaviour (NaN codes, out-of-range integers) or predicted differently in miter and lignum."""

from __future__ import annotations

import copy
import json

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core


@pytest.fixture(scope="module")
def models() -> dict[str, dict]:
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X["c"] = pd.Categorical([f"k{v}" for v in rng.integers(0, 40, n)])
    y = (X["a"] + np.sin(X["c"].cat.codes.to_numpy()) > 0).astype(int)
    out = {}
    for grow in ("leafwise", "symmetric"):
        # min_data_per_group 100 pools the 40 small categories, so the symmetric model uses CTR
        # splits and its file has CTR tables to corrupt below
        est = miter.MiterClassifier(n_estimators=4, grow_policy=grow, early_stopping_rounds=None, random_state=1,
                                    min_data_per_group=100)
        est.fit(X, y)
        out[grow] = json.loads(_core.model_to_json(est._model))
    return out


def _load(doc: dict) -> None:
    _core.model_from_json(json.dumps(doc))


def _first_split(doc: dict) -> tuple[dict, int, dict]:
    for tree in doc["trees"]:
        for i, node in enumerate(tree["nodes"]):
            if node["kind"] != "leaf":
                return tree, i, node
    raise AssertionError("no split")


def test_trained_models_load(models):
    for doc in models.values():
        _load(doc)


def test_cycles_and_shared_nodes_are_rejected(models):
    doc = copy.deepcopy(models["leafwise"])
    _, i, node = _first_split(doc)
    node["left_child"] = i  # a node that is its own child: prediction never ended
    with pytest.raises(RuntimeError, match="parent"):
        _load(doc)
    doc = copy.deepcopy(models["leafwise"])
    _, _, node = _first_split(doc)
    node["right_child"] = node["left_child"]  # two edges to one node
    with pytest.raises(RuntimeError, match="parent"):
        _load(doc)


def test_leaf_count_must_match(models):
    doc = copy.deepcopy(models["leafwise"])
    doc["trees"][0]["n_leaves"] += 1
    with pytest.raises(RuntimeError, match="n_leaves"):
        _load(doc)


def test_linear_quantizer_needs_a_positive_scale(models):
    doc = copy.deepcopy(models["leafwise"])
    q = next(q for q in doc["quantizers"] if not q["is_constant"] and not q.get("knots"))
    q["scale"] = 0.0  # infinite inputs gave NaN codes (undefined behaviour)
    with pytest.raises(RuntimeError, match="scale"):
        _load(doc)


def test_integers_out_of_range_are_rejected(models):
    doc = copy.deepcopy(models["leafwise"])
    _, _, node = _first_split(doc)
    node["left_child"] = 1e100  # cast to int64 was undefined behaviour
    with pytest.raises(RuntimeError, match="integer"):
        _load(doc)
    doc = copy.deepcopy(models["leafwise"])
    doc["params"]["random_state"] = -1  # became 2^64 - 1, which the file could not hold again
    with pytest.raises(RuntimeError, match="non-negative"):
        _load(doc)


def test_numeric_splits_on_categorical_features_are_rejected(models):
    doc = copy.deepcopy(models["leafwise"])
    _, _, node = _first_split(doc)
    feature = node["feature"] if node["kind"] == "axis" else node["features"][0]
    doc["feature_kinds"][feature] = 1  # miter and lignum read such a split differently
    doc["cat_features"][feature] = ["x"]
    with pytest.raises(RuntimeError, match="categorical|oblique"):
        _load(doc)


def test_malformed_ctr_tables_are_rejected(models):
    base = models["symmetric"]
    assert base["ctr_tables"], "the symmetric model has CTR tables"
    table = next(i for i, t in enumerate(base["ctr_tables"]) if t["slots"])

    doc = copy.deepcopy(base)
    t = doc["ctr_tables"][table]
    t["slots"] = [max(1, s) for s in t["slots"]]  # no empty slot: the lookup never ended
    with pytest.raises(RuntimeError, match="empty slot|slot index"):
        _load(doc)

    doc = copy.deepcopy(base)
    doc["ctr_tables"][table]["mask"] = "0000000000000fff"
    with pytest.raises(RuntimeError, match="power of 2|mask"):
        _load(doc)

    doc = copy.deepcopy(base)
    t = doc["ctr_tables"][table]
    t["slots"][t["slots"].index(next(s for s in t["slots"] if s))] = len(t["values"]) + 5
    with pytest.raises(RuntimeError, match="slot index"):
        _load(doc)

    doc = copy.deepcopy(base)
    # A split of a full tree ("nodes") or a level of an oblivious tree ("levels", the default).
    node = next(n for tree in doc["trees"] for n in tree.get("nodes", tree.get("levels", [])) if n["kind"] == "ctr")
    node["ctr_threshold"] = 1e39  # inf as a float: written as "inf", not JSON
    with pytest.raises(RuntimeError, match="ctr_threshold"):
        _load(doc)
