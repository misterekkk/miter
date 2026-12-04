from __future__ import annotations

import pickle
from pathlib import Path

import miter
import numpy as np
import pandas as pd
import pytest


def _multiclass_data(
    n: int = 450, n_classes: int = 4, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X0 = rng.normal(size=n)
    X1 = rng.normal(size=n)
    cats = np.array(["a", "b", "c", "d"])[rng.integers(0, 4, size=n)]
    score = X0 + 0.7 * X1 + (cats == "b") * 0.8 - (cats == "d") * 0.8
    edges = np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1])
    y_idx = np.searchsorted(edges, score)
    X0[::17] = np.nan
    df = pd.DataFrame(
        {
            "x0": X0,
            "x1": X1,
            "x2": rng.normal(size=n),
            "c0": pd.Categorical(cats),
        }
    )
    labels = np.array([f"cls_{k}" for k in y_idx])
    return df, labels


@pytest.mark.parametrize("policy", ["leafwise", "symmetric"])
def test_multiclass_classifier_end_to_end(policy: str, tmp_path: Path) -> None:
    df, y = _multiclass_data(n=500, n_classes=4, seed=11)
    tr_df, va_df = df.iloc[:350], df.iloc[350:]
    tr_y, va_y = y[:350], y[350:]

    clf = miter.MiterClassifier(
        n_estimators=40,
        learning_rate=0.1,
        grow_policy=policy,
        num_leaves=15,
        max_depth=4,
        min_data_in_leaf=1 if policy == "symmetric" else 10,
        min_data_per_group=10,
        early_stopping_rounds=10,
        n_jobs=1,
        random_state=7,
    ).fit(tr_df, tr_y, eval_set=[(va_df, va_y)])

    assert clf.feature_importances_[3] > 0
    proba = clf.predict_proba(va_df)
    assert proba.shape == (len(va_df), 4)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)

    preds = clf.predict(va_df)
    assert set(preds) <= set(clf.classes_)
    acc = float(np.mean(preds == va_y))
    assert acc > 0.70

    # Thread determinism n_jobs=1 vs n_jobs=4 on pure numeric view
    X_num = tr_df[["x0", "x1", "x2"]].to_numpy(dtype=np.float64)
    c1 = miter.MiterClassifier(
        n_estimators=10, grow_policy=policy, early_stopping_rounds=None, n_jobs=1, random_state=3
    ).fit(X_num, tr_y)
    c4 = miter.MiterClassifier(
        n_estimators=10, grow_policy=policy, early_stopping_rounds=None, n_jobs=4, random_state=3
    ).fit(X_num, tr_y)
    np.testing.assert_array_equal(c1.predict_proba(X_num), c4.predict_proba(X_num))

    # Pickle and JSON roundtrip
    unpickled = pickle.loads(pickle.dumps(clf))
    np.testing.assert_array_equal(unpickled.predict_proba(va_df), proba)
    np.testing.assert_array_equal(unpickled.predict(va_df), preds)

    p_json = tmp_path / f"mc_{policy}.json"
    c1.save_model(str(p_json))
    loaded = miter.MiterClassifier.load_model(str(p_json))
    np.testing.assert_array_equal(loaded.predict_proba(X_num), c1.predict_proba(X_num))


def test_multiclass_unseen_eval_label_rejected() -> None:
    X = np.random.default_rng(0).normal(size=(60, 3))
    y = np.tile([0, 1, 2], 20)
    clf = miter.MiterClassifier(n_estimators=5, early_stopping_rounds=3)
    with pytest.raises(ValueError, match="unseen"):
        clf.fit(X[:40], y[:40], eval_set=[(X[40:], np.full(20, 3))])


# --- multiclass_trees (E24a: shared symmetric structure from 4 classes) -------------------------


def _fit(df: pd.DataFrame, y: np.ndarray, **kw) -> miter.MiterClassifier:
    return miter.MiterClassifier(n_estimators=40, learning_rate=0.1, random_state=0, n_jobs=1, **kw).fit(df, y)


def _trees(m: miter.MiterClassifier, tmp_path: Path, format_version: int | None = 2) -> list[dict]:
    """The trees as saved; format 2 (the default here) writes them in the full form ("nodes")."""
    import json

    path = tmp_path / "s.json"
    m.save_model(str(path), format_version=format_version)
    return json.loads(path.read_text())["trees"]


def _structure(m: miter.MiterClassifier, n_classes: int, tmp_path: Path) -> list[bool]:
    """Per round of a per-class model: whether the round's K trees share one split structure."""
    trees = _trees(m, tmp_path)
    rounds = [trees[i : i + n_classes] for i in range(0, len(trees), n_classes)]

    def splits(t: dict) -> list:
        return [node for node in t["nodes"] if node.get("kind") != "leaf"]

    return [all(splits(t) == splits(r[0]) for t in r) for r in rounds]


def test_auto_is_shared_from_four_classes_and_per_class_below(tmp_path: Path) -> None:
    df4, y4 = _multiclass_data(n=400, n_classes=4, seed=3)
    shared = _fit(df4, y4)
    trees = _trees(shared, tmp_path)  # one vector tree per round: 4 leaf values per leaf
    assert shared._model.shared_rounds and len(trees) == shared.best_iteration_
    assert all(len(t["leaf_values"]) == 4 * t["n_leaves"] for t in trees)
    stored = _trees(shared, tmp_path, None)  # as stored: oblivious trees, 2^depth leaves
    assert all(len(t["leaf_values"]) == 4 * 2 ** t.get("depth", 0) for t in stored if "levels" in t)
    per_class = _fit(df4, y4, multiclass_trees="per_class")
    assert not per_class._model.shared_rounds
    assert not any("leaf_values" in t for t in _trees(per_class, tmp_path))
    assert not all(_structure(per_class, 4, tmp_path))
    df3, y3 = _multiclass_data(n=400, n_classes=3, seed=3)
    np.testing.assert_array_equal(
        _fit(df3, y3).predict_proba(df3), _fit(df3, y3, multiclass_trees="per_class").predict_proba(df3)
    )


def test_auto_is_per_class_with_bagging_or_leafwise() -> None:
    df, y = _multiclass_data(n=400, n_classes=5, seed=4)
    for kw in ({"bagging_fraction": 0.8}, {"grow_policy": "leafwise"}):
        np.testing.assert_array_equal(
            _fit(df, y, **kw).predict_proba(df), _fit(df, y, multiclass_trees="per_class", **kw).predict_proba(df)
        )


def test_shared_rejects_bagging_and_unknown_values() -> None:
    df, y = _multiclass_data(n=300, n_classes=4, seed=5)
    with pytest.raises(ValueError, match="multiclass_trees"):
        _fit(df, y, multiclass_trees="shared", bagging_fraction=0.8)
    with pytest.raises(ValueError, match="multiclass_trees"):
        _fit(df, y, multiclass_trees="tree_per_class")


@pytest.mark.parametrize("mode", ["auto", "per_class", "shared"])
def test_multiclass_trees_survives_save_and_load(mode: str, tmp_path: Path) -> None:
    df, y = _multiclass_data(n=400, n_classes=4, seed=6)
    m = _fit(df, y, multiclass_trees=mode)
    path = tmp_path / "m.json"
    m.save_model(str(path))
    m2 = miter.MiterClassifier.load_model(str(path))
    assert m2.get_params()["multiclass_trees"] == mode
    np.testing.assert_array_equal(m2.predict_proba(df), m.predict_proba(df))
