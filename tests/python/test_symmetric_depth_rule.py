"""Default depth of symmetric trees by training rows: 5 below 5,000, 6 below 20,000, else 8.

An explicit ``max_depth`` always wins, and the stored parameter stays -1 (the rule is resolved at fit).
"""

from __future__ import annotations

import json

import miter
import numpy as np
import pytest
from miter import _core


def _tree_depths(est: miter.MiterRegressor) -> set[int]:
    model = json.loads(_core.model_to_json(est._model, 3))
    return {int(t["depth"]) for t in model["trees"]}


def _data(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(n)
    X = rng.normal(size=(n, 4))
    # Strong signal in every feature: every level of the tree has a positive gain.
    y = X @ np.array([3.0, -2.0, 1.5, 1.0]) + np.sin(3.0 * X[:, 0]) + 0.1 * rng.normal(size=n)
    return X, y


@pytest.mark.parametrize(("n", "depth"), [(1000, 5), (4999, 5), (5000, 6), (19999, 6), (20000, 8)])
def test_default_depth_by_rows(n: int, depth: int) -> None:
    X, y = _data(n)
    est = miter.MiterRegressor(n_estimators=3, early_stopping_rounds=None, n_jobs=2).fit(X, y)
    assert _tree_depths(est) == {depth}
    assert est.get_params()["max_depth"] == -1
    assert est._model.params.max_depth == -1


@pytest.mark.parametrize(("n", "max_depth"), [(1000, 6), (1000, 8), (20000, 4), (20000, 6)])
def test_explicit_max_depth_wins(n: int, max_depth: int) -> None:
    X, y = _data(n)
    est = miter.MiterRegressor(n_estimators=3, early_stopping_rounds=None, n_jobs=2, max_depth=max_depth).fit(X, y)
    assert _tree_depths(est) == {max_depth}


def test_rule_counts_training_rows_not_eval_rows() -> None:
    X, y = _data(6000)
    est = miter.MiterRegressor(n_estimators=3, early_stopping_rounds=None, n_jobs=2)
    est.fit(X[:4000], y[:4000], eval_set=[(X[4000:], y[4000:])])
    assert _tree_depths(est) == {5}


def test_classifier_follows_the_same_rule() -> None:
    X, y = _data(6000)
    est = miter.MiterClassifier(n_estimators=3, early_stopping_rounds=None, n_jobs=2).fit(X, (y > 0).astype(int))
    assert _tree_depths(est) == {6}
