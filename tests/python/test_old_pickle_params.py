"""Audit 2026-12-07 M1 (cherry-picked from main 0c8e620): estimators pickled by an older miter get the parameters added since."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

from miter import MiterClassifier, MiterRegressor

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402

_NEW_SINCE_0_1 = (
    "efb",
    "ctr_min_cardinality",
    "ctr_max_combo_partners",
    "ctr_combo_min_rows",
    "multiclass_trees",
    "honest_min_depth",
    "early_stopping_rate",
    "early_stopping_offset",
    "record_train_loss",
)


def _binary(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y


def _clf(**kw: Any) -> MiterClassifier:
    base: dict[str, Any] = dict(n_estimators=15, early_stopping_rounds=None, n_jobs=1, k_proj=0)
    base.update(kw)
    return MiterClassifier(**base)


def test_old_pickle_gets_the_parameters_added_since() -> None:
    # M1: an estimator pickled before these parameters existed predicted, but repr, get_params,
    # clone and fit raised AttributeError.
    X, y = _binary(300)
    est = _clf().fit(X, y)
    state = est.__getstate__()
    for name in _NEW_SINCE_0_1:
        state.pop(name, None)
    old = MiterClassifier.__new__(MiterClassifier)
    old.__setstate__(state)
    np.testing.assert_array_equal(old.predict_proba(X), est.predict_proba(X))
    params = old.get_params()
    assert params["honest_min_depth"] == "off"  # the old behaviour, not today's "auto"
    assert params["efb"] is False and params["ctr_min_cardinality"] == 0
    assert params["multiclass_trees"] == "per_class"
    repr(old)
    clone(old).fit(X, y)
    old.fit(X, y)
    # A current pickle keeps its own values.
    new = pickle.loads(pickle.dumps(_clf(honest_min_depth=5).fit(X, y)))
    assert new.get_params()["honest_min_depth"] == 5
