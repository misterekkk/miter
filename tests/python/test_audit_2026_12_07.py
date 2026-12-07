"""Regression tests for the fixes of the 2026-12-07 audit (notes/audit_2026-12-07/MAIN.md)."""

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


@pytest.mark.parametrize("n", [300, 1500])
def test_load_model_gives_back_honest_auto(tmp_path: Any, n: int) -> None:
    # M2: "auto" was stored resolved (3 or off) and came back as 3 or "off", so
    # clone(loaded).fit(other data) did not re-resolve.
    X, y = _binary(n)
    f = tmp_path / "m.json"
    _clf().fit(X, y).save_model(str(f))
    assert "estimator_params" not in f.read_text()  # default fits keep their files
    loaded = MiterClassifier.load_model(str(f))
    assert loaded.get_params()["honest_min_depth"] == "auto"
    X2, y2 = _binary(1800 - n, seed=1)  # the other side of the 1,000-row cut-off
    ref = _clf().fit(X2, y2)
    again = clone(loaded).fit(X2, y2)
    np.testing.assert_array_equal(again.predict_proba(X2), ref.predict_proba(X2))


@pytest.mark.parametrize("setting", ["off", 3, 0])
def test_load_model_keeps_an_explicit_honest_setting(tmp_path: Any, setting: Any) -> None:
    X, y = _binary(1500 if setting == "off" else 300)
    f = tmp_path / "m.json"
    _clf(honest_min_depth=setting).fit(X, y).save_model(str(f))
    assert MiterClassifier.load_model(str(f)).get_params()["honest_min_depth"] == setting


def test_load_model_gives_back_none_shape_defaults(tmp_path: Any) -> None:
    X, y = _binary(300)
    f = tmp_path / "m.json"
    _clf(lambda_l2=3.0, early_stopping_rounds="adaptive", n_estimators=20).fit(
        X, y, eval_set=[(X, y)]
    ).save_model(str(f))
    p = MiterClassifier.load_model(str(f)).get_params()
    assert p["lambda_l2"] == 3.0 and p["early_stopping_rounds"] == "adaptive"
    assert p["min_data_in_leaf"] is None and p["m_mult"] is None


def test_negative_n_jobs_give_the_same_model() -> None:
    # n_jobs=-2 is all cores but one (audit BOOST B7); the model does not depend on it.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4))
    y = X[:, 0] + 0.1 * rng.normal(size=3000)
    ref = MiterRegressor(n_estimators=10, n_jobs=1, early_stopping_rounds=None).fit(X, y).predict(X)
    for nj in (-2, -1000, 0):
        est = MiterRegressor(n_estimators=10, n_jobs=nj, early_stopping_rounds=None).fit(X, y)
        np.testing.assert_array_equal(est.predict(X), ref)
