"""Regression tests for the Python/API fixes of the 2026-12-05 audit (models do not change)."""

from __future__ import annotations

import json
import pickle
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor, _core


def _xy(n: int = 200, p: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    return X, X[:, 0] + 0.5 * X[:, 1]


# --- save_model / load_model keep the class labels (BUGS B1) ---------------------------------


@pytest.mark.parametrize(
    "labels",
    [
        np.array(["cat", "dog", "emu"]),
        np.array([-1, 1]),
        np.array([1, 2]),
        np.array([False, True]),
        np.array([1.0, 3.0]),
        np.array(["a", "b"], dtype=object),
        np.array([3, 7, 10]),
        np.array([2**40, 2**41], dtype=np.uint64),
    ],
)
def test_load_model_restores_class_labels(tmp_path, labels: np.ndarray) -> None:
    X, z = _xy()
    y = labels[np.digitize(z, np.quantile(z, np.linspace(0, 1, len(labels) + 1)[1:-1]))]
    est = MiterClassifier(n_estimators=8, n_jobs=1).fit(X, y)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = MiterClassifier.load_model(str(path))
    np.testing.assert_array_equal(loaded.classes_, est.classes_)
    assert loaded.classes_.dtype == est.classes_.dtype
    np.testing.assert_array_equal(loaded.predict(X), est.predict(X))
    np.testing.assert_array_equal(loaded.predict_proba(X), est.predict_proba(X))
    # The JSON round trip stays exact with the labels in it.
    text = _core.model_to_json(est._model)
    assert _core.model_to_json(_core.model_from_json(text)) == text


def test_default_labels_leave_the_model_file_unchanged(tmp_path) -> None:
    X, z = _xy()
    est = MiterClassifier(n_estimators=5, n_jobs=1).fit(X, (z > 0).astype(int))
    path = tmp_path / "m.json"
    est.save_model(str(path))
    assert "class_labels" not in json.loads(path.read_text())
    np.testing.assert_array_equal(MiterClassifier.load_model(str(path)).classes_, [0, 1])


def test_file_without_labels_loads_as_codes(tmp_path) -> None:
    # A file written before the labels were stored (same as removing them) still loads: 0..K-1.
    X, z = _xy()
    y = np.array(["lo", "mid", "hi"])[np.digitize(z, [-0.5, 0.5])]
    est = MiterClassifier(n_estimators=5, n_jobs=1).fit(X, y)
    doc = json.loads(_core.model_to_json(est._model))
    del doc["class_labels"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(doc))
    loaded = MiterClassifier.load_model(str(path))
    np.testing.assert_array_equal(loaded.classes_, [0, 1, 2])
    np.testing.assert_array_equal(loaded.predict_proba(X), est.predict_proba(X))


def test_class_labels_json_is_validated() -> None:
    X, z = _xy()
    est = MiterClassifier(n_estimators=3, n_jobs=1).fit(X, np.where(z > 0, "a", "b"))
    doc = json.loads(_core.model_to_json(est._model))
    doc["class_labels"]["values"] = ["a"]
    with pytest.raises(RuntimeError, match="class_labels"):
        _core.model_from_json(json.dumps(doc))


def test_unstorable_labels_warn_on_save(tmp_path) -> None:
    X, z = _xy()
    y = np.array([3 if v > 0 else 5 for v in z], dtype=object)  # Python ints in an object array
    est = MiterClassifier(n_estimators=3, n_jobs=1).fit(X, y)
    with pytest.warns(UserWarning, match="cannot be stored"):
        est.save_model(str(tmp_path / "m.json"))
    # Pickle keeps them.
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict(X), est.predict(X))


# --- column names after load_model, DataFrame vs array warnings, duplicates (DATA#3/#4, B4/B5) --


def test_loaded_model_checks_dataframe_column_names(tmp_path) -> None:
    X, y = _xy()
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    est = MiterRegressor(n_estimators=10, n_jobs=1).fit(df, y)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = MiterRegressor.load_model(str(path))
    np.testing.assert_array_equal(loaded.feature_names_in_, ["a", "b", "c"])
    np.testing.assert_array_equal(loaded.predict(df), est.predict(df))
    with pytest.raises(ValueError, match="Feature names mismatch"):
        loaded.predict(df[["b", "a", "c"]])


def test_loaded_array_model_has_no_feature_names(tmp_path) -> None:
    X, y = _xy()
    est = MiterRegressor(n_estimators=5, n_jobs=1).fit(X, y)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = MiterRegressor.load_model(str(path))
    assert not hasattr(loaded, "feature_names_in_")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(loaded.predict(X), est.predict(X))


def test_dataframe_versus_array_warnings() -> None:
    X, y = _xy()
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    on_df = MiterRegressor(n_estimators=5, n_jobs=1).fit(df, y)
    on_arr = MiterRegressor(n_estimators=5, n_jobs=1).fit(X, y)
    with pytest.warns(UserWarning, match="X does not have valid feature names"):
        on_df.predict(X)
    with pytest.warns(UserWarning, match="X has feature names, but MiterRegressor was fitted without"):
        on_arr.predict(df)
    with warnings.catch_warnings():  # matching input types: silent
        warnings.simplefilter("error")
        on_df.predict(df)
        on_arr.predict(X)


def test_duplicate_column_names_rejected() -> None:
    X, y = _xy()
    with pytest.raises(ValueError, match="unique"):
        MiterRegressor(n_estimators=3, n_jobs=1).fit(pd.DataFrame(X, columns=["a", "a", "b"]), y)


# --- time_limit must be finite and >= 0 (MODEL#2) -----------------------------------------------


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1.0, True])
def test_time_limit_rejects_non_finite_and_negative(value: float) -> None:
    X, y = _xy()
    with pytest.raises(ValueError, match="time_limit"):
        MiterRegressor(n_estimators=3, time_limit=value).fit(X, y)


def test_model_with_time_limit_pickles_and_loads(tmp_path) -> None:
    X, y = _xy()
    est = MiterRegressor(n_estimators=5, time_limit=1e6, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict(X), est.predict(X))
    est.save_model(str(tmp_path / "m.json"))
    assert MiterRegressor.load_model(str(tmp_path / "m.json")).time_limit == 1e6


# --- predict uses the estimator's current n_jobs (MODEL#3) -------------------------------------


class _RecordingPredictor:
    def __init__(self, inner: _core.LignumPredictor, calls: list[int | None]) -> None:
        self._inner = inner
        self._calls = calls

    def predict_raw_f64(self, arr, from_raw=None, n_jobs=None):  # noqa: ANN001
        self._calls.append(n_jobs)
        return self._inner.predict_raw_f64(arr, from_raw, n_jobs)


def test_predict_uses_current_n_jobs(tmp_path, monkeypatch) -> None:
    X, y = _xy()
    est = MiterRegressor(n_estimators=10, n_jobs=1).fit(X, y)
    ref = est.predict(X)
    calls: list[int | None] = []
    orig = est._lignum
    monkeypatch.setattr(est, "_lignum", lambda n_iter: _RecordingPredictor(orig(n_iter), calls))
    est.set_params(n_jobs=3)
    np.testing.assert_array_equal(est.predict(X), ref)
    assert calls == [3]
    # The model keeps the n_jobs it was trained with; a loaded estimator starts from it.
    assert est._model.params.n_jobs == 1
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = MiterRegressor.load_model(str(path)).set_params(n_jobs=2)
    monkeypatch.setattr(loaded, "_lignum", lambda n_iter: _RecordingPredictor(orig(n_iter), calls))
    np.testing.assert_array_equal(loaded.predict(X), ref)
    assert calls == [3, 2]


def test_core_predict_accepts_n_jobs() -> None:
    X, y = _xy()
    model = MiterRegressor(n_estimators=10, n_jobs=1).fit(X, y)._model
    ref = _core.predict_raw_f64(model, X, 0)
    np.testing.assert_array_equal(_core.predict_raw_f64(model, X, 0, 4), ref)
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    np.testing.assert_array_equal(_core.predict_raw_f32(model, X32, 0, n_jobs=4), _core.predict_raw_f32(model, X32, 0))
    lp = _core.LignumPredictor(model)
    np.testing.assert_array_equal(lp.predict_raw_f64(X, n_jobs=4), ref)


# --- the training scores are not kept on the estimator nor pickled (BOOST B2) ----------------


def test_training_scores_not_kept_or_pickled() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5000, 4))
    y = np.digitize(X[:, 0] + 0.3 * rng.normal(size=5000), [-1.0, -0.3, 0.3, 1.0])
    est = MiterClassifier(n_estimators=5, n_jobs=1).fit(X, y)
    assert not hasattr(est, "_train_scores_")
    blob = pickle.dumps(est)
    # 5000 x 5 float64 scores alone would be 200 KB.
    assert len(blob) < 100_000, len(blob)
    np.testing.assert_array_equal(pickle.loads(blob).predict_proba(X), est.predict_proba(X))
    # A pickle of an earlier version (with the scores in its state) loads without them.
    state = est.__getstate__()
    state["_train_scores_"] = np.zeros((5000, 5))
    old = MiterClassifier.__new__(MiterClassifier)
    old.__setstate__(state)
    assert not hasattr(old, "_train_scores_")
    np.testing.assert_array_equal(old.predict_proba(X), est.predict_proba(X))


# --- TabArena adapter: classes after the zero-weight drop; no silent loss of the eval set (B3/B4)


@pytest.fixture()
def miter_model(monkeypatch):
    """miter.tabarena.MiterModel with minimal AutoGluon stubs (AutoGluon is not a test dependency)."""
    stubs = {
        "autogluon": {},
        "autogluon.common": {},
        "autogluon.common.features": {},
        "autogluon.common.features.types": dict(R_CATEGORY="category", R_FLOAT="float", R_INT="int", R_OBJECT="object"),
        "autogluon.core": {},
        "autogluon.core.constants": dict(BINARY="binary", MULTICLASS="multiclass", REGRESSION="regression"),
        "autogluon.core.models": dict(AbstractModel=object),
    }
    for name, attrs in stubs.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "miter.tabarena", raising=False)
    from miter.tabarena import MiterModel

    def make(num_classes: int) -> object:
        mm = MiterModel()
        mm.problem_type = "multiclass"
        mm.random_seed = 0
        mm.num_classes = num_classes
        mm.params_trained = {}
        mm._get_model_params = lambda: {"n_estimators": 20, "early_stopping_rounds": 5}
        mm.preprocess = lambda X, **kw: X
        return mm

    yield make
    sys.modules.pop("miter.tabarena", None)


def _mc_data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    return X, np.digitize(X["a"].to_numpy(), [-0.6, 0.0, 0.6])  # 4 classes


def test_tabarena_classes_after_zero_weight_drop(miter_model) -> None:
    X, y = _mc_data(400, 0)
    Xv, yv = _mc_data(100, 1)
    w = np.ones(len(y))
    w[y == 2] = 0.0  # class 2 only in rows of weight 0: not a class of the model
    mm = miter_model(4)
    mm._fit(X, y, X_val=Xv, y_val=yv, sample_weight=w)
    np.testing.assert_array_equal(mm.model.classes_, [0, 1, 3])
    np.testing.assert_array_equal(mm._present_classes, [0, 1, 3])
    proba = mm._predict_proba(Xv)
    assert proba.shape == (100, 4)
    np.testing.assert_array_equal(proba[:, 2], 0.0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_tabarena_all_classes_present_unchanged(miter_model) -> None:
    X, y = _mc_data(400, 0)
    Xv, yv = _mc_data(100, 1)
    mm = miter_model(4)
    mm._fit(X, y, X_val=Xv, y_val=yv)
    assert mm._present_classes is None
    from miter import MiterClassifier

    ref = MiterClassifier(n_estimators=20, early_stopping_rounds=5, n_jobs=1, random_state=0)
    ref.fit(X, y, eval_set=[(Xv, yv)])
    np.testing.assert_array_equal(mm._predict_proba(Xv), ref.predict_proba(Xv))


def test_tabarena_warns_when_no_validation_row_is_usable(miter_model) -> None:
    X, y = _mc_data(400, 0)
    keep = y < 3  # classes 0..2 in training
    Xv, yv = _mc_data(100, 1)
    only3 = yv == 3  # validation rows only of class 3
    mm = miter_model(4)
    with pytest.warns(UserWarning, match="without early stopping"):
        mm._fit(X[keep], y[keep], X_val=Xv[only3], y_val=yv[only3])
    assert mm.model.val_loss_ == []


# --- Model.init_scores (ORACLE#1) ---------------------------------------------------------------


def test_model_init_scores_property() -> None:
    X, z = _xy()
    y = np.digitize(z, [-0.5, 0.5])
    model = MiterClassifier(n_estimators=3, n_jobs=1).fit(X, y)._model
    scores = model.init_scores
    np.testing.assert_array_equal(scores, json.loads(_core.model_to_json(model))["init_scores"])
    scores[0] = 123.0  # a copy: the model is not changed
    assert model.init_scores[0] != 123.0
    reg = MiterRegressor(n_estimators=3, n_jobs=1).fit(X, z)._model
    assert reg.init_scores.shape == (0,)


# --- parameter validation (ORACLE#2, MODEL#5, OBLIQUE#3, META#1) --------------------------------


@pytest.mark.parametrize(
    "params",
    [
        {"max_depth": 0},
        {"max_depth": -5},
        {"max_depth": 0, "grow_policy": "leafwise"},
        {"n_estimators": True},
        {"n_estimators": 2.7},
        {"n_estimators": "10"},
        {"num_leaves": 2**40, "grow_policy": "leafwise"},
        {"min_data_in_leaf": 1.5},
        {"max_bin": True},
        {"n_jobs": 1.5},
        {"extra_trees": "False"},
        {"extra_trees": 1},
        {"random_state": 2**64},
        {"random_state": -1},
        {"oblique_sample_rows": 1},
        {"oblique_sample_rows": 63},
        {"oblique_sample_rows": 64.5},
        {"k_proj": "2"},
    ],
)
def test_invalid_parameters_raise_value_error(params: dict) -> None:
    X, y = _xy(60)
    with pytest.raises(ValueError, match=next(iter(params))):
        MiterRegressor(**params).fit(X, y)


def test_valid_parameter_forms_unchanged() -> None:
    X, y = _xy()
    ref = MiterRegressor(n_estimators=5, n_jobs=1).fit(X, y).predict(X)
    # Integral floats and numpy scalars are accepted as before and give the same model.
    alt = MiterRegressor(n_estimators=5.0, n_jobs=np.int64(1), extra_trees=np.bool_(False), random_state=np.uint64(0))
    np.testing.assert_array_equal(alt.fit(X, y).predict(X), ref)
    for osr in (0, 64, 2**63 // 2**33):
        MiterRegressor(n_estimators=2, oblique_sample_rows=osr, n_jobs=1).fit(X, y)
    MiterRegressor(n_estimators=2, random_state=2**64 - 1, n_jobs=1).fit(X, y)


def test_honest_min_depth_none_is_auto() -> None:
    # None means "auto" (the default), not "off" (documented; unlike early_stopping_rounds).
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + 0.5 * rng.normal(size=300) > 0).astype(int)
    a = MiterClassifier(n_estimators=10, n_jobs=1, honest_min_depth=None).fit(X, y)
    b = MiterClassifier(n_estimators=10, n_jobs=1, honest_min_depth="auto").fit(X, y)
    c = MiterClassifier(n_estimators=10, n_jobs=1, honest_min_depth="off").fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert not np.array_equal(a.predict_proba(X), c.predict_proba(X))


@pytest.mark.parametrize("value", ["1.5", "0.001"])
def test_lignum_budget_env_accepts_fractional_mb(monkeypatch, value: str) -> None:
    X, y = _xy()
    est = MiterRegressor(n_estimators=20, n_jobs=1).fit(X, y)
    ref = est.predict(X)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", value)  # "0.001": built in parts, same result
    np.testing.assert_array_equal(est.predict(X), ref)


def test_lignum_budget_env_invalid(monkeypatch) -> None:
    X, y = _xy()
    est = MiterRegressor(n_estimators=5, n_jobs=1).fit(X, y)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "lots")
    with pytest.raises(ValueError, match="MITER_LIGNUM_MAX_MB"):
        est.predict(X)


def test_tabarena_fits_with_num_cpus_and_predicts_with_all_cores(miter_model) -> None:
    X, y = _mc_data(300, 0)
    mm = miter_model(4)
    mm._fit(X, y, num_cpus=1)
    assert mm.model._model.params.n_jobs == 1  # the fit used AutoGluon's num_cpus
    assert mm.model.n_jobs == -1  # predict uses all cores
    ref = mm.model.predict_proba(X)
    mm.model.set_params(n_jobs=1)
    np.testing.assert_array_equal(mm.model.predict_proba(X), ref)


# --- lambda_l2 = 0 with min_sum_hessian_in_leaf = 0: a zero-hessian side is empty (SPLIT#1) ----


def _honest_unregularized_levels(seed: int, **kw: object) -> list[float]:
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 10, size=(60, 3)).astype(float)
    y = (X[:, 0] + X[:, 1] + 2 * rng.normal(size=60) > 9).astype(int)
    params = dict(n_estimators=1, max_depth=6, m_mult=0, learning_rate=1.0, early_stopping_rounds=None,
                  lambda_l2=0.0, min_sum_hessian_in_leaf=0.0, honest_min_depth=8, n_jobs=1,
                  max_ctr_complexity=0, efb=False, random_state=0)
    params.update(kw)
    m = MiterClassifier(**params).fit(X, y)
    return [lv["split_gain"] for lv in json.loads(_core.model_to_json(m._model))["trees"][0]["levels"]]


def test_zero_hessian_side_is_empty_without_regularization() -> None:
    # Honest-B rows have g = h = 0: a side holding only them gave 0/0 = NaN and dropped the whole
    # level candidate, so a worse split won (seed 0, level 3: gain 0.976 instead of 3.333).
    gains = _honest_unregularized_levels(0)
    assert np.all(np.isfinite(gains))
    assert gains[3] == pytest.approx(3.3333, abs=1e-3)
    gains = _honest_unregularized_levels(2)
    assert gains[2] == pytest.approx(3.7743, abs=1e-3)


def test_zero_hessian_rule_leaves_regularized_fits_alone() -> None:
    # With lambda_l2 > 0 or a hessian floor the rule does not apply: the values of main 0c0bab6.
    np.testing.assert_allclose(
        _honest_unregularized_levels(0, lambda_l2=1e-3)[:3], [13.191718486315699, 4.863471447213236, 2.7996408878964356], rtol=1e-12
    )
    np.testing.assert_allclose(
        _honest_unregularized_levels(0, min_sum_hessian_in_leaf=1e-3),
        [13.195511445680182, 4.873775415061316, 2.8049727779522953, 3.333333301223087, 3.0303030011118977, 2.020202000741265],
        rtol=1e-12,
    )


def test_tabarena_default_resources_use_physical_cores(miter_model, monkeypatch) -> None:
    # Audit PIPE#11: (1, 0) made miter fit single-threaded where AutoGluon's GBDTs use every
    # physical core by default.
    import os

    mm = miter_model(4)
    assert mm._get_default_resources() == (max(1, os.cpu_count() or 1), 0)  # no ResourceManager
    calls = []

    class _RM:
        @staticmethod
        def get_cpu_count(only_physical_cores: bool = False) -> int:
            calls.append(only_physical_cores)
            return 6

    mod = types.ModuleType("autogluon.common.utils.resource_utils")
    mod.ResourceManager = _RM
    monkeypatch.setitem(sys.modules, "autogluon.common.utils", types.ModuleType("autogluon.common.utils"))
    monkeypatch.setitem(sys.modules, "autogluon.common.utils.resource_utils", mod)
    assert mm._get_default_resources() == (6, 0)
    assert calls == [True]
    assert type(mm).default_resources_physical_cores_only is True
