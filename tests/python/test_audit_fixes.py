"""Regression tests for security, correctness, and pandas 3 audit fixes."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
from miter import Dataset, MiterClassifier, MiterRegressor, _core


def test_json_parser_rejects_deep_nesting() -> None:
    deep = "[" * 200 + "]" * 200
    with pytest.raises(RuntimeError, match="depth"):
        _core.model_from_json(deep)


def test_json_utf8_unicode_and_surrogate_roundtrip() -> None:
    rng = np.random.default_rng(0)
    n = 120
    cats = np.where(rng.random(n) < 0.5, "Łódź_🔥", "Gdańsk_αβ")
    df = pd.DataFrame({"city": pd.Categorical(cats), "x": rng.normal(size=n)})
    y = (cats == "Łódź_🔥").astype(float) + 0.1 * df["x"].to_numpy()
    est = MiterRegressor(n_estimators=10, n_jobs=1).fit(df, y)
    raw_json = _core.model_to_json(est._model)
    # Re-encode with ensure_ascii=True so non-ASCII and emoji become \uXXXX / surrogate pairs.
    ascii_json = json.dumps(json.loads(raw_json), ensure_ascii=True)
    loaded = _core.model_from_json(ascii_json)
    assert json.loads(_core.model_to_json(loaded))["cat_features"][0] == json.loads(raw_json)[
        "cat_features"
    ][0]
    est2 = MiterRegressor._from_core_model(loaded)
    np.testing.assert_array_equal(est.predict(df), est2.predict(df))


def test_json_rejects_excess_categories_and_constant_axis_split() -> None:
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"c": pd.Categorical(["a", "b"] * 60), "x": np.ones(120)})
    y = rng.normal(size=120)
    est = MiterRegressor(n_estimators=2, n_jobs=1).fit(df, y)
    data = json.loads(_core.model_to_json(est._model))

    bad_cats = json.loads(json.dumps(data))
    bad_cats["cat_features"][0] = [f"c{i}" for i in range(254)]
    with pytest.raises(RuntimeError, match="253"):
        _core.model_from_json(json.dumps(bad_cats))

    bad_const = json.loads(json.dumps(data))
    bad_const["trees"] = [
        {
            "n_leaves": 2,
            "nodes": [
                {
                    "kind": "axis",
                    "left_child": 1,
                    "right_child": 2,
                    "feature": 1,
                    "threshold_u16": 100,
                    "nan_go_left": True,
                    "split_gain": 1.0,
                },
                {"kind": "leaf", "leaf_value": 0.1},
                {"kind": "leaf", "leaf_value": -0.1},
            ],
        }
    ]
    with pytest.raises(RuntimeError, match="constant"):
        _core.model_from_json(json.dumps(bad_const))


def test_json_preserves_uint64_random_state_above_2_53() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 2))
    y = X[:, 0]
    big_seed = (1 << 55) + 123456789
    est = MiterRegressor(n_estimators=2, random_state=big_seed, n_jobs=1).fit(X, y)
    loaded = _core.model_from_json(_core.model_to_json(est._model))
    assert loaded.params.random_state == big_seed


def test_auto_dataset_kurtosis_handles_extreme_1e80_values() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    X[0, 0] = 1e80
    X[1, 0] = -1e80
    y = rng.normal(size=200)
    est = MiterRegressor(n_estimators=5, quantizer="auto_dataset", n_jobs=1).fit(X, y)
    preds = est.predict(X)
    assert np.all(np.isfinite(preds))


def test_target_float32_overflow_and_classifier_inf_rejected() -> None:
    X = np.arange(40, dtype=np.float64).reshape(20, 2)
    y_huge = np.full(20, 1e40)
    with pytest.raises(ValueError, match="float32-safe"):
        MiterRegressor(n_estimators=2, n_jobs=1).fit(X, y_huge)

    y_inf = np.array([0.0, 1.0] * 9 + [np.inf, 0.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        MiterClassifier(n_estimators=2, n_jobs=1).fit(X, y_inf)


def test_negative_random_state_and_num_iteration_and_bool_cat_rejected() -> None:
    X = np.arange(40, dtype=np.float64).reshape(20, 2)
    y = np.arange(20, dtype=np.float64)
    with pytest.raises(ValueError, match="random_state"):
        MiterRegressor(n_estimators=2, random_state=-1).fit(X, y)
    with pytest.raises(TypeError, match="Invalid categorical"):
        Dataset(X, categorical_feature=[True])
    est = MiterRegressor(n_estimators=3, n_jobs=1).fit(X, y)
    with pytest.raises(ValueError, match="num_iteration"):
        est.predict(X, num_iteration=-1)


def test_eval_set_without_early_stopping_does_not_truncate() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] + rng.normal(scale=2.0, size=300)
    est = MiterRegressor(
        n_estimators=30,
        learning_rate=0.5,
        early_stopping_rounds=None,
        n_jobs=1,
    ).fit(X[:200], y[:200], eval_set=[(X[200:], y[200:])])
    assert est.best_iteration_ == 30
    assert len(json.loads(_core.model_to_json(est._model))["trees"]) == 30
    assert len(est.val_loss_) == 30


def test_pandas_nullable_and_mixed_dtype_dataframe_predict_matches_numpy() -> None:
    rng = np.random.default_rng(7)
    n = 200
    f64 = rng.normal(size=n)
    f32 = rng.normal(size=n).astype(np.float32)
    i64 = rng.integers(0, 10, size=n)
    nullable_i = pd.array([int(v) if idx % 7 != 0 else pd.NA for idx, v in enumerate(i64)], dtype="Int64")
    nullable_f = pd.array([float(v) if idx % 5 != 0 else pd.NA for idx, v in enumerate(f64)], dtype="Float64")
    df = pd.DataFrame({"a": f64, "b": f32, "c": i64, "d": nullable_i, "e": nullable_f})
    X_np = np.column_stack(
        [
            f64,
            f32.astype(np.float64),
            i64.astype(np.float64),
            nullable_i.to_numpy(dtype=np.float64, na_value=np.nan),
            nullable_f.to_numpy(dtype=np.float64, na_value=np.nan),
        ]
    )
    y = np.nan_to_num(X_np[:, 0]) + 0.5 * np.nan_to_num(X_np[:, 3])
    est_df = MiterRegressor(n_estimators=20, n_jobs=2, random_state=0).fit(df, y)
    est_np = MiterRegressor(n_estimators=20, n_jobs=2, random_state=0).fit(X_np, y)
    assert hasattr(est_df, "feature_names_in_")
    assert not hasattr(est_np, "feature_names_in_")
    np.testing.assert_allclose(est_df.predict(df), est_np.predict(X_np), rtol=1e-12, atol=1e-12)


def test_duplicate_canonical_categories_deduplicated() -> None:
    df = pd.DataFrame({"c": [1, 1.0, "1", 2, 2.0, "2"] * 30, "x": np.linspace(0, 1, 180)})
    ds = Dataset(df, categorical_feature=["c"], min_data_per_group=1)
    assert ds.cat_categories(0) == ["1", "2"]


def test_bagging_with_ctr_runs_deterministically() -> None:
    rng = np.random.default_rng(8)
    n = 600
    c1 = rng.integers(0, 30, size=n).astype(str)
    c2 = rng.integers(0, 20, size=n).astype(str)
    df = pd.DataFrame({"c1": pd.Categorical(c1), "c2": pd.Categorical(c2), "x": rng.normal(size=n)})
    y = ((c1.astype(int) % 3 == 0) ^ (c2.astype(int) % 2 == 0)).astype(int)
    m1 = MiterClassifier(
        n_estimators=15,
        bagging_fraction=0.7,
        max_ctr_complexity=2,
        n_jobs=1,
        random_state=42,
    ).fit(df, y)
    m2 = MiterClassifier(
        n_estimators=15,
        bagging_fraction=0.7,
        max_ctr_complexity=2,
        n_jobs=4,
        random_state=42,
    ).fit(df, y)
    np.testing.assert_array_equal(m1.predict_proba(df), m2.predict_proba(df))


def test_tabarena_prep_converts_pandas_string_dtype() -> None:
    # Stub minimal autogluon modules so tabarena.py imports without autogluon installed.
    saved = {}
    stub_names = [
        "autogluon",
        "autogluon.common",
        "autogluon.common.features",
        "autogluon.common.features.types",
        "autogluon.core",
        "autogluon.core.constants",
        "autogluon.core.models",
    ]
    try:
        for name in stub_names:
            saved[name] = sys.modules.get(name)
            sys.modules[name] = types.ModuleType(name)
        types_mod = sys.modules["autogluon.common.features.types"]
        types_mod.R_CATEGORY = "category"  # type: ignore[attr-defined]
        types_mod.R_FLOAT = "float"  # type: ignore[attr-defined]
        types_mod.R_INT = "int"  # type: ignore[attr-defined]
        types_mod.R_OBJECT = "object"  # type: ignore[attr-defined]
        const_mod = sys.modules["autogluon.core.constants"]
        const_mod.BINARY = "binary"  # type: ignore[attr-defined]
        const_mod.MULTICLASS = "multiclass"  # type: ignore[attr-defined]
        const_mod.REGRESSION = "regression"  # type: ignore[attr-defined]
        models_mod = sys.modules["autogluon.core.models"]
        models_mod.AbstractModel = object  # type: ignore[attr-defined]

        sys.modules.pop("miter.tabarena", None)
        from miter.tabarena import _FORWARDED, MiterModel

        assert "early_stopping_rate" in _FORWARDED
        assert "early_stopping_offset" in _FORWARDED
        df = pd.DataFrame(
            {
                "s": pd.Series(["a", "b", "a"], dtype="string"),
                "o": pd.Series(["x", "y", "x"], dtype="object"),
                "n": [1.0, 2.0, 3.0],
            }
        )
        prepped = MiterModel._prep(df)
        assert isinstance(prepped["s"].dtype, pd.CategoricalDtype)
        assert isinstance(prepped["o"].dtype, pd.CategoricalDtype)
        assert prepped["n"].dtype == np.float64
        # The adapter's estimators keep no lignum predictor between calls (bagged children).
        mm = MiterModel()
        mm.problem_type = "binary"
        mm.random_seed = 0
        est = mm._estimator({}, has_val=False, time_limit=None, n_jobs=1, n_train=100)
        assert est._cache_predictor is False
        X = np.random.default_rng(0).normal(size=(200, 3))
        est.set_params(n_estimators=5).fit(X, (X[:, 0] > 0).astype(int))
        est.predict_proba(X)
        assert not est._lignum_cache
    finally:
        sys.modules.pop("miter.tabarena", None)
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
