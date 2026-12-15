"""Regression tests for the second round of 2026-12-05 audit fixes (models of ordinary data do not change)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from miter import MiterRegressor, _core
from miter.data import Dataset, _prepare_numeric_1d

# --- extreme magnitudes: span overflow (BUGS B2, DATA#7) ---------------------------------------


@pytest.mark.parametrize("mode", ["linear", "quantile", "auto"])
@pytest.mark.parametrize("magnitude", [1e-305, 1e-310, 1e300])
def test_extreme_magnitude_column_keeps_its_signal(mode: str, magnitude: float) -> None:
    # A column whose span is below kQ16MaxCode / DBL_MAX (scale overflow) or above DBL_MAX
    # (span overflow) was treated as constant and lost its signal.
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    X = np.c_[x * magnitude, rng.normal(size=400)]
    y = np.sign(x) + 0.1 * rng.normal(size=400)
    est = MiterRegressor(n_estimators=30, n_jobs=1, early_stopping_rounds=None, quantizer=mode)
    train = np.asarray(est._fit_impl(X, y).final_train_scores())
    pred = est.predict(X)
    assert np.mean(np.abs(pred - y)) < 0.3
    # lignum (est.predict), miter's own evaluator and the training scores agree bitwise.
    np.testing.assert_array_equal(pred, train)
    np.testing.assert_array_equal(pred, np.asarray(_core.predict_raw_f64(est._model, X)))


def test_extreme_magnitude_model_round_trips(tmp_path) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    X = np.c_[x * 1e-306, x * 1e306, rng.normal(size=300)]
    y = x + 0.1 * rng.normal(size=300)
    est = MiterRegressor(n_estimators=20, n_jobs=1, early_stopping_rounds=None).fit(X, y)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    np.testing.assert_array_equal(MiterRegressor.load_model(str(path)).predict(X), est.predict(X))


def test_huge_span_column_is_not_constant() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(size=1000)
    x[:20] = 1.7e308
    x[20:40] = -1.7e308
    for mode in ("linear", "quantile"):
        codes = Dataset(x[:, None], quantizer_mode=mode).unsigned_codes()[:, 0]
        assert len(np.unique(codes)) >= 3
    two = np.array([-1.7e308, 1.7e308] * 50)[:, None]
    assert len(np.unique(Dataset(two).unsigned_codes())) == 2
    tiny = np.array([1e-320, 2e-320] * 50)[:, None]
    assert len(np.unique(Dataset(tiny).unsigned_codes())) == 2


# --- non-numeric columns: a clear error (BUGS B6); datetime and nullable dtypes ---------------


def _frame(extra, n: int = 120):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"num": rng.normal(size=n)})
    df["extra"] = extra
    return df, df["num"].to_numpy() + 0.1 * rng.normal(size=n)


@pytest.mark.parametrize("dtype", [object, "string"])
def test_string_column_error_names_the_column_and_the_fix(dtype) -> None:
    df, y = _frame(pd.Series(["a", "b", "c"] * 40, dtype=dtype))
    with pytest.raises(ValueError, match=r"Column 'extra' \(dtype .*categorical_feature=\['extra'\].*astype\('category'\)"):
        MiterRegressor(n_estimators=3, n_jobs=1).fit(df, y, categorical_feature="auto")
    # The suggested fix works (and "infer", the default since 2026-12-13, reads the column as one).
    MiterRegressor(n_estimators=3, n_jobs=1).fit(df, y).predict(df)
    MiterRegressor(n_estimators=3, n_jobs=1).fit(df, y, categorical_feature=["extra"]).predict(df)
    df2 = df.copy()
    df2["extra"] = df2["extra"].astype("category")
    est = MiterRegressor(n_estimators=3, n_jobs=1).fit(df2, y)
    # At predict time too, when a numeric column arrives as strings.
    num_fit = MiterRegressor(n_estimators=3, n_jobs=1).fit(df.assign(extra=1.0), y)
    with pytest.raises(ValueError, match="Column 'extra'"):
        num_fit.predict(df)
    assert est.predict(df2).shape == (len(df2),)


def test_string_column_error_for_arrays_gives_the_index() -> None:
    rng = np.random.default_rng(0)
    X = np.c_[rng.normal(size=60), rng.choice(["a", "b"], 60)].astype(object)
    with pytest.raises(ValueError, match=r"Column 'f1' .*categorical_feature=\[1\]"):
        MiterRegressor(n_estimators=3, n_jobs=1).fit(X, rng.normal(size=60), categorical_feature="auto")
    MiterRegressor(n_estimators=3, n_jobs=1).fit(X, rng.normal(size=60), categorical_feature=[1])


def test_period_column_error() -> None:
    df, y = _frame(pd.Series(pd.period_range("2020-01", periods=120, freq="M")))
    with pytest.raises(TypeError, match="Column 'extra' .*period.*float\\(\\) argument must be"):
        MiterRegressor(n_estimators=3, n_jobs=1).fit(df, y)


def test_datetime_columns_are_nanoseconds_with_nat_as_missing() -> None:
    s = pd.Series(pd.to_datetime(["2020-01-01", None, "2020-01-02"]))
    out = _prepare_numeric_1d(s, is_pandas=True)
    assert out[0] == 1577836800e9 and np.isnan(out[1])  # NaT was -9.2e18 (int64 min)
    # The unit does not matter, and tz-aware columns are UTC.
    secs = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"]).astype("datetime64[s]"))
    np.testing.assert_array_equal(_prepare_numeric_1d(secs, is_pandas=True), [1577836800e9, 1577923200e9])
    tz = pd.Series(pd.to_datetime(["2020-01-01 01:00"]).tz_localize("Europe/Warsaw"))
    np.testing.assert_array_equal(_prepare_numeric_1d(tz, is_pandas=True), [1577836800e9])
    td = pd.Series(pd.to_timedelta([1, None], unit="s"))
    out = _prepare_numeric_1d(td, is_pandas=True)
    assert out[0] == 1e9 and np.isnan(out[1])
    arr = np.array(["2020-01-01", "NaT"], dtype="datetime64[D]")
    out = _prepare_numeric_1d(arr, is_pandas=False)
    assert out[0] == 1577836800e9 and np.isnan(out[1])


def test_datetime_fit_and_predict_agree_across_units() -> None:
    n = 200
    rng = np.random.default_rng(0)
    days = pd.Series(pd.date_range("2020-01-01", periods=n, freq="D"))
    y = (np.arange(n) > 100).astype(float) + 0.05 * rng.normal(size=n)
    df = pd.DataFrame({"num": rng.normal(size=n), "when": days})
    est = MiterRegressor(n_estimators=20, n_jobs=1, early_stopping_rounds=None).fit(df, y)
    p_ns = est.predict(df)
    p_s = est.predict(df.assign(when=days.astype("datetime64[s]")))
    np.testing.assert_array_equal(p_ns, p_s)
    assert np.mean(np.abs(p_ns - y)) < 0.2
    with_nat = df.copy()
    with_nat.loc[0, "when"] = pd.NaT
    assert np.isfinite(est.predict(with_nat)).all()


def test_nullable_dtypes_are_numeric_with_na_missing() -> None:
    n = 120
    rng = np.random.default_rng(0)
    base = rng.integers(0, 5, n)
    y = base + 0.1 * rng.normal(size=n)
    as_float = pd.DataFrame({"a": np.where(np.arange(n) % 7 == 0, np.nan, base.astype(float))})
    as_int64 = pd.DataFrame({"a": pd.array([None if i % 7 == 0 else int(v) for i, v in enumerate(base)], dtype="Int64")})
    a = MiterRegressor(n_estimators=10, n_jobs=1, early_stopping_rounds=None).fit(as_float, y)
    b = MiterRegressor(n_estimators=10, n_jobs=1, early_stopping_rounds=None).fit(as_int64, y)
    np.testing.assert_array_equal(a.predict(as_float), b.predict(as_int64))
    boolean = pd.DataFrame({"a": pd.array([None if i % 5 == 0 else bool(v % 2) for i, v in enumerate(base)], dtype="boolean")})
    MiterRegressor(n_estimators=3, n_jobs=1).fit(boolean, y).predict(boolean)


# --- early_stopping_rounds without eval_set warns (UX review, owner-approved) -----------------


def test_early_stopping_without_eval_set_warns() -> None:
    import warnings

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = X[:, 0]
    with pytest.warns(UserWarning, match=r"early_stopping_rounds=50 has no effect without an eval_set"):
        MiterRegressor(n_estimators=3, n_jobs=1).fit(X, y)
    with pytest.warns(UserWarning, match=r"early_stopping_rounds='adaptive' has no effect"):
        MiterRegressor(n_estimators=3, n_jobs=1, early_stopping_rounds="adaptive").fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MiterRegressor(n_estimators=3, n_jobs=1, early_stopping_rounds=None).fit(X, y)
        MiterRegressor(n_estimators=3, n_jobs=1, early_stopping_rounds=0).fit(X, y)
        MiterRegressor(n_estimators=3, n_jobs=1).fit(X[:60], y[:60], eval_set=[(X[60:], y[60:])])


# --- load_model gives back the parameters the user set (MODEL#4) ------------------------------


@pytest.mark.parametrize(
    ("kw", "stored"),
    [
        ({}, False),
        ({"honest_min_depth": "off"}, True),
        ({"honest_min_depth": 3}, True),
        ({"honest_min_depth": 2}, False),
        ({"early_stopping_rounds": "adaptive"}, True),
        ({"min_data_in_leaf": 1, "lambda_l2": 3.0, "m_mult": 4}, True),
        ({"min_data_in_leaf": 5, "lambda_l2": None}, False),
        ({"grow_policy": "leafwise", "lambda_l2": 1.0}, True),
        ({"grow_policy": "leafwise"}, False),
        ({"time_limit": 100.0}, False),
        ({"max_ctr_complexity": "auto", "quantizer": "auto_dataset", "multiclass_trees": "per_class"}, False),
        ({"bagging_fraction": 0.7, "feature_fraction": 0.8, "extra_trees": True, "n_jobs": 2}, False),
    ],
)
@pytest.mark.parametrize("n_rows", [300, 1500])
def test_load_model_gives_back_the_estimator_params(tmp_path, kw, stored: bool, n_rows: int) -> None:
    from miter import MiterClassifier
    from sklearn.base import clone

    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_rows, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=n_rows) > 0).astype(int)
    params = dict(n_estimators=4, n_jobs=1, early_stopping_rounds=None)
    params.update(kw)
    est = MiterClassifier(**params).fit(X[:-100], y[:-100], eval_set=[(X[-100:], y[-100:])])
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = MiterClassifier.load_model(str(path))
    assert loaded.get_params() == est.get_params()
    np.testing.assert_array_equal(loaded.predict_proba(X), est.predict_proba(X))
    refit = clone(loaded).fit(X[:-100], y[:-100], eval_set=[(X[-100:], y[-100:])])
    np.testing.assert_array_equal(refit.predict_proba(X), est.predict_proba(X))
    # Only settings the core parameters cannot give back are written.
    text = path.read_text()
    assert ("estimator_params" in text) == stored


def test_estimator_params_from_a_newer_file_are_filtered(tmp_path) -> None:
    import json

    X = np.random.default_rng(0).normal(size=(100, 2))
    est = MiterRegressor(n_estimators=3, n_jobs=1, early_stopping_rounds=None).fit(X, X[:, 0])
    path = tmp_path / "m.json"
    est.save_model(str(path))
    doc = json.loads(path.read_text())
    doc["estimator_params"] = json.dumps({"lambda_l2": 7.0, "a_future_param": 1})
    path.write_text(json.dumps(doc))
    loaded = MiterRegressor.load_model(str(path))
    assert loaded.get_params()["lambda_l2"] == 7.0


def test_record_train_loss_is_not_stored(tmp_path) -> None:
    X = np.random.default_rng(0).normal(size=(100, 2))
    est = MiterRegressor(n_estimators=3, n_jobs=1, early_stopping_rounds=None, record_train_loss=True)
    est.fit(X, X[:, 0])
    est.save_model(str(tmp_path / "m.json"))
    assert "estimator_params" not in (tmp_path / "m.json").read_text()
    assert MiterRegressor.load_model(str(tmp_path / "m.json")).get_params()["record_train_loss"] is False


def test_negative_n_jobs_give_the_same_model() -> None:
    # n_jobs=-2 is all cores but one (audit BOOST B7); the model does not depend on it.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4))
    y = X[:, 0] + 0.1 * rng.normal(size=3000)
    ref = MiterRegressor(n_estimators=10, n_jobs=1, early_stopping_rounds=None).fit(X, y).predict(X)
    for nj in (-2, -1000, 0):
        est = MiterRegressor(n_estimators=10, n_jobs=nj, early_stopping_rounds=None).fit(X, y)
        np.testing.assert_array_equal(est.predict(X), ref)


def test_public_api_has_docstrings() -> None:
    # UX review item 6: help() on the estimators said almost nothing.
    from miter import MiterClassifier

    for cls in (MiterRegressor, MiterClassifier):
        assert "Parameters guide" in cls.__doc__ and "best_iteration_" in cls.__doc__
        for name in ("fit", "predict", "save_model", "load_model"):
            doc = getattr(cls, name).__doc__
            assert doc and len(doc) > 80, (cls.__name__, name)
        assert "eval_set" in cls.fit.__doc__ and "categorical_feature" in cls.fit.__doc__
    assert "classes_" in MiterClassifier.__doc__ and "classes_" in MiterClassifier.load_model.__doc__
    assert MiterClassifier.predict_proba.__doc__
