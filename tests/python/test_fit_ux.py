"""Fit UX: validation_fraction (early stopping without an eval_set, e.g. inside scikit-learn's
Pipeline / cross_val_score / GridSearchCV) and categorical_feature="infer" (text columns)."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor, _core
from miter.booster import _validation_split
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _reg(n: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = X[:, 0] + 0.5 * rng.normal(size=n)  # noisy: the validation loss turns early
    return X, y


def _clf(n: int = 500, seed: int = 0, k: int = 2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    z = X[:, 0] + rng.normal(size=n)
    y = np.digitize(z, np.quantile(z, np.linspace(0, 1, k + 1)[1:-1]))
    return X, np.array(["a", "b", "c", "d"])[y]


_FAST = dict(learning_rate=0.3, n_jobs=1)


# --- the split ---------------------------------------------------------------------------------


def test_split_regression_size_order_and_seed():
    tr, va = _validation_split(100, 0.2, 7, None)
    assert len(va) == 20 and len(tr) == 80
    assert np.all(np.diff(tr) > 0) and np.all(np.diff(va) > 0)  # original row order
    assert not set(tr) & set(va) and len(set(tr) | set(va)) == 100
    tr2, va2 = _validation_split(100, 0.2, 7, None)
    np.testing.assert_array_equal(va, va2)
    assert not np.array_equal(va, _validation_split(100, 0.2, 8, None)[1])
    assert len(_validation_split(100, 13, 7, None)[1]) == 13  # an int is a number of rows


def test_split_is_stratified_and_keeps_a_training_row_per_class():
    y = np.array([0.0] * 90 + [1.0] * 9 + [2.0] * 1)
    tr, va = _validation_split(len(y), 0.2, 0, y)
    assert len(va) == 20  # largest remainder: 18 + 1.8 + 0.2 rows -> 18 + 2 + 0
    counts = {c: int((y[va] == c).sum()) for c in (0.0, 1.0, 2.0)}
    assert counts[0.0] == 18 and counts[1.0] == 2 and counts[2.0] == 0  # the single row stays in training
    assert set(np.unique(y[tr])) == {0.0, 1.0, 2.0}


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5, 0, -3, True, "0.1", float("nan")])
def test_bad_validation_fraction_raises(bad):
    X, y = _reg(100)
    with pytest.raises(ValueError, match="validation_fraction"):
        MiterRegressor(n_estimators=5, validation_fraction=bad, n_jobs=1).fit(X, y)


def test_too_few_rows_raise():
    X, y = _reg(10)
    with pytest.raises(ValueError, match="validation rows out of 10"):
        MiterRegressor(n_estimators=5, validation_fraction=10, n_jobs=1).fit(X, y)
    with pytest.raises(ValueError, match="no validation row"):
        MiterClassifier(n_estimators=5, validation_fraction=0.3, n_jobs=1).fit(X[:2], ["a", "b"])


# --- early stopping on the held-out rows ---------------------------------------------------------


def test_validation_fraction_stops_early_without_warning():
    X, y = _reg()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est = MiterRegressor(n_estimators=3000, validation_fraction=0.2, **_FAST).fit(X, y)
    assert est.n_validation_rows_ == 100
    assert est.best_iteration_ < 3000
    assert est.best_iteration_ == int(np.argmin(est.val_loss_)) + 1
    assert len(est.val_loss_) <= est.best_iteration_ + 50


def test_validation_fraction_equals_an_explicit_eval_set_of_the_same_rows():
    X, y = _reg()
    w = np.random.default_rng(1).uniform(0.5, 2.0, size=len(y))
    tr, va = _validation_split(len(y), 0.2, 5, None)
    auto = MiterRegressor(validation_fraction=0.2, random_state=5, **_FAST).fit(X, y, sample_weight=w)
    manual = MiterRegressor(random_state=5, **_FAST)
    # The core's own call with the held-out weights: same model bit for bit.
    from miter.data import Dataset

    ds = Dataset(X[tr], max_bin=255, min_data_per_group=1, n_jobs=1)
    params = manual._build_params()
    res = _core.fit_booster(
        ds._inner, _core.Objective.Regression, y[tr], w[tr], ds.transform(X[va])._inner, y[va], w[va], params
    )
    res.model.estimator_params = auto._model.estimator_params  # {"validation_fraction": 0.2}
    assert _core.model_to_json(res.model) == _core.model_to_json(auto._model)
    # Unweighted: the same as passing the held-out rows as eval_set.
    auto = MiterRegressor(validation_fraction=0.2, random_state=5, **_FAST).fit(X, y)
    manual.fit(X[tr], y[tr], eval_set=[(X[va], y[va])])
    np.testing.assert_array_equal(auto.predict(X), manual.predict(X))
    assert auto.best_iteration_ == manual.best_iteration_


def test_classifier_split_is_stratified_and_deterministic():
    X, y = _clf(k=3)
    a = MiterClassifier(validation_fraction=0.25, **_FAST).fit(X, y)
    b = MiterClassifier(validation_fraction=0.25, **_FAST).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert a.best_iteration_ == b.best_iteration_
    c = MiterClassifier(validation_fraction=0.25, random_state=1, **_FAST).fit(X, y)
    assert not np.array_equal(a.predict_proba(X), c.predict_proba(X))
    assert list(a.classes_) == ["a", "b", "c"]


def test_eval_set_takes_precedence():
    X, y = _reg()
    a = MiterRegressor(validation_fraction=0.3, **_FAST).fit(X[:400], y[:400], eval_set=[(X[400:], y[400:])])
    b = MiterRegressor(**_FAST).fit(X[:400], y[:400], eval_set=[(X[400:], y[400:])])
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.n_validation_rows_ == 0


def test_no_early_stopping_holds_out_nothing_and_warns():
    X, y = _reg(200)
    with pytest.warns(UserWarning, match="validation_fraction=0.2 has no effect"):
        a = MiterRegressor(n_estimators=20, validation_fraction=0.2, early_stopping_rounds=None, n_jobs=1).fit(X, y)
    b = MiterRegressor(n_estimators=20, early_stopping_rounds=None, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.n_validation_rows_ == 0


def test_dataframe_with_categoricals_and_adaptive_patience():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"x": rng.normal(size=n), "c": pd.Categorical(rng.choice(list("pqrs"), n))})
    y = df["x"].to_numpy() + (df["c"] == "p").to_numpy() + 0.3 * rng.normal(size=n)
    est = MiterRegressor(validation_fraction=0.2, early_stopping_rounds="adaptive", **_FAST).fit(df, y)
    assert est.n_validation_rows_ == 80
    assert est.predict(df).shape == (n,)
    assert list(est.feature_names_in_) == ["x", "c"]


# --- default unchanged ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:early_stopping_rounds=50 has no effect")
@pytest.mark.parametrize("cls,data", [(MiterRegressor, _reg), (MiterClassifier, _clf)])
def test_default_is_none_and_stores_nothing(cls, data):
    X, y = data(200)
    assert cls().get_params()["validation_fraction"] is None
    a = cls(n_estimators=10, n_jobs=1).fit(X, y)
    b = cls(n_estimators=10, n_jobs=1, validation_fraction=None).fit(X, y)
    assert _core.model_to_json(a._model) == _core.model_to_json(b._model)
    assert a._model.estimator_params == ""  # the model file of a default fit is unchanged
    assert a.n_validation_rows_ == 0


def test_default_still_warns_without_eval_set():
    X, y = _reg(100)
    with pytest.warns(UserWarning, match="validation_fraction"):
        MiterRegressor(n_estimators=5, n_jobs=1).fit(X, y)


# --- scikit-learn -------------------------------------------------------------------------------


def test_pipeline_cross_val_score_and_grid_search():
    X, y = _clf()
    pipe = make_pipeline(StandardScaler(), MiterClassifier(validation_fraction=0.2, **_FAST))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no "early_stopping_rounds has no effect"
        s1 = cross_val_score(pipe, X, y, cv=3)
        s2 = cross_val_score(clone(pipe), X, y, cv=3)
        np.testing.assert_array_equal(s1, s2)  # deterministic
        assert np.all(s1 > 0.6)
        Xr, yr = _reg(300)
        gs = GridSearchCV(
            MiterRegressor(validation_fraction=0.15, n_jobs=1),
            {"learning_rate": [0.1, 0.3], "validation_fraction": [0.15, 0.25]},
            cv=3,
        ).fit(Xr, yr)
    best = gs.best_estimator_
    assert best.n_validation_rows_ > 0 and best.best_iteration_ < best.n_estimators


def test_pickle_clone_and_save_load(tmp_path):
    X, y = _clf(k=3)
    est = MiterClassifier(validation_fraction=0.2, **_FAST).fit(X, y)
    p = est.predict_proba(X)
    back = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(back.predict_proba(X), p)
    assert back.get_params()["validation_fraction"] == 0.2 and back.n_validation_rows_ == est.n_validation_rows_
    assert clone(est).get_params()["validation_fraction"] == 0.2
    est.save_model(str(tmp_path / "m.json"))
    loaded = MiterClassifier.load_model(str(tmp_path / "m.json"))
    np.testing.assert_array_equal(loaded.predict_proba(X), p)
    assert loaded.get_params() == est.get_params()


def test_pickle_from_before_validation_fraction_loads():
    X, y = _reg(100)
    est = MiterRegressor(n_estimators=5, n_jobs=1, early_stopping_rounds=None).fit(X, y)
    state = est.__getstate__()
    del state["validation_fraction"]
    old = MiterRegressor.__new__(MiterRegressor)
    old.__setstate__(state)
    assert old.get_params()["validation_fraction"] is None
    clone(old).fit(X, y)


# --- categorical_feature="infer" -----------------------------------------------------------------


def _mixed_frame(n: int = 300):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "s": pd.Series(rng.choice(["a", "b", "c"], n), dtype="string"),
            "o": pd.Series(rng.choice(np.array(["u", "v", None], dtype=object), n), dtype=object),
            "numstr": pd.Series(rng.integers(0, 5, n).astype(str), dtype=object),
            "cat": pd.Categorical(rng.choice(["k", "l"], n)),
            "flag": rng.random(n) > 0.5,
        }
    )
    y = df["x"].to_numpy() + (df["s"].to_numpy() == "a") + 0.2 * rng.normal(size=n)
    return df, y


def test_infer_takes_text_columns_only():
    df, y = _mixed_frame()
    est = MiterRegressor(n_estimators=20, early_stopping_rounds=None, n_jobs=1).fit(df, y, categorical_feature="infer")
    assert list(est._model.is_categorical) == [False, True, True, False, True, False]
    explicit = MiterRegressor(n_estimators=20, early_stopping_rounds=None, n_jobs=1).fit(
        df, y, categorical_feature=["s", "o", "cat"]
    )
    np.testing.assert_array_equal(est.predict(df), explicit.predict(df))


def test_infer_on_object_arrays_matches_the_dataframe():
    df, y = _mixed_frame()
    kw = dict(n_estimators=20, early_stopping_rounds=None, n_jobs=1)
    a = MiterRegressor(**kw).fit(df.drop(columns="cat"), y, categorical_feature="infer")
    X = df.drop(columns="cat").to_numpy(dtype=object)
    b = MiterRegressor(**kw).fit(X, y, categorical_feature="infer")
    assert list(b._model.is_categorical) == [False, True, True, False, False]
    np.testing.assert_array_equal(a.predict(df.drop(columns="cat")), b.predict(X))


def test_auto_is_unchanged_and_the_error_names_infer():
    df, y = _mixed_frame()
    with pytest.raises(ValueError, match="categorical_feature='infer'"):
        MiterRegressor(n_estimators=5, n_jobs=1).fit(df, y, categorical_feature="auto")
    # "infer" is the default (owner decision 2026-12-13): the same frame fits.
    MiterRegressor(n_estimators=5, n_jobs=1, early_stopping_rounds=None).fit(df, y)
    with pytest.raises(TypeError, match="period"):  # extension dtypes are not text
        MiterRegressor(n_estimators=5, n_jobs=1).fit(
            pd.DataFrame({"p": pd.period_range("2020-01", periods=50, freq="D")}), np.arange(50.0),
            categorical_feature="infer",
        )


def test_infer_with_validation_fraction_in_a_pipeline():
    df, y = _mixed_frame()
    est = MiterRegressor(validation_fraction=0.2, **_FAST)
    scores = cross_val_score(est, df, y, cv=3, params={"categorical_feature": "infer"})
    assert np.all(np.isfinite(scores))
