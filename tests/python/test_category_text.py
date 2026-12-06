"""Canonical category text (audit 2026-12-05 BUGS B3, DATA#5, DATA#6).

A category must be the same category whatever dtype it arrives in: float64 at fit and float32 at
predict, a datetime64 column or a Categorical of dates, and NaN-like objects (float32 NaN, pd.NA,
NaT) are missing in the numpy path as in the pandas path. Models saved before the change keep
predicting exactly as before (fixtures fitted with main 0c0bab6, tests/python/_legacy_cat_data.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor
from miter.data import _canonical_cat_str, _factorize_categorical_values

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _legacy_cat_data import FIXTURE, FIXTURE_DF, legacy_cat_X, legacy_f32_df  # noqa: E402


def test_float_category_text_is_dtype_independent():
    for v in (0.1, 0.2, 0.3, 0.7, 1.5, -2.25, 1e-3):
        assert (
            _canonical_cat_str(v)
            == _canonical_cat_str(np.float32(v))
            == _canonical_cat_str(float(np.float32(v)))
        )
    assert _canonical_cat_str(3.0) == _canonical_cat_str(np.float32(3.0)) == "3"
    assert _canonical_cat_str(0.1) == "0.1"
    assert _canonical_cat_str(1 / 3) == str(
        1 / 3
    )  # float64 values float32 cannot hold keep their text


def test_dates_have_one_text_in_every_path():
    d = np.array(["2020-01-01", "2021-06-15"], dtype="datetime64[ns]")
    texts = {
        tuple(
            _factorize_categorical_values(
                pd.Series(pd.Categorical(pd.to_datetime(d))), is_pandas=True
            )[0]
        ),
        tuple(_factorize_categorical_values(pd.Series(d), is_pandas=True)[0]),
        tuple(_factorize_categorical_values(d, is_pandas=False)[0]),
        tuple(
            _factorize_categorical_values(
                d.astype("datetime64[us]").astype(object), is_pandas=False
            )[0]
        ),
    }
    assert texts == {("2020-01-01 00:00:00", "2021-06-15 00:00:00")}


def test_nan_like_objects_are_missing_in_the_numpy_path():
    col = np.array(
        [
            "a",
            None,
            np.float32("nan"),
            float("nan"),
            pd.NA,
            pd.NaT,
            np.datetime64("NaT", "D"),
            "b",
        ],
        dtype=object,
    )
    vocab, codes = _factorize_categorical_values(col, is_pandas=False)
    assert vocab == ["a", "b"]
    assert codes.tolist() == [0, -1, -1, -1, -1, -1, -1, 1]
    pv, pc = _factorize_categorical_values(pd.Series(col), is_pandas=True)
    assert pv == vocab and pc.tolist() == codes.tolist()


def test_float64_fit_float32_predict_same_categories():
    rng = np.random.default_rng(14)
    c = rng.choice(np.array([0.1, 0.2, 0.3, 0.7]), 400)
    y = c * 10 + 0.1 * rng.normal(size=400)
    df = pd.DataFrame(
        {
            "c": pd.Categorical(c),
            "x": rng.normal(size=400).astype(np.float32).astype(np.float64),
        }
    )
    m = MiterRegressor(n_estimators=30, early_stopping_rounds=None, n_jobs=1).fit(df, y)
    p64 = m.predict(df)
    p32 = m.predict(df.assign(c=pd.Categorical(c.astype(np.float32))))
    np.testing.assert_array_equal(p64, p32)


def test_dataframe_fit_numpy_object_predict_keeps_missing_rows():
    rng = np.random.default_rng(3)
    s = rng.choice(np.array(["a", "b", None], dtype=object), 300)
    y = (
        np.where(s == "a", 1, 0)
        + np.where(pd.isna(s), 2, 0)
        + 0.1 * rng.normal(size=300)
    )
    df = pd.DataFrame({"s": pd.Series(s, dtype=object), "x": rng.normal(size=300)})
    m = MiterRegressor(n_estimators=30, early_stopping_rounds=None, n_jobs=1).fit(
        df, y, categorical_feature=["s"]
    )
    X = df.to_numpy(dtype=object)
    X[pd.isna(s), 0] = pd.NA  # what a nullable string column gives in to_numpy()
    np.testing.assert_array_equal(m.predict(df), m.predict(X))


@pytest.mark.parametrize("pickled", [False, True])
def test_models_saved_with_the_old_text_predict_as_before(pickled):
    """Fixtures from main 0c0bab6 hold the old texts: '0.10000000149011612' (float32 Categorical),
    '2020-01-01' (datetime64 objects) and the categories 'nan', '<NA>', 'NaT' (NaN-like objects)."""
    X, _ = legacy_cat_X()
    clf = MiterClassifier.load_model(str(FIXTURE))
    df, _ = legacy_f32_df()
    reg = MiterRegressor.load_model(str(FIXTURE_DF))
    if pickled:
        import pickle

        clf, reg = pickle.loads(pickle.dumps(clf)), pickle.loads(pickle.dumps(reg))
    exp = np.array(json.loads(FIXTURE.with_suffix(".expected.json").read_text()))
    # expected values were written on macOS arm64: libm's exp may differ by 1 ulp elsewhere, while
    # a lost category moves predictions by > 1e-3
    np.testing.assert_allclose(clf.predict_proba(X)[:, 1], exp, rtol=1e-12, atol=0)
    exp_df = np.array(json.loads(FIXTURE_DF.with_suffix(".expected.json").read_text()))
    np.testing.assert_allclose(reg.predict(df), exp_df, rtol=1e-12, atol=0)
    # ...and the old model now also accepts the same categories as float64 (the B3 fix applies)
    np.testing.assert_allclose(
        reg.predict(df.assign(c=pd.Categorical(df["c"].astype(np.float64)))), exp_df, rtol=1e-12, atol=0
    )
