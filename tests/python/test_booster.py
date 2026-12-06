from pathlib import Path

import miter
import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor


def test_regressor_bitwise_exactness_and_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(200, 4))
    X[:, 1] = 3.0  # constant
    X[::10, 2] = np.nan
    X[0, 0] = -6.0
    X[1, 0] = 6.0
    y = 2.5 * X[:, 0] - np.nan_to_num(X[:, 2], nan=1.0) + 0.1 * rng.normal(size=200)

    reg = MiterRegressor(n_estimators=40, learning_rate=0.15, num_leaves=8, min_data_in_leaf=5)
    train_scores = reg._fit_impl(X, y).final_train_scores()  # the estimator does not keep them

    pred_c = reg.predict(np.ascontiguousarray(X))
    pred_f = reg.predict(np.asfortranarray(X))
    np.testing.assert_array_equal(pred_c, train_scores)
    np.testing.assert_array_equal(pred_c, pred_f)
    assert np.sqrt(np.mean((pred_c - y) ** 2)) < 0.4 * np.std(y)

    X_probe = X.copy()
    X_probe[0, 0] = -100.0
    X_probe[1, 0] = 100.0
    pred_probe = reg.predict(X_probe)

    model_path = tmp_path / "reg.json"
    reg.save_model(str(model_path))
    loaded = MiterRegressor.load_model(str(model_path))
    np.testing.assert_array_equal(loaded.predict(X_probe), pred_probe)


def test_classifier_binary_early_stopping_and_errors(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    X = rng.normal(size=(240, 3))
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0.0).astype(np.int64)
    X_tr, y_tr = X[:180], y[:180]
    X_va, y_va = X[180:], y[180:]

    clf = MiterClassifier(
        n_estimators=200,
        learning_rate=0.2,
        num_leaves=7,
        min_data_in_leaf=5,
        early_stopping_rounds=10,
    ).fit(X_tr, y_tr, eval_set=[(X_va, y_va)])

    assert 1 <= clf.best_iteration_ <= 200
    proba = clf.predict_proba(X_va)
    assert proba.shape == (60, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-15)
    preds = clf.predict(X_va)
    assert np.mean(preds == y_va) > 0.85

    path = tmp_path / "clf.json"
    clf.save_model(str(path))
    loaded = MiterClassifier.load_model(str(path))
    np.testing.assert_array_equal(loaded.predict_proba(X_va), proba)

    with pytest.raises(ValueError, match="1 class"):
        MiterClassifier(n_estimators=5).fit(X_tr, np.zeros(len(X_tr), dtype=np.int64))

    clf3 = MiterClassifier(n_estimators=5).fit(X_tr, np.array([0, 1, 2] * 60))
    assert clf3.predict_proba(X_va).shape == (60, 3)


def test_pandas_feature_name_validation_and_sample_weight() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 1.0, 0.0, 0.0]})
    y = np.array([0.0, 0.0, 10.0, 10.0])
    w = np.array([1.0, 2.0, 2.0, 1.0])

    reg = miter.MiterRegressor(n_estimators=5, learning_rate=0.5, num_leaves=2, min_data_in_leaf=1)
    train_scores = reg._fit_impl(df, y, sample_weight=w).final_train_scores()
    np.testing.assert_array_equal(reg.predict(df), train_scores)

    with pytest.raises(ValueError, match="Feature names mismatch"):
        reg.predict(df.rename(columns={"b": "z"}))


@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("cls", [MiterRegressor, MiterClassifier])
def test_zero_weight_rows_are_removed(cls: type, frame: bool) -> None:
    """A row with sample_weight 0 is the same as no row: the bins, the categories, the CTR
    statistics, the row counts and the adaptive early stopping all see only the other rows."""
    import json

    import pandas as pd
    from miter import _core

    rng = np.random.default_rng(5)
    n = 900
    X = rng.normal(size=(n, 3))
    w = rng.uniform(0.5, 2.0, size=n)
    zero = rng.random(n) < 0.3
    w[zero] = 0.0
    X[zero, 0] *= 50.0  # rows that would move the quantile bins if they were counted
    score = X[:, 0] + np.sin(3 * X[:, 1])
    if frame:
        code = rng.integers(0, 40, size=n)
        score = score + (code % 3)
        cat = code.astype(str).astype(object)
        cat[zero] = "only_in_zero_weight_rows"
        df = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "k": pd.Categorical(cat)})
        Xin: object = df
    else:
        Xin = X
    y = score + 0.3 * rng.normal(size=n) if cls is MiterRegressor else (score > np.median(score)).astype(int)

    kw = dict(n_estimators=30, early_stopping_rounds="adaptive", n_jobs=1, random_state=3)
    weighted = cls(**kw).fit(Xin, y, sample_weight=w)
    keep = w > 0
    Xk = df.iloc[keep] if frame else X[keep]
    removed = cls(**kw).fit(Xk, y[keep], sample_weight=w[keep])
    assert json.loads(_core.model_to_json(weighted._model)) == json.loads(
        _core.model_to_json(removed._model)
    )
    np.testing.assert_array_equal(weighted.predict(Xin), removed.predict(Xin))


def test_class_seen_only_in_zero_weight_rows_is_not_a_class() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = np.r_[np.zeros(140), np.ones(140), np.full(20, 2)].astype(int)
    w = np.where(y == 2, 0.0, 1.0)
    m = MiterClassifier(n_estimators=10).fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(m.classes_, [0, 1])
    assert m.predict_proba(X).shape == (300, 2)
    with pytest.raises(ValueError, match="at least 2 distinct classes"):
        MiterClassifier(n_estimators=10).fit(X, y, sample_weight=np.where(y == 0, 1.0, 0.0))
