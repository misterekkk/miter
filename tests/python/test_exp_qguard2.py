"""MITER_EXP_QGUARD2 (research switch, off by default): "two views" of every linear-coded numeric column. Axis bins
and axis splits use quantile (rank-scale) codes, oblique projections keep the linear codes; the model stores a second
quantizer list (axis_quantizers) only with the switch on. These tests check that training (validation and
out-of-bag scores, read from codes) and prediction (lignum's raw thresholds and miter's own evaluator) agree,
that models round-trip, and that models without the switch are unchanged."""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor, _core

ENV = "MITER_EXP_QGUARD2"


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    a = r.lognormal(0.0, 3.0, n)
    X = np.column_stack([a, r.normal(size=n), r.lognormal(0.0, 2.0, n), np.full(n, 3.0)])
    X[r.random(n) < 0.1, 0] = np.nan
    y = 0.01 * np.nan_to_num(X[:, 0]) + np.log(X[:, 2]) + 0.5 * X[:, 1] + r.normal(size=n)
    return X, y


def _json(m: Any) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(_core.model_to_json(m._model))
    return out


def _evaluator_predict(m: Any, X: Any, method: str = "predict") -> np.ndarray:
    """Prediction by miter's own evaluator (lignum switched off for this estimator)."""
    m._lignum = lambda n_iter: None
    try:
        return np.asarray(getattr(m, method)(X))
    finally:
        del m._lignum


def test_off_has_one_view(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    X, y = _data(800, 0)
    m = MiterRegressor(n_estimators=30, random_state=0, early_stopping_rounds=None).fit(X, y)
    assert "axis_quantizers" not in _json(m)
    monkeypatch.setenv(ENV, "0")
    m0 = MiterRegressor(n_estimators=30, random_state=0, early_stopping_rounds=None).fit(X, y)
    assert _core.model_to_json(m0._model) == _core.model_to_json(m._model)


@pytest.mark.parametrize("grow_policy", ["symmetric", "leafwise"])
@pytest.mark.parametrize("bagging_fraction", [1.0, 0.7])
def test_train_predict_parity(monkeypatch: pytest.MonkeyPatch, grow_policy: str, bagging_fraction: float) -> None:
    monkeypatch.setenv(ENV, "1")
    X, y = _data(2500, 1)
    tr, va = slice(0, 1800), slice(1800, 2500)
    m = MiterRegressor(n_estimators=80, learning_rate=0.1, random_state=0, early_stopping_rounds=None,
                       grow_policy=grow_policy, bagging_fraction=bagging_fraction)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])])
    d = _json(m)
    assert len(d["axis_quantizers"]) == X.shape[1]
    assert "knots" in d["axis_quantizers"][0] and "knots" not in d["quantizers"][0]
    p_lignum = m.predict(X[va])
    p_eval = _evaluator_predict(m, X[va])
    np.testing.assert_allclose(p_lignum, p_eval, rtol=0, atol=1e-9)
    # The validation loss recorded in training (axis splits routed by the axis view's codes) is
    # the loss of the model's predictions from raw values.
    mse = float(np.mean((p_eval - y[va]) ** 2))
    assert m.val_loss_[-1] == pytest.approx(mse, rel=1e-12)


def test_two_views_change_axis_splits_only_where_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data(2000, 2)
    monkeypatch.setenv(ENV, "1")
    d = _json(MiterRegressor(n_estimators=20, random_state=0, early_stopping_rounds=None).fit(X, y))
    monkeypatch.delenv(ENV)
    d0 = _json(MiterRegressor(n_estimators=20, random_state=0, early_stopping_rounds=None).fit(X, y))
    assert d["quantizers"] == d0["quantizers"]  # the linear (oblique) view is unchanged
    assert d["axis_quantizers"][3] == d0["quantizers"][3]  # the constant column has one view


def test_mixed_categorical_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "1")
    X, y = _data(2000, 3)
    df = pd.DataFrame(X, columns=["a", "b", "c", "k"])
    r = np.random.default_rng(3)
    df.insert(1, "cat", pd.Categorical(r.choice(list("pqrst"), len(df))))
    y = y + (df["cat"] == "q").to_numpy() * 2.0
    clf_y = (y > np.median(y)).astype(int)
    for est, target, method in ((MiterRegressor, y, "predict"), (MiterClassifier, clf_y, "predict_proba")):
        m = est(n_estimators=40, random_state=0, early_stopping_rounds=None).fit(df.iloc[:1500], target[:1500])
        assert "axis_quantizers" in _json(m)
        lig = np.asarray(getattr(m, method)(df.iloc[1500:]))
        ev = _evaluator_predict(m, df.iloc[1500:], method)
        np.testing.assert_allclose(lig, ev, rtol=0, atol=1e-9)


def test_roundtrip_and_old_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    X, y = _data(1500, 4)
    monkeypatch.delenv(ENV, raising=False)
    old = MiterRegressor(n_estimators=30, random_state=0, early_stopping_rounds=None).fit(X, y)
    p_old = old.predict(X)
    monkeypatch.setenv(ENV, "1")
    # A model fitted without the switch predicts the same when the switch is on (one view).
    assert np.array_equal(pickle.loads(pickle.dumps(old)).predict(X), p_old)
    new = MiterRegressor(n_estimators=30, random_state=0, early_stopping_rounds=None).fit(X, y)
    p_new = new.predict(X)
    assert not np.array_equal(p_new, p_old)
    path = tmp_path / "m.json"
    new.save_model(str(path))
    monkeypatch.delenv(ENV)
    # The saved two-view model predicts the same without the switch (the views are in the model).
    assert np.array_equal(MiterRegressor.load_model(str(path)).predict(X), p_new)
    assert np.array_equal(pickle.loads(pickle.dumps(new)).predict(X), p_new)


def test_thread_count_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "1")
    X, y = _data(15000, 5)  # >= 50k cells: the dataset's columns are fitted in parallel
    ds = []
    for nj in (1, 4):
        d = _json(MiterRegressor(n_estimators=25, random_state=0, n_jobs=nj, early_stopping_rounds=None).fit(X, y))
        d["params"].pop("n_jobs")
        d.pop("estimator_params", None)
        ds.append(d)
    assert ds[0] == ds[1]


def test_bad_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "yes")
    X, y = _data(200, 6)
    with pytest.raises(ValueError, match="MITER_EXP_QGUARD2"):
        MiterRegressor(n_estimators=5, early_stopping_rounds=None).fit(X, y)
