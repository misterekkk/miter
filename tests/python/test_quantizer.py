"""Python API tests for adaptive piecewise-linear quantile Q16 quantization."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor, _core


def test_quantizer_linear_default_auto_json_and_pickle(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    n = 1200
    body = rng.uniform(0.001, 0.1, size=n)
    outliers = rng.choice(n, size=12, replace=False)
    body[outliers] = 1e9
    clean = rng.normal(size=n)
    X = np.column_stack([body, clean])
    y = ((body < 0.05).astype(np.int64) ^ (clean > 0.0).astype(np.int64))

    tr, te = slice(0, 900), slice(900, n)

    clf_def = MiterClassifier(
        n_estimators=20,
        grow_policy="symmetric",
        max_depth=4,
        early_stopping_rounds=None,
        n_jobs=1,
        random_state=3,
    ).fit(X[tr], y[tr])
    clf_lin = MiterClassifier(
        n_estimators=20,
        grow_policy="symmetric",
        max_depth=4,
        quantizer="linear",
        early_stopping_rounds=None,
        n_jobs=1,
        random_state=3,
    ).fit(X[tr], y[tr])
    assert clf_def._model.n_quantile_features == 0
    assert _core.model_to_json(clf_def._model) == _core.model_to_json(clf_lin._model)

    clf_auto = MiterClassifier(
        n_estimators=20,
        grow_policy="symmetric",
        max_depth=4,
        quantizer="auto",
        early_stopping_rounds=None,
        n_jobs=1,
        random_state=3,
    ).fit(X[tr], y[tr])
    assert clf_auto._model.n_quantile_features == 1

    p_lin = clf_lin.predict_proba(X[te])
    p_auto = clf_auto.predict_proba(X[te])
    assert float(np.mean(np.argmax(p_auto, axis=1) == y[te])) > 0.85
    assert float(np.mean(np.argmax(p_auto, axis=1) == y[te])) > float(
        np.mean(np.argmax(p_lin, axis=1) == y[te])
    )

    path = tmp_path / "auto_quant_model.json"
    clf_auto.save_model(str(path))
    loaded = MiterClassifier.load_model(str(path))
    assert loaded.quantizer == "auto"
    np.testing.assert_array_equal(p_auto, loaded.predict_proba(X[te]))
    unpickled = pickle.loads(pickle.dumps(clf_auto))
    np.testing.assert_array_equal(p_auto, unpickled.predict_proba(X[te]))

    with pytest.raises(ValueError, match="quantizer"):
        MiterRegressor(quantizer="bogus").fit(X, y.astype(np.float64))


def _auto_dataset_data(heavy: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 800
    X = rng.lognormal(0.0, 2.5, size=(n, 6)) if heavy else rng.normal(size=(n, 6))
    y = (np.log1p(np.abs(X[:, 0])) + 0.3 * rng.normal(size=n) > np.median(np.log1p(np.abs(X[:, 0])))).astype(int)
    return X, y


def _proba(quantizer: str, X, y):
    from miter import MiterClassifier

    m = MiterClassifier(n_estimators=12, early_stopping_rounds=None, n_jobs=1, random_state=0, quantizer=quantizer)
    return m.fit(X, y).predict_proba(X)


def test_auto_dataset_is_linear_on_light_tails_and_quantile_on_heavy_tails() -> None:
    X, y = _auto_dataset_data(heavy=False)
    np.testing.assert_array_equal(_proba("auto_dataset", X, y), _proba("linear", X, y))
    Xh, yh = _auto_dataset_data(heavy=True)
    assert not np.array_equal(_proba("linear", Xh, yh), _proba("quantile", Xh, yh))
    np.testing.assert_array_equal(_proba("auto_dataset", Xh, yh), _proba("quantile", Xh, yh))


def test_auto_dataset_round_trips_through_json(tmp_path: Path) -> None:
    from miter import MiterClassifier

    Xh, yh = _auto_dataset_data(heavy=True, seed=1)
    m = MiterClassifier(n_estimators=10, early_stopping_rounds=None, n_jobs=1, quantizer="auto_dataset").fit(Xh, yh)
    path = tmp_path / "m.json"
    m.save_model(str(path))
    assert '"quantizer_mode": "auto_dataset"' in path.read_text()
    m2 = MiterClassifier.load_model(str(path))
    assert m2.quantizer == "auto_dataset"
    np.testing.assert_array_equal(m.predict_proba(Xh), m2.predict_proba(Xh))


def _qb_data(seed: int = 0, n: int = 900):
    """Four heavy-tailed columns (per-row scale over five orders of magnitude, as hill-valley), two
    light-tailed ones, one with few distinct values."""
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.uniform(0.0, 5.0, size=n)
    heavy = scale[:, None] * (1.0 + 0.1 * rng.normal(size=(n, 4)))
    light = rng.normal(size=(n, 2))
    few = rng.lognormal(0.0, 3.0, size=(n, 1)).round(0).clip(0, 40)
    X = np.column_stack([heavy, light, few])
    X[rng.choice(n, 30, replace=False), 0] = np.nan
    y = ((heavy[:, 1] > heavy[:, 0]) ^ (light[:, 0] > 0)).astype(int)
    return X, y


def _qb_fit(X, y, n_jobs: int = 1, **kw):
    return MiterClassifier(n_estimators=15, early_stopping_rounds=None, n_jobs=n_jobs, random_state=0, **kw).fit(X, y)


def test_exp_qb_per_feature_choice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    X, y = _qb_data()
    monkeypatch.delenv("MITER_EXP_QB", raising=False)
    base = _qb_fit(X, y)
    assert base._model.n_quantile_features == 0
    monkeypatch.setenv("MITER_EXP_QB", "0")
    assert _core.model_to_json(_qb_fit(X, y)._model) == _core.model_to_json(base._model)

    monkeypatch.setenv("MITER_EXP_QB", "1")
    m = _qb_fit(X, y)
    assert m._model.n_quantile_features == 4  # the heavy columns only
    # 1 thread == 4 threads, also on the parallel column path (rows x features >= 50,000).
    Xl, yl = _qb_data(seed=2, n=8000)
    pl = _qb_fit(Xl, yl).predict_proba(Xl)
    np.testing.assert_array_equal(_qb_fit(Xl, yl, n_jobs=4).predict_proba(Xl), pl)
    assert _qb_fit(Xl, yl, n_jobs=4)._model.n_quantile_features == 4
    p = m.predict_proba(X)
    assert not np.array_equal(p, base.predict_proba(X))
    path = tmp_path / "qb.json"
    m.save_model(str(path))
    monkeypatch.delenv("MITER_EXP_QB")
    np.testing.assert_array_equal(MiterClassifier.load_model(str(path)).predict_proba(X), p)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict_proba(X), p)

    # An explicit non-linear quantizer is never overridden.
    monkeypatch.setenv("MITER_EXP_QB", "1")
    q_on = _core.model_to_json(_qb_fit(X, y, quantizer="auto")._model)
    monkeypatch.delenv("MITER_EXP_QB")
    assert q_on == _core.model_to_json(_qb_fit(X, y, quantizer="auto")._model)


def test_exp_qb_options(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _qb_data(seed=1)
    monkeypatch.setenv("MITER_EXP_QB", "tau=0")
    assert _qb_fit(X, y)._model.n_quantile_features == 0
    monkeypatch.setenv("MITER_EXP_QB", "tau=1,min_distinct=2")
    assert _qb_fit(X, y)._model.n_quantile_features == 7
    monkeypatch.setenv("MITER_EXP_QB", "tau=1")
    assert _qb_fit(X, y)._model.n_quantile_features == 6  # the 41-value column stays linear
    monkeypatch.setenv("MITER_EXP_QB", "bogus=1")
    with pytest.raises(ValueError, match="MITER_EXP_QB"):
        _qb_fit(X, y)


def test_exp_qb_dual(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """MITER_EXP_QB=dual: flagged features keep linear codes and get an internal quantile-coded copy."""
    import pandas as pd

    X, y = _qb_data()
    monkeypatch.delenv("MITER_EXP_QB", raising=False)
    base = _qb_fit(X, y)
    monkeypatch.setenv("MITER_EXP_QB", "dual")
    m = _qb_fit(X, y)
    js = _core.model_to_json(m._model)
    assert '"dual_source": [0, 1, 2, 3]' in js  # the four columns QB=1 switches
    assert m._model.n_quantile_features == 4  # the copies; the inputs keep linear codes
    assert m.n_features_in_ == 7 and m._model.n_features == 7
    assert len(m.feature_importances_) == 7 and len(m.feature_importances_gain_) == 7
    assert m.feature_importances_.sum() > 0
    p = m.predict_proba(X)
    assert not np.array_equal(p, base.predict_proba(X))
    np.testing.assert_array_equal(m._predict_raw(X), _raw_evaluator(m, X))  # fallback evaluator
    np.testing.assert_array_equal(_qb_fit(X, y, n_jobs=4).predict_proba(X), p)
    with pytest.raises(ValueError, match="features"):
        m.predict_proba(X[:, :6])
    path = tmp_path / "dual.json"
    m.save_model(str(path))
    monkeypatch.delenv("MITER_EXP_QB")
    np.testing.assert_array_equal(MiterClassifier.load_model(str(path)).predict_proba(X), p)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict_proba(X), p)
    # Mixed input (a categorical column) and a validation set go through the same expansion.
    df = pd.DataFrame(X, columns=[f"c{j}" for j in range(7)])
    df["cat"] = pd.Categorical(np.where(y > 0, "a", "b"))
    monkeypatch.setenv("MITER_EXP_QB", "dual,tau=0.5")
    md = MiterClassifier(n_estimators=15, n_jobs=1, random_state=0).fit(df, y, eval_set=[(df, y)])
    assert md.n_features_in_ == 8 and list(md.feature_names_in_) == list(df.columns)
    assert '"dual_source": [0, 1, 2, 3]' in _core.model_to_json(md._model)
    assert np.isfinite(md.predict_proba(df)).all()


def _raw_evaluator(m, X) -> np.ndarray:
    return np.asarray(_core.predict_raw_f64(m._model, np.ascontiguousarray(X, dtype=np.float64), 0))


def test_exp_obl_qbins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """MITER_EXP_OBL_QBINS: equal-count oblique bins in training only; the model format is unchanged."""
    X, y = _qb_data(seed=3)
    X = np.nan_to_num(X, nan=1.0)
    monkeypatch.delenv("MITER_EXP_QB", raising=False)
    monkeypatch.delenv("MITER_EXP_OBL_QBINS", raising=False)
    base = _qb_fit(X, y)
    monkeypatch.setenv("MITER_EXP_OBL_QBINS", "0")
    assert _core.model_to_json(_qb_fit(X, y)._model) == _core.model_to_json(base._model)
    monkeypatch.setenv("MITER_EXP_OBL_QBINS", "1")
    m = _qb_fit(X, y)
    assert m._model.n_quantile_features == 0  # axis/codes untouched
    p = m.predict_proba(X)
    assert not np.array_equal(p, base.predict_proba(X))
    np.testing.assert_array_equal(m._predict_raw(X), _raw_evaluator(m, X))  # lignum == evaluator
    Xl, yl = _qb_data(seed=4, n=8000)
    Xl = np.nan_to_num(Xl, nan=1.0)
    pl = _qb_fit(Xl, yl).predict_proba(Xl)
    np.testing.assert_array_equal(_qb_fit(Xl, yl, n_jobs=4).predict_proba(Xl), pl)
    path = tmp_path / "obl.json"
    m.save_model(str(path))
    monkeypatch.delenv("MITER_EXP_OBL_QBINS")
    np.testing.assert_array_equal(MiterClassifier.load_model(str(path)).predict_proba(X), p)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m)).predict_proba(X), p)


def test_exp_obl_qbins_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """MITER_EXP_OBL_QBINS takes 0 or 1; with MITER_EXP_UGAIN its oblique path uses the same edges."""
    X, y = _qb_data(seed=3)
    monkeypatch.delenv("MITER_EXP_UGAIN", raising=False)
    monkeypatch.setenv("MITER_EXP_OBL_QBINS", "2")
    with pytest.raises(ValueError, match="MITER_EXP_OBL_QBINS"):
        _qb_fit(X, y)
    X = np.nan_to_num(X, nan=1.0)
    for ug in ("1", "pq"):
        monkeypatch.setenv("MITER_EXP_UGAIN", ug)
        monkeypatch.delenv("MITER_EXP_OBL_QBINS")
        p_ug = _qb_fit(X, y).predict_proba(X)
        monkeypatch.setenv("MITER_EXP_OBL_QBINS", "1")
        p = _qb_fit(X, y).predict_proba(X)
        assert np.isfinite(p).all()
        assert not np.array_equal(p, p_ug)  # the oblique bins changed under UGAIN too
        np.testing.assert_array_equal(_qb_fit(X, y, n_jobs=4).predict_proba(X), p)
    monkeypatch.delenv("MITER_EXP_UGAIN")
