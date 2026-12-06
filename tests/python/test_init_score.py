"""fit(init_score=, eval_init_score=): a per-row base prediction the trees boost from (generic
offset path, as LightGBM's init_score / XGBoost's base_margin)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor


def _data(seed: int, n: int = 600) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    lin = 2.0 * X[:, 1] - X[:, 2]
    y = np.sin(2.0 * X[:, 0]) + lin + rng.normal(0.0, 0.3, n)
    return X, y, lin


def _reg(**kw: object) -> MiterRegressor:
    return MiterRegressor(n_estimators=40, random_state=0, n_jobs=1, early_stopping_rounds=None, **kw)


def test_zero_init_score_is_no_init_score() -> None:
    X, y, _ = _data(0)
    a = _reg().fit(X, y).predict(X)
    b = _reg().fit(X, y, init_score=np.zeros(len(y))).predict(X)
    np.testing.assert_array_equal(a, b)


def test_constant_init_score_shifts_prediction_only() -> None:
    X, y, _ = _data(1)
    a = _reg().fit(X, y).predict(X)
    b = _reg().fit(X, y, init_score=np.full(len(y), 3.0)).predict(X)
    np.testing.assert_allclose(b + 3.0, a, atol=1e-9)


def test_base_model_is_not_held_and_helps() -> None:
    X, y, lin = _data(2)
    Xt, _, lint = _data(3)
    ft = np.sin(2.0 * Xt[:, 0]) + lint
    plain = _reg().fit(X, y).predict(Xt)
    est = _reg().fit(X, y, init_score=lin)
    with_base = est.predict(Xt) + lint
    assert np.mean((with_base - ft) ** 2) < np.mean((plain - ft) ** 2)
    # predict does not add the base: without it the linear part is missing.
    assert np.mean((est.predict(Xt) - ft) ** 2) > np.mean((with_base - ft) ** 2)


def test_eval_init_score_used_for_early_stopping() -> None:
    X, y, lin = _data(4)
    Xv, yv, linv = _data(5, 200)
    est = MiterRegressor(n_estimators=300, random_state=0, n_jobs=1, early_stopping_rounds=20)
    est.fit(X, y, eval_set=[(Xv, yv)], init_score=lin, eval_init_score=[linv])
    est2 = MiterRegressor(n_estimators=300, random_state=0, n_jobs=1, early_stopping_rounds=20)
    est2.fit(X, y, eval_set=[(Xv, yv)], init_score=lin, eval_init_score=linv)
    assert est.best_iteration_ == est2.best_iteration_
    np.testing.assert_array_equal(est.predict(Xv), est2.predict(Xv))


def test_binary_init_score() -> None:
    rng = np.random.default_rng(6)
    X = rng.normal(size=(800, 3))
    margin = 1.5 * X[:, 0]
    y = (rng.random(800) < 1 / (1 + np.exp(-(margin + X[:, 1])))).astype(int)
    est = MiterClassifier(n_estimators=30, random_state=0, n_jobs=1, early_stopping_rounds=None)
    est.fit(X, y, init_score=margin)
    assert np.isfinite(est.predict_proba(X)).all()
    zero = MiterClassifier(n_estimators=30, random_state=0, n_jobs=1, early_stopping_rounds=None)
    plain = MiterClassifier(n_estimators=30, random_state=0, n_jobs=1, early_stopping_rounds=None)
    np.testing.assert_array_equal(
        zero.fit(X, y, init_score=np.zeros(800)).predict_proba(X), plain.fit(X, y).predict_proba(X)
    )


@pytest.mark.parametrize(
    ("kw", "msg"),
    [
        ({"init_score": np.zeros(5)}, "init_score has 5 values"),
        ({"init_score": np.r_[np.nan, np.zeros(599)]}, "finite"),
    ],
)
def test_bad_init_score_raises(kw: dict[str, object], msg: str) -> None:
    X, y, _ = _data(7)
    with pytest.raises(ValueError, match=msg):
        _reg().fit(X, y, **kw)


def test_eval_init_score_needs_init_score() -> None:
    X, y, _ = _data(8)
    Xv, yv, _ = _data(9, 100)
    with pytest.raises(ValueError, match="needs init_score"):
        _reg().fit(X, y, eval_set=[(Xv, yv)], eval_init_score=np.zeros(100))


def test_multiclass_init_score_raises() -> None:
    rng = np.random.default_rng(10)
    X = rng.normal(size=(300, 3))
    y = rng.integers(0, 3, 300)
    est = MiterClassifier(n_estimators=5, random_state=0, n_jobs=1, early_stopping_rounds=None)
    with pytest.raises(ValueError, match="regression and binary"):
        est.fit(X, y, init_score=np.zeros(300))


def _trend(seed: int, n_per: int = 30, periods: int = 60) -> tuple[Any, np.ndarray, np.ndarray]:
    import pandas as pd

    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(periods), n_per).astype(float)
    x = rng.normal(size=(t.size, 2))
    f = np.sin(1.5 * x[:, 0]) + 0.05 * t
    X = pd.DataFrame({"t": t, "x0": x[:, 0], "x1": x[:, 1]})
    return X, f + rng.normal(0.0, 0.5, t.size), f


def test_exp_s_linear_base_extrapolates_trend(monkeypatch: pytest.MonkeyPatch) -> None:
    """MITER_EXP_S=1 (research switch): soft-weighted linear base under the trees."""
    X, y, f = _trend(0)
    t = X["t"].to_numpy()
    a, v, te = t < 36, (t >= 36) & (t < 48), t >= 48
    kw = {"eval_set": [(X[v], y[v])], "time": "t"}
    plain = MiterRegressor(random_state=0, n_jobs=1).fit(X[a], y[a], **kw)
    assert not hasattr(plain, "s_weights_")
    monkeypatch.setenv("MITER_EXP_S", "1")
    est = MiterRegressor(random_state=0, n_jobs=1).fit(X[a], y[a], **kw)
    assert set(est.s_weights_) == {"none", "lin_not", "lin_t"}
    assert abs(sum(est.s_weights_.values()) - 1.0) < 1e-9
    err_s = np.mean((est.predict(X[te]) - f[te]) ** 2)
    err_plain = np.mean((plain.predict(X[te]) - f[te]) ** 2)
    assert err_s < 0.5 * err_plain
    with pytest.raises(ValueError, match="time= given as one of its columns"):
        MiterRegressor(random_state=0, n_jobs=1).fit(X[a], y[a], eval_set=kw["eval_set"])
