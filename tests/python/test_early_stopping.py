"""Adaptive early-stopping patience (early_stopping_rate / early_stopping_offset)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(600, 5))
    y = X[:, 0] + 0.5 * rng.normal(size=600)  # noisy, so validation loss turns early
    return X[:400], y[:400], X[400:], y[400:]


def _fit(**kw):
    X, y, Xv, yv = _data()
    return MiterRegressor(n_estimators=3000, learning_rate=0.3, n_jobs=1, random_state=0, **kw).fit(
        X, y, eval_set=[(Xv, yv)]
    )


def test_rate_zero_is_the_fixed_patience():
    a, b = _fit(early_stopping_rounds=20), _fit(early_stopping_rounds=20, early_stopping_rate=0.0, early_stopping_offset=99)
    assert a.best_iteration_ == b.best_iteration_
    Xv = _data()[2]
    np.testing.assert_array_equal(a.predict(Xv), b.predict(Xv))


def test_adaptive_patience_trains_at_least_as_long_and_keeps_the_best_iteration():
    fixed = _fit(early_stopping_rounds=5)
    adaptive = _fit(early_stopping_rounds=5, early_stopping_rate=0.3, early_stopping_offset=200)
    assert adaptive.best_iteration_ >= fixed.best_iteration_
    assert len(adaptive.val_loss_) >= len(fixed.val_loss_) + 195  # waited the adaptive patience
    best = int(np.argmin(adaptive.val_loss_)) + 1
    assert adaptive.best_iteration_ == best


def test_adaptive_patience_round_trips_through_json(tmp_path):
    X, y, Xv, yv = _data(1)
    yb = (y > 0).astype(int)
    m = MiterClassifier(
        n_estimators=200, n_jobs=1, random_state=0, early_stopping_rounds=10, early_stopping_rate=0.3,
        early_stopping_offset=20,
    ).fit(X, yb, eval_set=[(Xv, (yv > 0).astype(int))])
    path = tmp_path / "m.json"
    m.save_model(str(path))
    params = json.loads(path.read_text())["params"]
    assert params["early_stopping_rate"] == pytest.approx(0.3) and params["early_stopping_offset"] == 20
    m2 = MiterClassifier.load_model(str(path))
    np.testing.assert_array_equal(m.predict_proba(Xv), m2.predict_proba(Xv))


def test_default_model_json_has_no_adaptive_fields(tmp_path):
    X, y, Xv, yv = _data(2)
    m = MiterRegressor(n_estimators=20, n_jobs=1).fit(X, y, eval_set=[(Xv, yv)])
    path = tmp_path / "m.json"
    m.save_model(str(path))
    assert "early_stopping_rate" not in path.read_text()


@pytest.mark.parametrize("kw", [{"early_stopping_rate": -0.1}, {"early_stopping_rate": float("nan")},
                                {"early_stopping_offset": -1}])
def test_invalid_values_raise(kw):
    X, y, Xv, yv = _data()
    with pytest.raises(ValueError):
        MiterRegressor(n_estimators=5, **kw).fit(X, y, eval_set=[(Xv, yv)])


def test_adaptive_string_equals_autogluon_rule_spelled_out():
    from miter.booster import adaptive_early_stopping

    assert adaptive_early_stopping(4000) == (300, 0.3, 20)
    assert adaptive_early_stopping(10000) == (300, 0.3, 20)
    assert adaptive_early_stopping(50000) == (60, 0.3, 20)
    assert adaptive_early_stopping(10**7) == (20, 0.3, 20)
    a = _fit(early_stopping_rounds="adaptive")
    b = _fit(early_stopping_rounds=300, early_stopping_rate=0.3, early_stopping_offset=20)
    assert a.best_iteration_ == b.best_iteration_ and len(a.val_loss_) == len(b.val_loss_)


def test_adaptive_matches_autogluon_when_installed():
    utils = pytest.importorskip("autogluon.core.models._utils")
    from miter.booster import adaptive_early_stopping

    for n in (500, 10000, 10001, 33333, 250000, 10**7):
        cls, kw = utils.get_early_stopping_rounds(num_rows_train=n, strategy="adaptive")
        es = cls(**kw)
        assert adaptive_early_stopping(n) == (es.min_patience, es.adaptive_rate, es.adaptive_offset)


def test_unknown_string_raises():
    X, y, Xv, yv = _data()
    with pytest.raises(ValueError):
        MiterRegressor(n_estimators=5, early_stopping_rounds="auto").fit(X, y, eval_set=[(Xv, yv)])
