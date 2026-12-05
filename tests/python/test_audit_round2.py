"""Regression tests for the second round of 2026-12-05 audit fixes (models of ordinary data do not change)."""

from __future__ import annotations

import numpy as np
import pytest
from miter import MiterRegressor, _core
from miter.data import Dataset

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
