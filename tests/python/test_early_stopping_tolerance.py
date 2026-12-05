"""early_stopping_tolerance: stop when the validation loss only creeps down (audit 2026-12-05, BOOST B1).

On separable data the validation log-loss falls a little every round forever (scores grow without
bound), so the patience rule alone never fires and the fit runs to n_estimators (BeyondArena
micro_mass: 10,000 rounds, 2.4 GB per bagged child). The tolerance rule stops it; where the patience
rule ends a fit first, the model must stay the same.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor, _core


def _separable(n_classes: int = 20, per_class: int = 12, seed: int = 1):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 10, (n_classes, 5))

    def make(m):
        y = np.repeat(np.arange(n_classes), m)
        return centers[y] + rng.normal(0, 0.5, (len(y), 5)), y

    X, y = make(per_class)
    Xv, yv = make(4)
    return X, y, Xv, yv


@pytest.mark.parametrize("trees", ["shared", "per_class"])
def test_separable_multiclass_stops_with_the_default_tolerance(trees):
    X, y, Xv, yv = _separable()
    kw = dict(n_estimators=3000, n_jobs=1, multiclass_trees=trees, max_ctr_complexity=0, early_stopping_rounds=50)
    old = MiterClassifier(early_stopping_tolerance=0.0, **kw).fit(X, y, eval_set=[(Xv, yv)])
    new = MiterClassifier(**kw).fit(X, y, eval_set=[(Xv, yv)])
    assert len(old.val_loss_) == 3000  # the bug: patience never runs out
    assert len(new.val_loss_) < 1500
    assert new.best_iteration_ == int(np.argmin(new.val_loss_)) + 1
    # the stopped model is the prefix of the long one: same trees up to its best iteration
    np.testing.assert_array_equal(new.predict_proba(Xv), old.predict_proba(Xv, num_iteration=new.best_iteration_))


def test_separable_binary_and_regression_stop():
    X, y, Xv, yv = _separable(n_classes=2, per_class=60)
    m = MiterClassifier(n_estimators=5000, n_jobs=1, early_stopping_rounds=50).fit(X, y, eval_set=[(Xv, yv)])
    assert len(m.val_loss_) < 5000
    rng = np.random.default_rng(3)
    Xr = rng.normal(size=(400, 3))
    yr = Xr[:, 0] * 2.0  # noiseless: validation MSE keeps falling slowly
    r = MiterRegressor(n_estimators=5000, n_jobs=1, early_stopping_rounds=50).fit(
        Xr[:300], yr[:300], eval_set=[(Xr[300:], yr[300:])]
    )
    assert len(r.val_loss_) < 5000


def _noisy(seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(600, 5))
    y = X[:, 0] + 0.5 * rng.normal(size=600)
    return X[:400], y[:400], X[400:], y[400:]


@pytest.mark.parametrize("es", [20, "adaptive"])
def test_model_unchanged_where_patience_fires(es):
    """A noisy problem whose validation loss turns: the tolerance may stop the fit earlier, but the
    best iteration and every kept tree are the same as with the patience rule alone."""
    X, y, Xv, yv = _noisy()
    for cls, yy, yyv in ((MiterRegressor, y, yv), (MiterClassifier, (y > 0).astype(int), (yv > 0).astype(int))):
        a = cls(n_estimators=3000, learning_rate=0.3, n_jobs=1, early_stopping_rounds=es,
                early_stopping_tolerance=0.0).fit(X, yy, eval_set=[(Xv, yyv)])
        b = cls(n_estimators=3000, learning_rate=0.3, n_jobs=1, early_stopping_rounds=es).fit(X, yy, eval_set=[(Xv, yyv)])
        assert len(a.val_loss_) < 3000  # patience fired
        assert a.best_iteration_ == b.best_iteration_
        ja, jb = json.loads(_core.model_to_json(a._model)), json.loads(_core.model_to_json(b._model))
        ja.pop("params"), jb.pop("params")  # differ only in early_stopping_tolerance
        assert ja == jb
        np.testing.assert_array_equal(a.predict(Xv), b.predict(Xv))


def test_tolerance_zero_is_the_old_rule():
    X, y, Xv, yv = _separable()
    kw = dict(n_estimators=400, n_jobs=1, max_ctr_complexity=0, early_stopping_rounds=50, early_stopping_tolerance=0.0)
    m = MiterClassifier(**kw).fit(X, y, eval_set=[(Xv, yv)])
    assert len(m.val_loss_) == 400 and m.best_iteration_ == 400


def test_tolerance_round_trips_and_default_is_not_written(tmp_path):
    X, y, Xv, yv = _noisy(1)
    default = MiterRegressor(n_estimators=30, n_jobs=1).fit(X, y, eval_set=[(Xv, yv)])
    p0 = tmp_path / "d.json"
    default.save_model(str(p0))
    assert "early_stopping_tolerance" not in p0.read_text()  # default models keep byte-identical JSON
    m = MiterRegressor(n_estimators=30, n_jobs=1, early_stopping_tolerance=0.01).fit(X, y, eval_set=[(Xv, yv)])
    p1 = tmp_path / "m.json"
    m.save_model(str(p1))
    assert json.loads(p1.read_text())["params"]["early_stopping_tolerance"] == pytest.approx(0.01)
    assert MiterRegressor.load_model(str(p1)).get_params()["early_stopping_tolerance"] == pytest.approx(0.01)


@pytest.mark.parametrize("bad", [-1e-3, float("nan"), float("inf"), True])
def test_invalid_tolerance_raises(bad):
    X, y, Xv, yv = _noisy()
    with pytest.raises(ValueError):
        MiterRegressor(n_estimators=5, early_stopping_tolerance=bad).fit(X, y, eval_set=[(Xv, yv)])
