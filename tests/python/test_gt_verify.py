"""Regressions from the real-data check of fit(groups=, time=) (agent GTVERIFY,
notes/grouped_temporal/verify): research switches only (MITER_EXP_S, MITER_EXP_GT_M5)."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from miter import MiterClassifier, MiterRegressor

KEYS = ("MITER_EXP_S", "MITER_EXP_GT_M5", "MITER_EXP_GT_M5_AR", "MITER_EXP_GT_ABL")


@contextmanager
def _env(**vals: str) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in KEYS}
    for k in KEYS:
        os.environ.pop(k, None)
    for name, val in vals.items():
        os.environ["MITER_EXP_" + name.upper()] = val
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_s_base_is_flat_beyond_the_training_range_of_a_feature() -> None:
    """garments: one test row 116 sd beyond the training maximum of `incentive` got a linear base
    of ~10 on a target in [0, 1.1] (RMSE 2.06 vs 0.14). The base now takes every non-time column
    by its training rank (bounded); the time column still carries the trend forward."""
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(60), 30).astype(float)
    x = rng.gamma(1.0, 1.0, t.size)  # heavy right tail
    f = 0.3 * x + 0.05 * t
    X = pd.DataFrame({"t": t, "x": x, "z": rng.normal(size=t.size)})
    y = f + rng.normal(0.0, 0.3, t.size)
    a, v = t < 40, (t >= 40) & (t < 50)
    with _env(s="1"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = MiterRegressor(random_state=0, n_jobs=1).fit(X[a], y[a], eval_set=[(X[v], y[v])], time="t")
    assert est.s_weights_["lin_t"] + est.s_weights_["lin_not"] > 0.5  # the linear bases matter here
    te = pd.DataFrame({"t": [55.0, 55.0, 70.0], "x": [x[a].max(), 1e4, x[a].max()], "z": [0.0, 0.0, 0.0]})
    p = est.predict(te)
    # far beyond the range of x: (almost) the prediction at its training maximum (was +2800)
    assert abs(p[1] - p[0]) < 0.01
    # beyond the range of t: the trend goes on (trees alone would stay flat)
    assert p[2] > p[0] + 0.25


def _separated(seed: int, k: int, major: float = 0.8) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Groups of which a quarter hold one class only (ghanas: 6 of 29 day-eras), rare classes."""
    rng = np.random.default_rng(seed)
    n_g, m = 40, 30
    g = np.repeat(np.arange(n_g), m)
    x = rng.normal(size=(g.size, 2))
    pri = np.r_[major, np.full(k - 1, (1.0 - major) / (k - 1))]
    y = rng.choice(k, g.size, p=pri)
    for j in range(0, n_g, 4):  # every 4th group: all one class (a rare one for some)
        y[g == j] = (j // 4) % k
    return pd.DataFrame(x, columns=["a", "b"]), y, g


def _fit_groups(X: pd.DataFrame, y: np.ndarray, g: np.ndarray) -> Any:
    with _env(gt_m5="offset_cre"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MiterClassifier(n_estimators=20, random_state=0, n_jobs=1, early_stopping_rounds=None).fit(
            X, y, groups=g
        )


def test_m5_multiclass_separated_groups_stay_finite() -> None:
    X, y, g = _separated(2, 4)
    est = _fit_groups(X, y, g)
    b = np.array([v for v in est.group_effects_.values()])
    assert np.all(np.isfinite(b))
    assert est.group_effect_variance_ < 50.0
    assert np.abs(b).max() < 25.0
    pr = est.predict_proba(X, groups=g)
    assert np.all(np.isfinite(pr))
