"""MITER_EXP_KEYED (R6 keyed lever 2, research switch) and the fit(groups=, time=) API (ported from
exp/gtkey). Checked: key validation, no change without the switch, the projected null is used by
RELAY RAW (its log names it) and is shallower than the row null on group-level noise, IID fallback for
too few units, keyed multiclass and both keys refused, no L10 cross-fit with keys."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

_ENV = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_MC": "shex",
    "MITER_EXP_BRD": "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,"
    "pairall,catanova,paircat,catpool,catbin,catcomb,raw,hub",
}


@contextmanager
def _env(**extra: str) -> Iterator[None]:
    keys = {**_ENV, **extra}
    old = {k: os.environ.get(k) for k in [*keys, *(k for k in os.environ if k.startswith("MITER_EXP_"))]}
    for k in old:
        os.environ.pop(k, None)
    os.environ.update(keys)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_KW: dict[str, Any] = dict(n_estimators=40, learning_rate=0.05, random_state=3, n_jobs=1,
                           early_stopping_rounds=None, lambda_l2=1.0)


def _grouped(n_groups: int = 30, per: int = 12, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Target = group intercept + noise; features constant within a group (group-level noise
    features) plus one weak row-level signal. Rows of a group are not independent replicates."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    Z = rng.normal(size=(n_groups, 4))[g]
    x = rng.normal(size=len(g))
    y = 2.0 * rng.normal(size=n_groups)[g] + 0.2 * x + 0.5 * rng.normal(size=len(g))
    X = pd.DataFrame(np.c_[Z, x], columns=["z0", "z1", "z2", "z3", "x"])
    return X, y, g


def test_keys_validated() -> None:
    X, y, g = _grouped()
    with pytest.raises(ValueError, match="missing"):
        MiterRegressor(**_KW).fit(X, y, groups=np.where(np.arange(len(y)) == 3, np.nan, g))
    with pytest.raises(ValueError, match="values, X has"):
        MiterRegressor(**_KW).fit(X, y, groups=g[:-1])
    with pytest.raises(ValueError, match="no such column"):
        MiterRegressor(**_KW).fit(X, y, groups="nope")


def test_no_switch_no_change() -> None:
    X, y, g = _grouped()
    with _env():
        a = MiterRegressor(**_KW).fit(X, y).predict(X)
        m = MiterRegressor(**_KW).fit(X, y, groups=g)
        b = m.predict(X)
    np.testing.assert_array_equal(a, b)
    assert m.fit_report_ == {"groups": 30, "time": None, "keyed_null": False}


def test_projected_null_used_and_shallower_on_group_noise() -> None:
    depths_iid, depths_key = [], []
    for seed in range(4):
        X, y, g = _grouped(seed=seed)
        with _env():
            iid = MiterRegressor(**_KW).fit(X, y, groups=g)
        with _env(MITER_EXP_KEYED="1"):
            key = MiterRegressor(**_KW).fit(X, y, groups=g)
        assert "null=group(U=30)" in key.raw_info_
        assert key.fit_report_["keyed_null"]
        depths_iid.append(iid.raw_depth_)
        depths_key.append(key.raw_depth_)
    assert sum(depths_key) < sum(depths_iid), (depths_key, depths_iid)


def test_time_null_logs_block_length_and_is_thread_independent() -> None:
    rng = np.random.default_rng(4)
    n = 400
    t = np.arange(n) // 10  # 40 eras
    drift = np.cumsum(rng.normal(size=40))[t]
    X = pd.DataFrame({"a": drift + 0.1 * rng.normal(size=n), "b": rng.normal(size=n)})
    y = (drift + rng.logistic(size=n) > 0).astype(int)
    with _env(MITER_EXP_KEYED="1"):
        m1 = MiterClassifier(**_KW).fit(X, y, time=t)
        m4 = MiterClassifier(**{**_KW, "n_jobs": 4}).fit(X, y, time=t)
    assert "null=time(U=40),L=" in m1.raw_info_
    np.testing.assert_array_equal(m1.predict_proba(X), m4.predict_proba(X))


def test_too_few_groups_fall_back_to_iid() -> None:
    X, y, _ = _grouped()
    with _env(MITER_EXP_KEYED="1"):
        m = MiterRegressor(**_KW).fit(X, y, groups=np.arange(len(y)) % 3)
        a = MiterRegressor(**_KW).fit(X, y).predict(X)
    assert "null=group(U=3,iid)" in m.raw_info_
    np.testing.assert_array_equal(m.predict(X), a)


def test_keyed_multiclass_and_both_keys_refused() -> None:
    X, y, g = _grouped()
    yc = np.digitize(y, [-1.0, 1.0])
    with _env(MITER_EXP_KEYED="1"):
        with pytest.raises(ValueError, match="multiclass"):
            MiterClassifier(**_KW).fit(X, yc, groups=g)
        with pytest.raises(ValueError, match="not both"):
            MiterRegressor(**_KW).fit(X, y, groups=g, time=g)


def test_no_l10_cross_fit_with_keys() -> None:
    X, y, g = _grouped(n_groups=20, per=6)
    with _env(MITER_EXP_KEYED="1", MITER_EXP_L10="cf2,b1,b2,f1,f5"):
        m = MiterRegressor(**_KW).fit(X, y, groups=g)
    assert getattr(m, "l10_info_", None) is None
