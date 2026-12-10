"""MITER_EXP_BRD=ctrnoj / catdf / sbtau / shexbp / deff (research switches, off by default; notes/port_fix): ctrbrd
without the J charge, the ANOVA's effective-df main-effect test, the smooth Strawderman-Berger tau^2 (Gemini A3),
per-class BRD posterior leaves on MITER_EXP_MC=shex trees (A3's per-channel tau^2) and the tight-X-cluster design
effect at levels >= 1 (Gemini Entry 3). The statistics' parity with numpy references is a gtest
(tests/cpp/test_exp_sb.cpp, test_exp_deff.cpp); here: the tokens' checks, that each acts where it should, no-ops,
and thread-count independence."""

from __future__ import annotations

import os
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
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_SMALLH": "1",
}
_CORE = "units,phi,mccal,core,pair,catfix,regfaith"
_ALL = _CORE + ",catanova,paircat,catdf,ctrnoj,sbtau,shexbp,deff"


@contextmanager
def _env(keys: dict[str, str | None]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in keys}
    for k, v in keys.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _data(n: int = 900, seed: int = 0, k: int = 2, rep: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    """Two numeric columns, an 8-level live categorical and a 40-level noise one; rep > 1 repeats each row rep times
    with 1 % jitter (pseudo-replication, the deff case)."""
    rng = np.random.default_rng(seed)
    m = n // rep
    x = rng.normal(size=(m, 2))
    c8 = rng.integers(0, 8, m)
    c40 = rng.integers(0, 40, m)
    f = 0.9 * x[:, 0] - 0.5 * x[:, 1] + np.array([0.8, -0.6, 0.0, 0.7, -0.8, 0.1, 0.6, -0.5])[c8]
    f = f + rng.normal(0.0, 0.7, m)
    idx = np.repeat(np.arange(m), rep)
    xx = x[idx] * (1.0 + 0.01 * rng.normal(size=(len(idx), 2)))
    df = pd.DataFrame({"x0": xx[:, 0], "x1": xx[:, 1], "c8": pd.Categorical(c8[idx]), "c40": pd.Categorical(c40[idx])})
    ff = f[idx]
    if k == 0:
        return df, ff
    if k == 2:
        return df, (rng.random(len(idx)) < 1.0 / (1.0 + np.exp(-ff))).astype(int)
    return df, np.digitize(ff, np.quantile(ff, np.linspace(0, 1, k + 1)[1:-1]))


def _fit(brd: str, X: Any, y: Any, k: int, mc: str | None = None, **kw: Any) -> Any:
    params: dict[str, Any] = dict(n_estimators=25, max_depth=4, random_state=1, n_jobs=1, early_stopping_rounds=None)
    params.update(kw)
    with _env({**_ENV, "MITER_EXP_BRD": brd, "MITER_EXP_MC": mc}):
        return (MiterRegressor if k == 0 else MiterClassifier)(**params).fit(X, y)


def _pred(m: Any, X: Any) -> np.ndarray:
    return m.predict(X) if isinstance(m, MiterRegressor) else m.predict_proba(X)


@pytest.mark.parametrize(
    ("brd", "msg"),
    [
        ("units,phi,sbtau", "sbtau needs wy"),
        ("units,phi,wy,shexbp", "shexbp needs bp"),
        ("units,phi,deff", "deff needs wy"),
        ("units,phi,core,catdf", "catdf needs catanova"),
    ],
)
def test_token_checks(brd: str, msg: str) -> None:
    X, y = _data(n=200)
    with pytest.raises(ValueError, match=msg):
        _fit(brd, X, y, 2)


def test_each_token_acts() -> None:
    X, y = _data(n=900, k=2, rep=3)
    base = _pred(_fit(_CORE + ",catanova,ctrbrd", X, y, 2), X)
    for tok in ("ctrnoj", "sbtau", "deff", "catdf"):
        p = _pred(_fit(_CORE + ",catanova,ctrbrd," + tok, X, y, 2), X)
        assert not np.array_equal(p, base), tok


def test_shexbp_only_under_shex() -> None:
    X, y = _data(n=600, k=4)
    # Without MITER_EXP_MC=shex (sketch shared tree, or per-class trees) shexbp changes nothing.
    for kw in ({}, {"multiclass_trees": "per_class"}):
        a = _pred(_fit(_CORE, X, y, 4, **kw), X)
        b = _pred(_fit(_CORE + ",shexbp", X, y, 4, **kw), X)
        np.testing.assert_array_equal(a, b)
    a = _pred(_fit(_CORE, X, y, 4, mc="shex"), X)
    b = _pred(_fit(_CORE + ",shexbp", X, y, 4, mc="shex"), X)
    assert not np.array_equal(a, b)
    assert np.allclose(b.sum(axis=1), 1.0)


def test_sbtau_needs_bp_leaves_to_matter() -> None:
    # tau^2 feeds only the bp posterior: on the shared sketch (booster's Newton leaves) sbtau is a no-op.
    X, y = _data(n=600, k=4)
    a = _pred(_fit(_CORE, X, y, 4), X)
    b = _pred(_fit(_CORE + ",sbtau", X, y, 4), X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("k", "mc", "rep"),
    [(2, None, 3), (3, None, 1), (4, "shex", 2), (0, None, 3)],
)
def test_thread_and_run_determinism(k: int, mc: str | None, rep: int) -> None:
    X, y = _data(n=900, k=k, rep=rep)
    a = _pred(_fit(_ALL, X, y, k, mc=mc, n_jobs=1), X)
    b = _pred(_fit(_ALL, X, y, k, mc=mc, n_jobs=4), X)
    c = _pred(_fit(_ALL, X, y, k, mc=mc, n_jobs=4), X)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(b, c)
