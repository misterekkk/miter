"""MITER_EXP_BRD=catanova / paircat / ctrbrd (research switches, off by default; notes/miter_v2/PORT_CAT.md): the
BRD v2.1 categorical pieces 4b (ANOVA-EB with Gemini's fix A2), the (num, cat) and (cat, cat) pair screen, and 4c
(CTR in wy's -ln p currency). The statistics' parity with the prototype is a gtest (tests/cpp/test_exp_cat.cpp,
test_exp_paircat.cpp); here: the tokens' checks, that each acts, and thread-count independence."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_SMALLH": "1",
}
_CORE = "units,phi,core,pair,catfix"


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


def _data(kind: str, n: int = 1500, seed: int = 0, k: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    df = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
    f = 0.9 * x[:, 0]
    if kind == "real":
        c = rng.integers(0, 8, n)
        f = f + np.array([0.8, -0.6, 0.0, 0.7, -0.8, 0.1, 0.6, -0.5])[c]
        df["c8"] = pd.Categorical(c)
        df["c60"] = pd.Categorical(rng.integers(0, 60, n))
    elif kind == "xorcat":
        a = rng.integers(0, 6, n)
        b = rng.integers(0, 6, n)
        f = 0.4 * x[:, 0] + 1.2 * np.where((a % 2) == (b % 2), 1.0, -1.0)
        df["ca"] = pd.Categorical(a)
        df["cb"] = pd.Categorical(b)
    elif kind == "hcsig":
        c = rng.integers(0, 150, n)
        f = f + np.random.default_rng(seed + 99).normal(0.0, 0.8, 150)[c]
        df["c150"] = pd.Categorical(c)
    else:
        raise ValueError(kind)
    if k == 2:
        y = (rng.random(n) < 1.0 / (1.0 + np.exp(-f))).astype(int)
    else:
        y = np.digitize(f + rng.normal(0.0, 0.5, n), np.quantile(f, np.linspace(0, 1, k + 1)[1:-1]))
    return df, y


def _fit(brd: str, X: Any, y: Any, **kw: Any) -> MiterClassifier:
    params: dict[str, Any] = dict(n_estimators=30, max_depth=6, random_state=1, n_jobs=1, early_stopping_rounds=None,
                                  grow_policy="symmetric")
    params.update(kw)
    m = MiterClassifier(**params)
    with _env({**_BASE, "MITER_EXP_BRD": brd}):
        m.fit(X, y)
    return m


@pytest.mark.parametrize(("brd", "msg"), [("units,catanova", "catanova needs wy"),
                                          ("units,core,paircat", "paircat needs pair"),
                                          ("units,ctrbrd", "ctrbrd needs wy")])
def test_needs(brd: str, msg: str) -> None:
    X, y = _data("real", 200)
    with pytest.raises(ValueError, match=msg):
        _fit(brd, X, y, n_estimators=2)


@pytest.mark.parametrize(("kind", "tok", "kw"), [("real", "catanova", {"max_ctr_complexity": 0}),
                                                 ("xorcat", "catanova,paircat", {"max_ctr_complexity": 0}),
                                                 ("hcsig", "ctrbrd", {})])
def test_tokens_act(kind: str, tok: str, kw: dict[str, Any]) -> None:
    X, y = _data(kind)
    base = _CORE + (",catanova" if tok == "catanova,paircat" else "")
    a = _fit(base, X, y, **kw).predict_proba(X)
    b = _fit(_CORE + "," + tok, X, y, **kw).predict_proba(X)
    assert not np.array_equal(a, b)


def test_catanova_finds_real_signal() -> None:
    """The 8-level effect is split on; the 60-level noise column gets fewer splits than the signal column."""
    X, y = _data("real", 3000)
    m = _fit(_CORE + ",catanova", X, y, n_estimators=60, max_ctr_complexity=0)
    imp = dict(zip(X.columns, m.feature_importances_, strict=True))
    assert imp["c8"] > 0
    assert imp["c60"] < imp["c8"]


@pytest.mark.parametrize("k", [2, 3])
def test_thread_count_independent(k: int) -> None:
    X, y = _data("real", 3000, seed=3, k=k)
    tok = _CORE + ",catanova,paircat,ctrbrd"
    a = _fit(tok, X, y, n_jobs=1).predict_proba(X)
    b = _fit(tok, X, y, n_jobs=4).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_ctrbrd_multiclass_shared_sketch_runs() -> None:
    """The shared multiclass sketch has no CTR sign (sign_known = false): the gate is skipped, the fit runs."""
    X, y = _data("hcsig", 1500, k=4)
    m = _fit(_CORE + ",ctrbrd", X, y, multiclass_trees="shared")
    p = m.predict_proba(X)
    assert p.shape == (1500, 4)
    assert np.all(np.isfinite(p))
