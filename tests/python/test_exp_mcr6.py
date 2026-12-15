"""MITER_EXP_MCR6: the R6 multiclass engine MC_R6_damp (research switch, off by default;
notes/port_v4/MC_PORT.md). Tokens: fisher (A_FISHER_PROP depth), f3 (streaming sketch), b3 (basis
fix), ipi (coupled I_pi MAP), freeze (freeze fix), xmp (C rule), damp (kappa damping), b6 (damping
decay); all = every token. Checked: token parsing and dependencies, the engine fits K = 3/5/10 and
reports D and C, thread-count independence, determinism, single tokens act, and K = 2 (binary) is
untouched."""

from __future__ import annotations

import os
import re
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
    "MITER_EXP_BRD": (
        "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,pairall,"
        "catanova,paircat,catpool,catbin,catcomb,raw,hub"
    ),
}


@contextmanager
def _env(mcr6: str | None, **extra: str) -> Iterator[None]:
    keys = {**_ENV, **extra}
    if mcr6 is not None:
        keys["MITER_EXP_MCR6"] = mcr6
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


def _params(**kw: Any) -> dict[str, Any]:
    p: dict[str, Any] = dict(n_estimators=40, learning_rate=0.1, random_state=3, n_jobs=1,
                             early_stopping_rounds=None, lambda_l2=1.0)
    p.update(kw)
    return p


def _data(n: int, K: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    c = rng.integers(0, 8, n)
    z = X[:, 0] + 0.7 * X[:, 1] * (X[:, 2] > 0) + 0.4 * (c % 3) + 0.5 * rng.normal(size=n)
    y = np.digitize(z, np.quantile(z, np.arange(1, K) / K))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["c"] = pd.Categorical(c)
    return df, y


def _info(m: MiterClassifier) -> dict[str, float]:
    return {k: float(v) for k, v in re.findall(r"(D|C|gamma|kappa|dx|trees)=([-0-9.e+]+)", m.raw_info_)}


@pytest.mark.parametrize(("val", "msg"), [("bogus", "expected 0, all"), ("b6", "b6 needs damp")])
def test_bad_tokens(val: str, msg: str) -> None:
    X, y = _data(200, 3, 0)
    with _env(val), pytest.raises(ValueError, match=msg):
        MiterClassifier(**_params()).fit(X, y)


def test_needs_shex() -> None:
    X, y = _data(200, 3, 0)
    with _env("all", MITER_EXP_MC="0"), pytest.raises(ValueError, match="needs MITER_EXP_MC=shex"):
        MiterClassifier(**_params()).fit(X, y)


@pytest.mark.parametrize("K", [3, 5, 10])
def test_fits_and_reports(K: int) -> None:
    X, y = _data(900, K, K)
    with _env("all"):
        m = MiterClassifier(**_params()).fit(X, y)
    info = _info(m)
    assert m.raw_info_.startswith("mcr6 ")
    assert 1 <= m.raw_depth_ <= 8 and info["D"] == m.raw_depth_
    cmax = min(K - 1, int(np.ceil(np.log2(K - 1))) + 1)
    assert 1.0 <= info["C"] <= cmax
    assert info["trees"] == 40
    p = m.predict_proba(X)
    assert p.shape == (len(y), K)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    ll = -np.mean(np.log(p[np.arange(len(y)), y]))
    assert ll < np.log(K) - 0.1  # learns


def test_thread_independent_and_deterministic() -> None:
    X, y = _data(700, 5, 1)
    with _env("all"):
        p1 = MiterClassifier(**_params(n_jobs=1)).fit(X, y).predict_proba(X)
        p4 = MiterClassifier(**_params(n_jobs=4)).fit(X, y).predict_proba(X)
        p1b = MiterClassifier(**_params(n_jobs=1)).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(p1, p4)
    np.testing.assert_array_equal(p1, p1b)


# xmp is left out: R6's C = min(K - 1, ceil(log2 r)) with r <= K - 1 reaches K - 1 for K >= 3 only by
# rounding (r a hair above a power of two), so the R6 rotation fix almost never acts (MC_PORT.md).
@pytest.mark.parametrize("tok", ["fisher", "f3", "b3", "ipi", "freeze", "damp"])
def test_single_token_acts(tok: str) -> None:
    X, y = _data(800, 5, 2)
    if tok == "f3":  # the sketches differ only above 64 sketch columns (else both span all columns)
        rng = np.random.default_rng(9)
        X = pd.concat([X, pd.DataFrame(rng.normal(size=(800, 40)), columns=[f"w{i}" for i in range(40)])], axis=1)
    with _env("on"):
        b = MiterClassifier(**_params()).fit(X, y).predict_proba(X)
    with _env(tok):
        m = MiterClassifier(**_params()).fit(X, y).predict_proba(X)
    assert not np.array_equal(b, m)


def test_differs_from_default_multiclass() -> None:
    X, y = _data(600, 4, 3)
    with _env(None):
        b = MiterClassifier(**_params()).fit(X, y)
    with _env("all"):
        m = MiterClassifier(**_params()).fit(X, y)
    assert not np.array_equal(b.predict_proba(X), m.predict_proba(X))
    assert not str(getattr(b, "raw_info_", "")).startswith("mcr6")


def test_binary_untouched() -> None:
    X, y = _data(500, 2, 4)
    with _env(None):
        b = MiterClassifier(**_params()).fit(X, y).predict_proba(X)
    with _env("all"):
        m = MiterClassifier(**_params()).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(b, m)


def test_early_stopping_runs() -> None:
    X, y = _data(800, 4, 5)
    Xv, yv = _data(300, 4, 6)
    with _env("all"):
        m = MiterClassifier(**_params(n_estimators=300, early_stopping_rounds=10)).fit(X, y, eval_set=[(Xv, yv)])
    assert 1 <= m.best_iteration_ <= 300


def test_model_file_round_trip(tmp_path: Any) -> None:
    """An MCR6 model is a plain multiclass model: save_model / load_model predict the same."""
    X, y = _data(400, 5, 7)
    with _env("all"):
        m = MiterClassifier(**_params()).fit(X, y)
    m.save_model(str(tmp_path / "mc.json"))
    m2 = MiterClassifier.load_model(str(tmp_path / "mc.json"))
    np.testing.assert_array_equal(m.predict_proba(X), m2.predict_proba(X))


def test_full_v4_env_all_tasks() -> None:
    """The documented V4 env string (PORT_REPORT.md) fits every task type."""
    v4 = dict(MITER_EXP_L10="cf2,b1,b2,f1,f5", MITER_EXP_ESPICK="mcs", MITER_EXP_KEYED="auto")
    X, y = _data(300, 4, 8)
    Xv, yv = _data(120, 4, 9)
    with _env("all", **v4):
        mc = MiterClassifier(**_params(n_estimators=300, early_stopping_rounds=40)).fit(X, y, eval_set=[(Xv, yv)])
        b = MiterClassifier(**_params(n_estimators=300, early_stopping_rounds=40)).fit(
            X, (y > 1).astype(int), eval_set=[(Xv, (yv > 1).astype(int))]
        )
        r = MiterRegressor(**_params(n_estimators=300, early_stopping_rounds=40)).fit(
            X, y.astype(float), eval_set=[(Xv, yv.astype(float))]
        )
    assert "mcr6" in mc.raw_info_
    assert b.raw_depth_ >= 1 and r.raw_depth_ >= 1
    assert mc.best_iteration_metric_ == b.best_iteration_metric_ == r.best_iteration_metric_ == "mcs"
