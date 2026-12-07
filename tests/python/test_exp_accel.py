"""MITER_EXP_ACCEL (step acceleration within one fit, patience in travel): research switch, off by default."""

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

SWITCHES = ("MITER_EXP_ES", "MITER_EXP_STEP", "MITER_EXP_PROBE", "MITER_EXP_LADDER_TOP", "MITER_EXP_ESPICK",
            "MITER_EXP_ACCEL")


@contextmanager
def _env(**kv: str | None) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in SWITCHES}
    for k in SWITCHES:
        os.environ.pop(k, None)
    for k, v in kv.items():
        if v is not None:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _data(kind: str, n: int, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c"] = pd.Categorical(rng.integers(0, 6, size=n).astype(str))
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + 0.4 * (df["c"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 1.5 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 1.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc":  # 3 classes: one tree per class
        return df, np.digitize(s + 1.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    return df, np.digitize(s + 1.5 * rng.normal(size=n), [-1.0, -0.3, 0.3, 1.0]), MiterClassifier  # shared


KINDS = ["reg", "bin", "mc", "mc5"]


def _fit(kind: str, env: dict[str, str | None], n: int = 600, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    Xv, yv, _ = _data(kind, 300, seed=12)
    params: dict[str, Any] = dict(n_estimators=3000, random_state=3, n_jobs=1, early_stopping_rounds=40,
                                  learning_rate=0.05)
    params.update(kw)
    with _env(**env), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est(**params).fit(X, y, eval_set=[(Xv, yv)])


def _pred(m: Any, kind: str) -> np.ndarray:
    X, _, _ = _data(kind, 200, seed=13)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("es", [None, "pz0"])
def test_empty_window_is_today(kind: str, es: str | None) -> None:
    """win:A:A never runs at 2x: travel = rounds, so patience and pz0 are today's rules bit for bit."""
    base = _fit(kind, {"MITER_EXP_ES": es})
    for spec in ("0", "", "win:0:0", "win:50:50"):
        m = _fit(kind, {"MITER_EXP_ES": es, "MITER_EXP_ACCEL": spec})
        np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
        assert m.val_loss_ == base.val_loss_
        assert m.best_iteration_ == base.best_iteration_


@pytest.mark.parametrize("kind", KINDS)
def test_window_steps(kind: str) -> None:
    m = _fit(kind, {"MITER_EXP_ES": "pz0", "MITER_EXP_ACCEL": "win:20:60"})
    lr = np.asarray(m.step_lr_)
    assert len(lr) == m.step_rounds_
    # rounds 1..20 at 1x (travel 0..19), then 20 rounds at 2x (travel 20..58), then 1x
    assert np.all(lr[:20] == 0.05)
    assert np.all(lr[20:40] == 0.1)
    assert np.all(lr[40:] == 0.05)
    assert m.best_iteration_ <= m.step_rounds_


@pytest.mark.parametrize("kind", KINDS)
def test_sig_runs_and_starts_small(kind: str) -> None:
    m = _fit(kind, {"MITER_EXP_ES": "pz0", "MITER_EXP_ACCEL": "sig"})
    lr = np.asarray(m.step_lr_)
    assert np.all(lr[:10] == 0.05)  # the first block has no history: base step
    assert set(np.unique(lr)) <= {0.05, 0.1}
    assert 0 <= m.accel_fast_blocks_ <= m.accel_blocks_
    # blocks end every 10 travel: travel = sum(lr) / base
    travel = int(round(lr.sum() / 0.05))
    # one decision per block end, except a block end on the round the fit stopped
    assert travel // 10 - 1 <= m.accel_blocks_ <= travel // 10
    assert np.isfinite(_pred(m, kind)).all()


def test_sig_is_deterministic() -> None:
    a = _fit("bin", {"MITER_EXP_ES": "pz0", "MITER_EXP_ACCEL": "sig"})
    b = _fit("bin", {"MITER_EXP_ES": "pz0", "MITER_EXP_ACCEL": "sig"})
    np.testing.assert_array_equal(_pred(a, "bin"), _pred(b, "bin"))


def test_patience_in_travel() -> None:
    """At 2x all the way, the wait after the best round is half as many rounds (same travel)."""
    m1 = _fit("reg", {"MITER_EXP_ACCEL": "win:0:100000000"}, early_stopping_rounds=40)
    best = m1.best_iteration_
    assert m1.step_rounds_ - best == 20 or m1.step_rounds_ == 3000


def test_no_validation_set_is_inert() -> None:
    X, y, est = _data("bin", 400)
    with _env(MITER_EXP_ACCEL="sig"):
        m = est(n_estimators=50, random_state=3, n_jobs=1).fit(X, y)
    with _env():
        b = est(n_estimators=50, random_state=3, n_jobs=1).fit(X, y)
    np.testing.assert_array_equal(m.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("bad", ["1", "sig2", "win:5:10", "win:20:10", "win:-10:10", "win:10", "win:a:b"])
def test_bad_values_raise(bad: str) -> None:
    with pytest.raises(ValueError, match="MITER_EXP_ACCEL"):
        _fit("bin", {"MITER_EXP_ACCEL": bad}, n=100)


@pytest.mark.parametrize("other", [{"MITER_EXP_PROBE": "4"}, {"MITER_EXP_STEP": "ladder"}])
def test_not_with_probe_or_ladder(other: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="MITER_EXP_ACCEL"):
        _fit("bin", {"MITER_EXP_ACCEL": "sig", **other}, n=100)
