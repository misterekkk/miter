"""MITER_EXP_ES=pz0 (paired-window early stop + round-limit signal) and MITER_EXP_STEP=snr (adaptive model step)."""

from __future__ import annotations

import os
import pickle
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

SWITCHES = ("MITER_EXP_ES", "MITER_EXP_STEP", "MITER_EXP_STEP_LOG", "MITER_EXP_A2")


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
        return df, s + 0.5 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.8 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc":  # 3 classes: one tree per class
        return df, np.digitize(s + 0.8 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    return df, np.digitize(s + 0.8 * rng.normal(size=n), [-1.0, -0.3, 0.3, 1.0]), MiterClassifier  # shared


KINDS = ["reg", "bin", "mc", "mc5"]


def _fit(kind: str, env: dict[str, str | None], n: int = 1200, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    Xv, yv, _ = _data(kind, 400, seed=12)
    params: dict[str, Any] = dict(n_estimators=300, random_state=3, n_jobs=1, early_stopping_rounds="adaptive")
    params.update(kw)
    with _env(**env), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est(**params).fit(X, y, eval_set=[(Xv, yv)])


def _pred(m: Any, kind: str) -> np.ndarray:
    X, _, _ = _data(kind, 300, seed=13)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_off_is_unchanged(kind: str) -> None:
    base = _fit(kind, {})
    for env in ({"MITER_EXP_ES": "0"}, {"MITER_EXP_STEP": "0"}, {"MITER_EXP_ES": "", "MITER_EXP_STEP": ""}):
        m = _fit(kind, env)
        np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
        assert m.val_loss_ == base.val_loss_
        assert not hasattr(m, "limit_improvement_z_") and not hasattr(m, "step_lr_")


@pytest.mark.parametrize("kind", KINDS)
def test_step_log_alone_does_not_change_the_model(kind: str, tmp_path: Any) -> None:
    base = _fit(kind, {})
    log = tmp_path / "step.log"
    m = _fit(kind, {"MITER_EXP_STEP_LOG": str(log)})
    np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
    rows = [line.split() for line in log.read_text().splitlines()]
    assert len(rows) == len(m.val_loss_)
    sig = np.array([float(r[2]) for r in rows])
    tot = np.array([float(r[3]) for r in rows])
    assert (tot >= 0).all() and (sig <= tot + 1e-9).all() and tot.max() > 0


@pytest.mark.parametrize("kind", KINDS)
def test_pz0_stops_no_later_and_keeps_the_best_round(kind: str) -> None:
    base = _fit(kind, {})
    m = _fit(kind, {"MITER_EXP_ES": "pz0"})
    # Same rounds while both run; pz0 can only stop earlier; the model is cut at the best round so far.
    assert len(m.val_loss_) <= len(base.val_loss_)
    assert m.val_loss_ == base.val_loss_[: len(m.val_loss_)]
    assert m.val_loss_[m.best_iteration_ - 1] <= min(m.val_loss_) + 1e-12


def test_pz0_limit_signal_warns_when_still_improving() -> None:
    # 60 rounds of a strong signal at lr 0.05: the loss still falls clearly at the limit.
    with pytest.warns(UserWarning, match="still improving significantly"):
        X, y, _ = _data("reg", 2000)
        Xv, yv, _ = _data("reg", 600, seed=12)
        with _env(MITER_EXP_ES="pz0"):
            m = MiterRegressor(n_estimators=60, random_state=1, n_jobs=1, early_stopping_rounds=10).fit(
                X, y, eval_set=[(Xv, yv)]
            )
    assert m.still_improving_at_limit_ and m.limit_improvement_z_ > 1.96
    # A fit that early-stops has no limit signal.
    m2 = _fit("reg", {"MITER_EXP_ES": "pz0"}, n_estimators=5000, learning_rate=0.3)
    assert len(m2.val_loss_) < 5000
    assert np.isnan(m2.limit_improvement_z_) and not m2.still_improving_at_limit_


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("a2", [None, "1"])
def test_step_changes_lr_within_bounds_and_composes_with_a2(kind: str, a2: str | None) -> None:
    ref = _fit(kind, {"MITER_EXP_A2": a2})
    m = _fit(kind, {"MITER_EXP_STEP": "snr", "MITER_EXP_A2": a2})
    lr = np.asarray(m.step_lr_)
    assert len(lr) == len(m.val_loss_)
    assert lr[0] == 0.05
    assert (lr <= 0.1 + 1e-15).all() and (lr >= 0.05 / 16 - 1e-15).all()
    assert set(np.unique(lr)) <= {0.05 * 2.0**k for k in range(-4, 2)}
    assert len(set(lr)) > 1  # it moved
    assert not np.array_equal(_pred(ref, kind), _pred(m, kind))


@pytest.mark.parametrize("kind", ["reg", "mc5"])
def test_step_and_es_thread_count_independent_and_round_trip(kind: str, tmp_path: Any) -> None:
    env = {"MITER_EXP_STEP": "snr", "MITER_EXP_ES": "pz0", "MITER_EXP_A2": "1"}
    m1 = _fit(kind, env, n_jobs=1)
    m4 = _fit(kind, env, n_jobs=4)
    np.testing.assert_array_equal(_pred(m1, kind), _pred(m4, kind))
    assert m1.val_loss_ == m4.val_loss_ and m1.step_lr_ == m4.step_lr_
    f = tmp_path / "m.json"
    m1.save_model(str(f))
    m2 = (MiterRegressor if kind == "reg" else MiterClassifier).load_model(str(f))
    np.testing.assert_array_equal(_pred(m1, kind), _pred(m2, kind))
    m3 = pickle.loads(pickle.dumps(m1))
    np.testing.assert_array_equal(_pred(m1, kind), _pred(m3, kind))


@pytest.mark.parametrize("var,val", [("MITER_EXP_ES", "pz1"), ("MITER_EXP_STEP", "2"), ("MITER_EXP_STEP", "up")])
def test_bad_values_raise(var: str, val: str) -> None:
    with pytest.raises(ValueError, match=var):
        _fit("reg", {var: val}, n_estimators=5)


def test_refit_doubles_lr_only_when_still_improving_at_the_limit() -> None:
    X, y, _ = _data("reg", 2000)
    Xv, yv, _ = _data("reg", 600, seed=12)
    kw: dict[str, Any] = dict(n_estimators=60, random_state=1, n_jobs=1, early_stopping_rounds=10)
    with _env():
        base = MiterRegressor(**kw).fit(X, y, eval_set=[(Xv, yv)])
    with _env(MITER_EXP_STEP="refit"):
        m = MiterRegressor(**kw).fit(X, y, eval_set=[(Xv, yv)])
    with _env():
        twice = MiterRegressor(**{**kw, "learning_rate": 0.1}).fit(X, y, eval_set=[(Xv, yv)])
    assert m.step_refit_ and m.step_first_limit_z_ > 1.96
    assert m.learning_rate == 0.05  # the estimator parameter is unchanged
    np.testing.assert_array_equal(m.predict(Xv), twice.predict(Xv))
    assert not np.array_equal(m.predict(Xv), base.predict(Xv))
    # A fit that early-stops is kept as it is.
    with _env(MITER_EXP_STEP="refit"):
        e = _fit("reg", {"MITER_EXP_STEP": "refit"}, n_estimators=5000, learning_rate=0.3)
    e0 = _fit("reg", {}, n_estimators=5000, learning_rate=0.3)
    assert not e.step_refit_
    np.testing.assert_array_equal(_pred(e, "reg"), _pred(e0, "reg"))
