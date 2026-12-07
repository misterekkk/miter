"""MITER_EXP_PROBE=k (look-ahead search of the patience window) and MITER_EXP_STEP=ladder (descending,
warm-started step ladder): research switches, off by default."""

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

SWITCHES = ("MITER_EXP_ES", "MITER_EXP_STEP", "MITER_EXP_PROBE", "MITER_EXP_LADDER_TOP", "MITER_EXP_ESPICK")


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
                                  learning_rate=0.1)
    params.update(kw)
    with _env(**env), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est(**params).fit(X, y, eval_set=[(Xv, yv)])


def _pred(m: Any, kind: str) -> np.ndarray:
    X, _, _ = _data(kind, 200, seed=13)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_off_is_unchanged(kind: str) -> None:
    base = _fit(kind, {})
    for env in ({"MITER_EXP_PROBE": "0"}, {"MITER_EXP_PROBE": ""}, {"MITER_EXP_LADDER_TOP": "4"}):
        m = _fit(kind, env)
        np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
        assert m.val_loss_ == base.val_loss_
        assert not hasattr(m, "step_rounds_") and not hasattr(m, "probe_count_")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("es", [None, "pz0"])
@pytest.mark.parametrize("pv", ["4", "z4", "e4"])
def test_probe_keeps_todays_path_and_can_only_stop_earlier(kind: str, es: str | None, pv: str) -> None:
    base = _fit(kind, {"MITER_EXP_ES": es})
    m = _fit(kind, {"MITER_EXP_ES": es, "MITER_EXP_PROBE": pv})
    assert m.probe_count_ >= 1
    assert m.probe_found_ + m.probe_inconclusive_ <= m.probe_count_
    if pv == "4":
        assert m.probe_inconclusive_ == 0
    # Every kept round is today's round (a rollback replays today's rounds exactly): the model is
    # today's model cut at the same or an earlier best round.
    b = m.best_iteration_
    assert b <= base.best_iteration_
    assert m.val_loss_[:b] == base.val_loss_[:b]
    # (Rounds trained are not bounded by today's: with ES=pz0 a probe can run past the round where
    # today's pz0 window stop fires, because pz0 is not evaluated on probe rounds.)
    if b == base.best_iteration_:
        np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
    if m.probe_found_ + m.probe_inconclusive_ == 0 and es is None:
        assert m.step_rounds_ <= len(base.val_loss_)


@pytest.mark.parametrize("kind", KINDS)
def test_probe_z_stops_no_earlier_than_probe(kind: str) -> None:
    # z mode stops only where the plain probe stops too (and the end is significantly worse); an
    # inconclusive probe rolls back and the fit goes on at its own step, as today.
    base = _fit(kind, {})
    p = _fit(kind, {"MITER_EXP_PROBE": "4"})
    z = _fit(kind, {"MITER_EXP_PROBE": "z4"})
    assert p.best_iteration_ <= z.best_iteration_ <= base.best_iteration_
    if z.probe_inconclusive_ == 0:
        assert z.val_loss_ == p.val_loss_ and z.step_rounds_ == p.step_rounds_


def test_probe_z_inconclusive_with_a_flat_tail() -> None:
    # Tiny step: the probe's end is within noise of the best round, so a z probe never stops
    # the fit; it ends by today's rule, with today's best round.
    base = _fit("reg", {}, learning_rate=0.002, n_estimators=400)
    z = _fit("reg", {"MITER_EXP_PROBE": "z4"}, learning_rate=0.002, n_estimators=400)
    assert z.best_iteration_ == base.best_iteration_
    np.testing.assert_array_equal(_pred(base, "reg"), _pred(z, "reg"))


def test_probe_rounds_follow_the_patience_window() -> None:
    # Patience 40, k = 4: 10 rounds at the fit's step, then ceil(30 / 4) = 8 at 4x; a probe that finds
    # nothing stops the fit 18 rounds after the best (today: 40).
    base = _fit("reg", {})
    m = _fit("reg", {"MITER_EXP_PROBE": "4"})
    if m.probe_found_ == 0:
        assert len(base.val_loss_) == base.best_iteration_ + 40
        assert m.step_rounds_ == m.best_iteration_ + 10 + 8
        assert len(m.val_loss_) == m.step_rounds_


@pytest.mark.parametrize("kind,seed", [("bin", 11), ("mc5", 9)])
def test_probe_rollback_replays_todays_rounds(kind: str, seed: int) -> None:
    # Settings where a probe finds a new best: the fit rolls back and goes on at its own step,
    # replaying exactly the rounds today's fit trains (same numbering, scores restored), at any
    # thread count; the returned model's validation loss is the recorded one of its best round.
    X, y, est = _data(kind, 600, seed=20 + seed)
    Xv, yv, _ = _data(kind, 300, seed=40 + seed)
    kw: dict[str, Any] = dict(n_estimators=3000, random_state=seed, early_stopping_rounds=60, learning_rate=0.05)
    with _env(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = est(n_jobs=1, **kw).fit(X, y, eval_set=[(Xv, yv)])
    ms = []
    for nj in (1, 4):
        with _env(MITER_EXP_PROBE="4"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ms.append(est(n_jobs=nj, **kw).fit(X, y, eval_set=[(Xv, yv)]))
    m = ms[0]
    assert m.probe_found_ >= 1
    assert m.step_rounds_ > len(m.val_loss_)  # rolled-back rounds were trained, not kept
    np.testing.assert_array_equal(m.predict_proba(Xv), ms[1].predict_proba(Xv))
    assert m.val_loss_ == ms[1].val_loss_ and m.step_rounds_ == ms[1].step_rounds_
    b = m.best_iteration_
    assert b <= base.best_iteration_ and m.val_loss_[:b] == base.val_loss_[:b]
    p = np.clip(m.predict_proba(Xv), 1e-15, 1.0)
    ll = float(-np.mean(np.log(p[np.arange(len(yv)), yv])))
    assert ll == pytest.approx(m.val_loss_[b - 1], rel=1e-6)


@pytest.mark.parametrize("kind", ["bin", "mc5"])
def test_probe_round_trip_and_composes_with_refit_and_aucpick(kind: str, tmp_path: Any) -> None:
    m = _fit(kind, {"MITER_EXP_PROBE": "4", "MITER_EXP_ES": "pz0", "MITER_EXP_STEP": "refit"})
    f = tmp_path / "m.json"
    m.save_model(str(f))
    m2 = (MiterRegressor if kind == "reg" else MiterClassifier).load_model(str(f))
    np.testing.assert_array_equal(_pred(m, kind), _pred(m2, kind))
    m3 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(_pred(m, kind), _pred(m3, kind))
    if kind == "bin":
        a = _fit(kind, {"MITER_EXP_PROBE": "4", "MITER_EXP_ESPICK": "auc"})
        assert a.best_iteration_ <= len(a.val_loss_)
        assert len(a.val_auc_) == len(a.val_loss_)


@pytest.mark.parametrize("kind", KINDS)
def test_ladder_descends_to_the_base_step(kind: str) -> None:
    m = _fit(kind, {"MITER_EXP_STEP": "ladder"}, learning_rate=0.05)
    lr = np.asarray(m.step_lr_)
    assert len(lr) == len(m.val_loss_)
    assert lr[0] == pytest.approx(0.4)
    assert set(np.round(np.unique(lr), 12)) <= {0.05, 0.1, 0.2, 0.4}
    assert (np.diff(lr) <= 0).all()  # never up
    assert m.step_rounds_ >= len(m.val_loss_)
    m4 = _fit(kind, {"MITER_EXP_STEP": "ladder", "MITER_EXP_LADDER_TOP": "2"}, learning_rate=0.05)
    assert m4.step_lr_[0] == pytest.approx(0.1)


@pytest.mark.parametrize("var,val", [("MITER_EXP_PROBE", "1"), ("MITER_EXP_PROBE", "x"),
                                     ("MITER_EXP_PROBE", "z1"), ("MITER_EXP_PROBE", "z"),
                                     ("MITER_EXP_PROBE", "e2"), ("MITER_EXP_PROBE", "e5"),
                                     ("MITER_EXP_LADDER_TOP", "3"), ("MITER_EXP_STEP", "ladders")])
def test_bad_values_raise(var: str, val: str) -> None:
    env = {var: val}
    if var == "MITER_EXP_LADDER_TOP":
        env["MITER_EXP_STEP"] = "ladder"
    with pytest.raises(ValueError, match=var):
        _fit("reg", env, n_estimators=5)


@pytest.mark.parametrize("kind,seed", [("bin", 11), ("mc5", 9), ("reg", 11)])
def test_probe_e_two_scale_replays_todays_rounds(kind: str, seed: int) -> None:
    # e mode: a rollback (significant improvement ahead, or a stage-2 path with a new best) replays
    # today's rounds; a stop cuts at today's best round or an earlier one; deterministic over threads.
    X, y, est = _data(kind, 600, seed=20 + seed)
    Xv, yv, _ = _data(kind, 300, seed=40 + seed)
    kw: dict[str, Any] = dict(n_estimators=3000, random_state=seed, early_stopping_rounds=60, learning_rate=0.05)
    with _env(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = est(n_jobs=1, **kw).fit(X, y, eval_set=[(Xv, yv)])
    ms = []
    for nj in (1, 4):
        with _env(MITER_EXP_PROBE="e4"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ms.append(est(n_jobs=nj, **kw).fit(X, y, eval_set=[(Xv, yv)]))
    m = ms[0]
    assert m.probe_count_ >= 1
    assert m.val_loss_ == ms[1].val_loss_ and m.step_rounds_ == ms[1].step_rounds_
    b = m.best_iteration_
    assert b <= base.best_iteration_ and m.val_loss_[:b] == base.val_loss_[:b]
    if b == base.best_iteration_:
        np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
