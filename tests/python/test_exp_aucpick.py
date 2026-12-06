"""MITER_EXP_ESPICK=auc: a binary fit keeps the round with the best validation AUC (stop unchanged)."""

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
from sklearn.metrics import roc_auc_score

SWITCHES = ("MITER_EXP_ESPICK", "MITER_EXP_ES", "MITER_EXP_STEP", "MITER_EXP_STEP_LOG")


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


def _data(kind: str, n: int, seed: int = 11, noise: float = 0.8) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c"] = pd.Categorical(rng.integers(0, 6, size=n).astype(str))
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + 0.4 * (df["c"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 0.5 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + noise * rng.normal(size=n) > 0).astype(int), MiterClassifier
    return df, np.digitize(s + noise * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier


def _fit(kind: str, env: dict[str, str | None], n: int = 1200, yv: Any = None, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    Xv, yv0, _ = _data(kind, 400, seed=12)
    params: dict[str, Any] = dict(n_estimators=300, random_state=3, n_jobs=1, early_stopping_rounds="adaptive")
    params.update(kw)
    with _env(**env), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est(**params).fit(X, y, eval_set=[(Xv, yv0 if yv is None else yv)])


def _pred(m: Any, kind: str) -> np.ndarray:
    X, _, _ = _data(kind, 300, seed=13)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


def _first_argmax(a: list[float]) -> int:
    """1-based round of the first maximum of a (NaN ignored)."""
    v = np.asarray(a, dtype=np.float64)
    return int(np.nanargmax(v)) + 1


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_off_is_unchanged(kind: str) -> None:
    base = _fit(kind, {})
    for val in ("0", ""):
        m = _fit(kind, {"MITER_EXP_ESPICK": val})
        np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
        assert m.val_loss_ == base.val_loss_ and m.best_iteration_ == base.best_iteration_
        assert not hasattr(m, "best_iteration_metric_") and not hasattr(m, "val_auc_")


@pytest.mark.parametrize("kind,metric", [("reg", "l2"), ("mc", "logloss")])
def test_noop_outside_binary(kind: str, metric: str) -> None:
    base = _fit(kind, {})
    m = _fit(kind, {"MITER_EXP_ESPICK": "auc"})
    np.testing.assert_array_equal(_pred(base, kind), _pred(m, kind))
    assert m.best_iteration_ == base.best_iteration_
    assert m.best_iteration_metric_ == metric and m.val_auc_ == []


def test_without_validation_nothing_is_chosen() -> None:
    X, y, _ = _data("bin", 600)
    with _env(MITER_EXP_ESPICK="auc"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MiterClassifier(n_estimators=30, n_jobs=1).fit(X, y)
    assert m.best_iteration_ == 30 and m.best_iteration_metric_ is None and m.val_auc_ == []


def test_on_keeps_the_argmax_auc_round_with_the_same_stop() -> None:
    base = _fit("bin", {})
    m = _fit("bin", {"MITER_EXP_ESPICK": "auc"})
    # The stop is unchanged: the same rounds were trained and scored.
    assert m.val_loss_ == base.val_loss_
    assert len(m.val_auc_) == len(m.val_loss_)
    assert m.best_iteration_metric_ == "auc"
    assert m.best_iteration_ == _first_argmax(m.val_auc_)
    # The recorded AUC is the exact AUC of the kept model's validation predictions.
    Xv, yv, _ = _data("bin", 400, seed=12)
    for r in (1, m.best_iteration_ // 2 or 1, m.best_iteration_):
        p = m.predict_proba(Xv, num_iteration=r)[:, 1]
        assert m.val_auc_[r - 1] == pytest.approx(roc_auc_score(yv, p), abs=1e-12)


def test_hand_made_case_where_auc_and_logloss_disagree() -> None:
    # Label noise on 400 rows: the best validation log-loss (round 54) and the best ranking of the
    # validation rows (round 47) are different rounds.
    X, y, _ = _data("bin", 400, seed=21, noise=1.0)
    Xv, yv, _ = _data("bin", 300, seed=22, noise=1.0)
    kw: dict[str, Any] = dict(n_estimators=400, random_state=1, n_jobs=1, learning_rate=0.1, early_stopping_rounds=40)
    with _env(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = MiterClassifier(**kw).fit(X, y, eval_set=[(Xv, yv)])
        # The same trees without early stopping (validation does not change training).
        full = MiterClassifier(**{**kw, "n_estimators": len(base.val_loss_), "early_stopping_rounds": None}).fit(X, y)
    with _env(MITER_EXP_ESPICK="auc"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MiterClassifier(**kw).fit(X, y, eval_set=[(Xv, yv)])
    aucs = [roc_auc_score(yv, full.predict_proba(Xv, num_iteration=r)[:, 1]) for r in range(1, full.best_iteration_ + 1)]
    want = _first_argmax(aucs)
    assert want != base.best_iteration_  # the hand-made case: the two metrics pick different rounds
    assert m.best_iteration_ == want and m.best_iteration_metric_ == "auc"
    np.testing.assert_array_equal(m.predict_proba(Xv), full.predict_proba(Xv, num_iteration=want))
    np.testing.assert_allclose(np.asarray(m.val_auc_), aucs, rtol=0, atol=1e-12)


def test_single_class_validation_falls_back_to_logloss() -> None:
    Xv, _, _ = _data("bin", 400, seed=12)
    base = _fit("bin", {}, yv=np.zeros(len(Xv), dtype=int))
    m = _fit("bin", {"MITER_EXP_ESPICK": "auc"}, yv=np.zeros(len(Xv), dtype=int))
    assert m.best_iteration_metric_ == "logloss"
    assert m.best_iteration_ == base.best_iteration_
    assert np.isnan(m.val_auc_).all()
    np.testing.assert_array_equal(_pred(base, "bin"), _pred(m, "bin"))


def test_composes_with_pz0() -> None:
    pz = _fit("bin", {"MITER_EXP_ES": "pz0"}, n_estimators=2000, learning_rate=0.2)
    m = _fit("bin", {"MITER_EXP_ES": "pz0", "MITER_EXP_ESPICK": "auc"}, n_estimators=2000, learning_rate=0.2)
    assert m.val_loss_ == pz.val_loss_  # pz0's stop is unchanged
    assert len(m.val_loss_) < 2000
    assert m.best_iteration_ == _first_argmax(m.val_auc_) and m.best_iteration_metric_ == "auc"


def test_refit_picks_on_the_refit_curve() -> None:
    # 60 rounds of a strong signal at lr 0.05: still improving at the limit, so STEP=refit refits at 0.1.
    X, y, _ = _data("bin", 3000, noise=0.3)
    Xv, yv, _ = _data("bin", 800, seed=12, noise=0.3)
    kw: dict[str, Any] = dict(n_estimators=60, random_state=1, n_jobs=1, early_stopping_rounds=10)
    with _env(MITER_EXP_STEP="refit", MITER_EXP_ESPICK="auc"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MiterClassifier(**kw).fit(X, y, eval_set=[(Xv, yv)])
    with _env(MITER_EXP_ESPICK="auc"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twice = MiterClassifier(**{**kw, "learning_rate": 0.1}).fit(X, y, eval_set=[(Xv, yv)])
    assert m.step_refit_
    assert m.val_auc_ == twice.val_auc_ and m.best_iteration_ == twice.best_iteration_
    assert m.best_iteration_ == _first_argmax(m.val_auc_)
    np.testing.assert_array_equal(m.predict_proba(Xv), twice.predict_proba(Xv))


def test_thread_count_independent_and_round_trip(tmp_path: Any) -> None:
    env = {"MITER_EXP_ESPICK": "auc", "MITER_EXP_ES": "pz0"}
    m1 = _fit("bin", env, n_jobs=1)
    m4 = _fit("bin", env, n_jobs=4)
    np.testing.assert_array_equal(_pred(m1, "bin"), _pred(m4, "bin"))
    assert m1.val_auc_ == m4.val_auc_ and m1.best_iteration_ == m4.best_iteration_
    f = tmp_path / "m.json"
    m1.save_model(str(f))
    m2 = MiterClassifier.load_model(str(f))
    np.testing.assert_array_equal(_pred(m1, "bin"), _pred(m2, "bin"))
    assert m2.best_iteration_ == m1.best_iteration_
    m3 = pickle.loads(pickle.dumps(m1))
    np.testing.assert_array_equal(_pred(m1, "bin"), _pred(m3, "bin"))
    assert m3.best_iteration_ == m1.best_iteration_ and m3.best_iteration_metric_ == "auc"


def test_bad_value_raises() -> None:
    with pytest.raises(ValueError, match="MITER_EXP_ESPICK"):
        _fit("bin", {"MITER_EXP_ESPICK": "logloss"}, n_estimators=5)
    with pytest.raises(ValueError, match="MITER_EXP_ESPICK"):
        _fit("mc", {"MITER_EXP_ESPICK": "1"}, n_estimators=5)
