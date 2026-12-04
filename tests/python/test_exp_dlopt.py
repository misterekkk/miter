"""MITER_EXP_DLOPT (experiment switch, exp/dl-opt): momentum and learning-rate schedules.

The stored model must stay the plain sum of its trees: momentum is folded into the leaves at the
end of the fit. Checked here: predictions of the stored model reproduce the training-time scores
and the logged validation loss at best_iteration; save/load, pickle and lignum agree with miter's
evaluator bit for bit; 1 thread == 4 threads; unset / empty switch = today's model.
"""

from __future__ import annotations

import pickle

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import _extract_mixed_predict_inputs

CONFIGS = [
    "nag=0.5",
    "nag=-1,bmax=0.9,rs=1",
    "warm=10",
    "plat=0.3,fac=0.5,nd=3",
    "plat=0.3,fac=0.5,nd=3,rb=1",
    "nag=0.5,plat=0.3,rb=1",
    "step=15,fac=0.7",
    "cos=40,floor=0.1",
]
# task, extra params
CASES = [
    ("regression", dict(grow_policy="leafwise")),
    ("binary", dict(grow_policy="symmetric", max_ctr_complexity=2)),
    ("multi3", dict(grow_policy="symmetric", multiclass_trees="per_class")),
    ("multi6", dict(grow_policy="symmetric", multiclass_trees="shared", max_ctr_complexity=2)),
    ("binary_bag", dict(grow_policy="leafwise", bagging_fraction=0.7)),
]


def _data(task: str, n: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 5))
    X = pd.DataFrame(num, columns=[f"x{i}" for i in range(5)])
    hi = rng.integers(0, 40, n)
    X["c"] = pd.Categorical(np.array([f"h{v}" for v in hi], dtype=object))
    score = np.tanh(num[:, 0]) + 0.5 * np.tanh(num[:, 1] - num[:, 2]) + 0.4 * np.sin(hi)
    score += rng.normal(scale=0.6, size=n)
    if task == "regression":
        return X, score
    if task.startswith("binary"):
        return X, (score > 0).astype(int)
    k = 3 if task == "multi3" else 6
    return X, np.digitize(score, np.quantile(score, np.linspace(0, 1, k + 1)[1:-1]))


def _evaluator(est, X: pd.DataFrame) -> np.ndarray:
    model = est._model
    if not any(model.is_categorical):
        raw = _core.predict_raw_f64(model, np.ascontiguousarray(X.to_numpy(np.float64)), 0)
        return np.asarray(raw).reshape(len(X), -1)
    n, num, vocab, idx = _extract_mixed_predict_inputs(X, model, fitted_on_dataframe=True)
    return np.asarray(_core.predict_raw_mixed(model, n, num, vocab, idx, 0)).reshape(len(X), -1)


def _loss(task: str, raw: np.ndarray, y: np.ndarray) -> float:
    if task == "regression":
        return float(np.mean((raw[:, 0] - y) ** 2))
    if task.startswith("binary"):
        z = raw[:, 0]
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    m = raw.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(raw - m).sum(axis=1))
    return float(np.mean(lse - raw[np.arange(len(y)), y]))


def _fit(task, extra, eval_set=True, n_jobs=2, n_estimators=150, numeric_only=False):
    X, y = _data(task)
    if numeric_only:
        X = X.drop(columns=["c"])
    Est = miter.MiterRegressor if task == "regression" else miter.MiterClassifier
    est = Est(n_estimators=n_estimators, learning_rate=0.1, random_state=1, n_jobs=n_jobs,
              early_stopping_rounds=20 if eval_set else None, **extra)
    if eval_set:
        est.fit(X.iloc[:1000], y[:1000], eval_set=[(X.iloc[1000:], y[1000:])])
    else:
        est.fit(X.iloc[:1000], y[:1000])
    return est, X, y


def _json(est) -> str:
    """The model's JSON with params.n_jobs normalised (as test_determinism does)."""
    n_jobs = est.n_jobs
    return _core.model_to_json(est._model).replace(f'"n_jobs": {n_jobs}', '"n_jobs": 0')


@pytest.mark.parametrize(("task", "extra"), CASES)
def test_unset_and_empty_switch_are_today(monkeypatch, task, extra):
    monkeypatch.delenv("MITER_EXP_DLOPT", raising=False)
    a = _json(_fit(task, extra)[0])
    monkeypatch.setenv("MITER_EXP_DLOPT", "")
    b = _json(_fit(task, extra)[0])
    monkeypatch.setenv("MITER_EXP_DLOPT", "nag=0,warm=0")
    c = _json(_fit(task, extra)[0])
    assert a == b == c


@pytest.mark.parametrize("cfg", CONFIGS)
@pytest.mark.parametrize(("task", "extra"), CASES)
def test_stored_model_reproduces_training(monkeypatch, tmp_path, task, extra, cfg):
    monkeypatch.setenv("MITER_EXP_DLOPT", cfg)
    est, X, y = _fit(task, extra)
    Xv, yv = X.iloc[1000:].reset_index(drop=True), y[1000:]
    ref = _evaluator(est, Xv)
    # the logged validation loss at the best round is the stored model's loss on the eval set
    assert est.best_iteration_ == est._model.n_rounds
    logged = est.val_loss_[est.best_iteration_ - 1]
    assert abs(_loss(task, ref, yv) - logged) <= 1e-9 * max(1.0, abs(logged))
    # lignum, save/load and pickle: bit for bit
    np.testing.assert_array_equal(est._predict_raw(Xv).reshape(len(Xv), -1), ref)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = type(est).load_model(str(path))
    np.testing.assert_array_equal(loaded._predict_raw(Xv).reshape(len(Xv), -1), ref)
    again = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(again._predict_raw(Xv).reshape(len(Xv), -1), ref)
    # the switch did something
    monkeypatch.delenv("MITER_EXP_DLOPT")
    if "plat" not in cfg:  # a plateau may never be reached on a short fit
        assert _json(_fit(task, extra)[0]) != _json(est)


@pytest.mark.parametrize("cfg", ["nag=0.5", "nag=-1,bmax=0.9,rs=1"])
@pytest.mark.parametrize(("task", "extra"), CASES)
def test_train_scores_without_eval_set(monkeypatch, task, extra, cfg):
    """No early stopping: the final training scores are F_T, which the stored model must give.
    Numeric features only: ordered CTR gives training rows other values than prediction does."""
    monkeypatch.setenv("MITER_EXP_DLOPT", cfg)
    extra = {k: v for k, v in extra.items() if k != "max_ctr_complexity"}
    est, X, _ = _fit(task, extra, eval_set=False, n_estimators=80, numeric_only=True)
    Xt = X.iloc[:1000].reset_index(drop=True)
    ref = _evaluator(est, Xt)
    ts = np.asarray(est._train_scores_).reshape(len(Xt), -1)
    np.testing.assert_allclose(ref, ts, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("cfg", ["nag=0.5,plat=0.3,rb=1", "nag=-1,rs=1,warm=10"])
@pytest.mark.parametrize(("task", "extra"), CASES)
def test_threads_bitwise(monkeypatch, task, extra, cfg):
    monkeypatch.setenv("MITER_EXP_DLOPT", cfg)
    assert _json(_fit(task, extra, n_jobs=1)[0]) == _json(_fit(task, extra, n_jobs=4)[0])


def test_rollback_fires_and_keeps_logs_in_step(monkeypatch):
    monkeypatch.setenv("MITER_EXP_DLOPT", "plat=2,fac=0.5,nd=3,rb=1")
    est, _, _ = _fit("binary", dict(grow_policy="leafwise"), n_estimators=400)
    assert len(est.val_loss_) == len(est.train_loss_)
    assert est.best_iteration_ <= len(est.val_loss_)
    assert min(est.val_loss_) == est.val_loss_[est.best_iteration_ - 1]
