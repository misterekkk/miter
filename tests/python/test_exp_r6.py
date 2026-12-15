"""R6 port (research switches, off by default; notes/port_v4/PORT_REPORT.md).

MITER_EXP_BRD=raw (RELAY RAW per-fit depth), hub (one Huber step in the regression leaf), f8 (pooled catanova
Q_a at every R), MITER_EXP_L10 (JOIN kernel blend for small data, Python estimator) and MITER_EXP_ESPICK=mcs (the
ES_MCS kept round). Checked here: token dependencies, the switches act, raw is thread-count independent and stays
shallow on noise, L10 accepts on a smooth signal and survives pickle, and the mcs pick replays the rule in numpy."""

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

_ENV = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_MC": "shex",
}
_BASE = (
    "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,pairall,"
    "catanova,paircat,catpool,catbin,catcomb"
)


@contextmanager
def _env(brd: str, **extra: str) -> Iterator[None]:
    keys = {**_ENV, "MITER_EXP_BRD": brd, **extra}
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
    p: dict[str, Any] = dict(n_estimators=60, learning_rate=0.05, random_state=3, n_jobs=1,
                             early_stopping_rounds=None, lambda_l2=1.0)
    p.update(kw)
    return p


def _binary(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    c = rng.integers(0, 12, n)
    z = 1.2 * X[:, 0] + 0.8 * (X[:, 1] > 0) * (X[:, 2] > 0) + 0.5 * (c % 3 == 0)
    y = (z + rng.logistic(size=n) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["c"] = pd.Categorical(c)
    return df, y


def _regression(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    c = rng.integers(0, 6, n)
    y = 2 * X[:, 0] + X[:, 1] * X[:, 2] + 0.7 * c + rng.standard_t(3, n)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    df["c"] = pd.Categorical(c)
    return df, y


@pytest.mark.parametrize(("brd", "msg"), [("raw", "raw needs wy"), ("units,raw2", "raw"),
                                          ("units,phi,hub,wy", "hub needs bp"), ("units,phi,core,f8", "f8 needs catanova")])
def test_token_dependencies(brd: str, msg: str) -> None:
    X, y = _regression(200, 0)
    with _env(brd), pytest.raises(ValueError, match=msg):
        MiterRegressor(**_params()).fit(X, y)


def test_raw_selects_depth_and_logs() -> None:
    X, y = _binary(600, 1)
    with _env(_BASE + ",raw"):
        m = MiterClassifier(**_params()).fit(X, y)
    assert 1 <= m.raw_depth_ <= 6
    assert "cap=" in m.raw_info_ and f"k={m.raw_depth_}" in m.raw_info_
    with _env(_BASE):
        b = MiterClassifier(**_params()).fit(X, y)
    assert not hasattr(b, "raw_depth_")
    assert not np.array_equal(m.predict_proba(X), b.predict_proba(X))


def test_raw_thread_independent() -> None:
    X, y = _regression(500, 2)
    with _env(_BASE + ",raw"):
        p1 = MiterRegressor(**_params(n_jobs=1)).fit(X, y)
        p4 = MiterRegressor(**_params(n_jobs=4)).fit(X, y)
    assert p1.raw_depth_ == p4.raw_depth_
    np.testing.assert_array_equal(p1.predict(X), p4.predict(X))


def test_raw_noise_is_shallow() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 6))
    y = rng.normal(size=400)
    with _env(_BASE + ",raw"):
        m = MiterRegressor(**_params()).fit(X, y)
    assert m.raw_depth_ <= 2


def test_raw_constant_target_depth_one() -> None:
    X, _ = _regression(100, 3)
    with _env(_BASE + ",raw"):
        m = MiterRegressor(**_params()).fit(X, np.ones(100))
    assert m.raw_depth_ == 1


def test_hub_changes_regression_not_binary() -> None:
    X, y = _regression(400, 4)
    with _env(_BASE):
        a = MiterRegressor(**_params()).fit(X, y).predict(X)
    with _env(_BASE + ",hub"):
        b = MiterRegressor(**_params()).fit(X, y).predict(X)
    assert not np.array_equal(a, b)
    Xb, yb = _binary(400, 4)
    with _env(_BASE):
        c = MiterClassifier(**_params()).fit(Xb, yb).predict_proba(Xb)
    with _env(_BASE + ",hub"):
        d = MiterClassifier(**_params()).fit(Xb, yb).predict_proba(Xb)
    np.testing.assert_array_equal(c, d)


def test_f8_changes_regression_categorical() -> None:
    rng = np.random.default_rng(6)
    n = 300
    c = rng.integers(0, 40, n)
    X = pd.DataFrame({"x": rng.normal(size=n), "c": pd.Categorical(c)})
    y = X["x"].to_numpy() + rng.normal(size=40)[c] + rng.normal(size=n)
    with _env(_BASE):
        a = MiterRegressor(**_params()).fit(X, y).predict(X)
    with _env(_BASE + ",f8"):
        b = MiterRegressor(**_params()).fit(X, y).predict(X)
    assert not np.array_equal(a, b)


def test_l10_bad_token() -> None:
    X, y = _regression(100, 7)
    with _env(_BASE, MITER_EXP_L10="cf2,zz"), pytest.raises(ValueError, match="MITER_EXP_L10"):
        MiterRegressor(**_params()).fit(X, y)


def test_l10_accepts_smooth_signal_and_pickles(tmp_path: Any) -> None:
    rng = np.random.default_rng(2)
    n = 120
    X = rng.normal(size=(n, 3))
    y = X.sum(1) + 0.3 * rng.normal(size=n)
    with _env(_BASE + ",raw,hub", MITER_EXP_L10="cf2,b1,b2,f1,f5"):
        m = MiterRegressor(**_params(n_estimators=200)).fit(X, y)
        assert m.l10_info_["accepted"] and 0.0 < m.l10_info_["w"] <= 0.5
        p = m.predict(X)
        m2 = pickle.loads(pickle.dumps(m))
        np.testing.assert_array_equal(p, m2.predict(X))
        m.save_model(str(tmp_path / "m.json"))
    # The blend is stored in the model file (versioned "kernel_prior") and predicts again, bit for bit.
    m3 = MiterRegressor.load_model(str(tmp_path / "m.json"))
    assert m3.l10_info_["accepted"]
    np.testing.assert_array_equal(p, m3.predict(X))


def test_l10_model_file_round_trip_binary_categorical(tmp_path: Any) -> None:
    rng = np.random.default_rng(1)
    n = 120
    F = rng.normal(size=(n, 3))
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * F.sum(1)))).astype(int)
    X = pd.DataFrame(F, columns=["a", "b", "c"])
    X["k"] = pd.Categorical(rng.choice(["u", "v", "w"], n))
    X.loc[::17, "a"] = np.nan
    Xn = X.copy()
    Xn["k"] = pd.Categorical(rng.choice(["u", "v", "z"], n))  # "z": unseen level
    with _env(_BASE + ",raw", MITER_EXP_L10="cf2,b1,b2,f1,f5"):
        m = MiterClassifier(**_params(n_estimators=200, random_state=0)).fit(X, y)
        assert m.l10_info_["accepted"]
        m.save_model(str(tmp_path / "b.json"))
        m2 = MiterClassifier.load_model(str(tmp_path / "b.json"))
    assert '"kernel_prior"' in (tmp_path / "b.json").read_text()
    assert m2.l10_info_ == m.l10_info_
    np.testing.assert_array_equal(m.predict_proba(Xn), m2.predict_proba(Xn))


def test_l10_unknown_version_refused() -> None:
    from miter import _l10

    with pytest.raises(ValueError, match="version"):
        _l10.from_json('{"version": 99}')


def test_l10_off_is_trees_only() -> None:
    X, y = _regression(150, 8)
    with _env(_BASE):
        a = MiterRegressor(**_params()).fit(X, y)
    assert getattr(a, "l10_info_", None) is None


def test_espick_bad_value() -> None:
    X, y = _regression(100, 9)
    with _env(_BASE, MITER_EXP_ESPICK="zz"), pytest.raises(ValueError, match="ESPICK"):
        MiterRegressor(**_params()).fit(X, y)


@pytest.mark.parametrize("task", ["reg", "bin", "mc"])
def test_espick_mcs_replays_rule(task: str) -> None:
    """The kept round equals a numpy replay of notes/es_small/run.py: candidates are every 5th round and the
    logloss-best round; a candidate is kept when its mean per-row excess over the best is within one SE; the pick is
    the candidate nearest the median of the kept ones."""
    rng = np.random.default_rng(1)
    n = 500
    X = rng.normal(size=(n, 5))
    f = X[:, 0] - X[:, 1] ** 2
    if task == "bin":
        y = (rng.random(n) < 1 / (1 + np.exp(-f))).astype(int)
    elif task == "reg":
        y = f + rng.normal(size=n)
    else:
        y = np.digitize(f + rng.normal(size=n), [-1, 0])
    cls = MiterRegressor if task == "reg" else MiterClassifier
    Xv, yv = X[:150], y[:150]
    kw = dict(lambda_l2=1.0, random_state=0, n_jobs=1)
    with _env(_BASE, MITER_EXP_ESPICK="mcs"):
        m = cls(**kw).fit(X[150:], y[150:], eval_set=[(Xv, yv)])
    rounds = len(m.val_loss_)
    best = int(np.argmin(np.array(m.val_loss_)) + 1)
    with _env(_BASE):
        full = cls(**kw, n_estimators=rounds, early_stopping_rounds=None).fit(X[150:], y[150:])

    def rl(k: int) -> np.ndarray:
        if task == "reg":
            return (full.predict(Xv, num_iteration=k) - yv) ** 2
        P = np.clip(full.predict_proba(Xv, num_iteration=k), 1e-300, 1)
        return -np.log(P[np.arange(len(yv)), np.searchsorted(full.classes_, yv)])

    Lb = rl(best)
    ok = [best]
    for r in range(5, rounds + 1, 5):
        if r == best:
            continue
        D = rl(r) - Lb
        if D.mean() <= D.std(ddof=1) / np.sqrt(len(D)) + 1e-15:
            ok.append(r)
    oka = np.sort(ok)
    med = np.median(oka)
    assert m.best_iteration_ == int(oka[np.argmin(np.abs(oka - med))])


def test_l10_kernel_memory_is_blocked() -> None:
    """Issue #56: the L10 kernel's fit Gram built n x n x p temporaries in one block (318 rows x
    177 columns: 143 MB each, ~500 MB per fit). It is now built in row blocks of ~2 MB, bit for bit
    the same matrix as one block."""
    import tracemalloc

    from miter import _l10

    rng = np.random.default_rng(3)
    n, pn, pc = 400, 120, 10
    xn = rng.normal(size=(n, pn))
    xc = rng.integers(0, 4, size=(n, pc)).astype(float)
    y = (xn[:, 0] + rng.normal(size=n) > 0).astype(float)
    tracemalloc.start()
    try:
        km = _l10.KernelPrior(xn, xc, y, "bin", True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 40 * 2**20, f"kernel fit peak {peak / 2**20:.0f} MB (one block: ~300 MB)"
    blocks = km._blocks(n, km.U.shape[1] + km.V.shape[1])
    assert len(blocks) > 1
    K = km._gram(km.U, km.V)  # one block
    Kb = np.empty_like(K)
    for s, e in blocks:
        Kb[s:e] = km._gram(km.U[s:e], km.V[s:e])
    np.testing.assert_array_equal(K, Kb)
    np.testing.assert_array_equal(km.row, K.mean(axis=0))
