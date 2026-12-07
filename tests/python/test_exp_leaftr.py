"""MITER_EXP_LEAFTR (log-damped Newton leaf step for log loss) and MITER_EXP_UGAIN_D0 (UGAIN=pq child noise with
d0 = +inf); research switches, off by default (notes/design_light)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor


@contextmanager
def _env(**keys: str | None) -> Iterator[None]:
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


def _data(kind: str, n: int, seed: int = 5) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["c"] = pd.Categorical(rng.integers(0, 6, size=n).astype(str))
    # heteroscedastic noise: leaves differ in spread (gives the Smyth fit a finite d0)
    s = X[:, 0] + 0.6 * X[:, 1] * X[:, 2] + 0.3 * (df["c"].cat.codes.to_numpy() % 2)
    e = rng.normal(size=n) * np.exp(0.8 * X[:, 3])
    if kind == "reg":
        return df, s + 0.5 * e, MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * e > 1.2).astype(int), MiterClassifier  # ~20 % positives
    if kind == "mc":  # 3 classes: one tree per class
        return df, np.digitize(s + 0.5 * e, [-0.5, 0.8]), MiterClassifier
    return df, np.digitize(s + 0.5 * e, [-1.2, -0.3, 0.4, 1.6]), MiterClassifier  # 5 classes, shared trees


def _fit(kind: str, n: int, env: dict[str, str | None], **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(n_estimators=20, random_state=3, n_jobs=1, max_depth=6,
                                  early_stopping_rounds=None)
    params.update(kw)
    with _env(**env):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


def _trees(m: Any, tmp_path: Any) -> list[dict[str, Any]]:
    f = tmp_path / "m.json"
    m.save_model(str(f))
    trees: list[dict[str, Any]] = json.loads(f.read_text())["trees"]
    return trees


CLF = ["bin", "mc", "mc5"]


@pytest.mark.parametrize("kind", CLF)
@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_leaftr_off_unchanged_on_changes(kind: str, lam: float) -> None:
    base = _pred(_fit(kind, 600, {"MITER_EXP_LEAFTR": None}, lambda_l2=lam), kind, 600)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 600, {"MITER_EXP_LEAFTR": "0"}, lambda_l2=lam), kind, 600))
    on = _pred(_fit(kind, 600, {"MITER_EXP_LEAFTR": "log"}, lambda_l2=lam), kind, 600)
    assert not np.array_equal(base, on)
    assert np.isfinite(on).all()


def test_leaftr_regression_is_bit_identical(tmp_path: Any) -> None:
    # Squared loss: R = 0, the Newton step is kept exactly.
    a = _fit("reg", 600, {"MITER_EXP_LEAFTR": None}, lambda_l2=0.0)
    b = _fit("reg", 600, {"MITER_EXP_LEAFTR": "log"}, lambda_l2=0.0)
    np.testing.assert_array_equal(_pred(a, "reg", 600), _pred(b, "reg", 600))
    assert _trees(a, tmp_path) == _trees(b, tmp_path)


@pytest.mark.parametrize("kind", CLF)
@pytest.mark.parametrize("a2", [None, "1"])
def test_leaftr_one_round_is_log1p_of_the_newton_step(kind: str, a2: str | None, tmp_path: Any) -> None:
    # One round: same structure; each stored leaf = lr * sign(v) log(1 + |v|) with v = plain leaf / lr.
    lr = 0.3
    env0 = {"MITER_EXP_LEAFTR": None, "MITER_EXP_A2": a2, "MITER_EXP_UGAIN": "pq" if a2 else None}
    env1 = {**env0, "MITER_EXP_LEAFTR": "log"}
    t0 = _trees(_fit(kind, 600, env0, n_estimators=1, learning_rate=lr, lambda_l2=0.0), tmp_path)
    t1 = _trees(_fit(kind, 600, env1, n_estimators=1, learning_rate=lr, lambda_l2=0.0), tmp_path)
    assert len(t0) == len(t1)
    for a, b in zip(t0, t1, strict=True):
        assert a["levels"] == b["levels"]
        v = np.asarray(a["leaf_values"]) / lr
        np.testing.assert_allclose(np.asarray(b["leaf_values"]), lr * np.sign(v) * np.log1p(np.abs(v)), rtol=1e-12,
                                   atol=1e-15)
        assert (np.abs(np.asarray(b["leaf_values"])) <= np.abs(np.asarray(a["leaf_values"])) * (1 + 1e-12)).all()


def test_leaftr_bounds_a_confidently_wrong_rare_leaf(tmp_path: Any) -> None:
    # 3 positives isolated on x0 among 2000 negatives, after the model has learnt "negative": at lambda 0 the
    # Newton step on their leaf is ~ 1 / p (hundreds of logits); the log step is ~ log(1 + 1 / p) (moves to ~1/2).
    rng = np.random.default_rng(0)
    n = 2003
    x = rng.normal(size=(n, 2))
    x[-3:, 0] = 8.0
    y = np.zeros(n, dtype=int)
    y[-3:] = 1
    X = pd.DataFrame(x, columns=["a", "b"])
    out = {}
    for v in (None, "log"):
        with _env(MITER_EXP_LEAFTR=v):
            m = MiterClassifier(n_estimators=1, max_depth=2, lambda_l2=0.0, learning_rate=1.0, min_data_in_leaf=1,
                                random_state=0, n_jobs=1, m_mult=0).fit(X, y)
        out[v] = float(np.max(np.abs(_trees(m, tmp_path)[0]["leaf_values"])))
    assert out[None] > 20.0
    assert out["log"] < 10.0


@pytest.mark.parametrize("kind", ["bin", "mc5"])
def test_leaftr_thread_independent(kind: str) -> None:
    env = {"MITER_EXP_LEAFTR": "log", "MITER_EXP_UGAIN": "pq", "MITER_EXP_A2": "1"}
    a = _pred(_fit(kind, 40000, env, n_jobs=1, n_estimators=5), kind, 40000)
    b = _pred(_fit(kind, 40000, env, n_jobs=4, n_estimators=5), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5"])
def test_ugain_d0_off_unchanged_inf_changes_only_with_pq(kind: str) -> None:
    pq = {"MITER_EXP_UGAIN": "pq", "MITER_EXP_UGAIN_D0": None}
    base = _pred(_fit(kind, 1500, pq), kind, 1500)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 1500, {**pq, "MITER_EXP_UGAIN_D0": "0"}), kind, 1500))
    assert not np.array_equal(base, _pred(_fit(kind, 1500, {**pq, "MITER_EXP_UGAIN_D0": "inf"}), kind, 1500))
    # without UGAIN=pq the switch has nothing to act on
    for ug in (None, "1"):
        off = _pred(_fit(kind, 1500, {"MITER_EXP_UGAIN": ug, "MITER_EXP_UGAIN_D0": None}), kind, 1500)
        inf = _pred(_fit(kind, 1500, {"MITER_EXP_UGAIN": ug, "MITER_EXP_UGAIN_D0": "inf"}), kind, 1500)
        np.testing.assert_array_equal(off, inf)


def test_ugain_d0_thread_independent() -> None:
    env = {"MITER_EXP_UGAIN": "pq", "MITER_EXP_UGAIN_D0": "inf", "MITER_EXP_A2": "1"}
    a = _pred(_fit("bin", 40000, env, n_jobs=1, n_estimators=5), "bin", 40000)
    b = _pred(_fit("bin", 40000, env, n_jobs=4, n_estimators=5), "bin", 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(("key", "bad"), [("MITER_EXP_LEAFTR", "2"), ("MITER_EXP_LEAFTR", "cap"),
                                          ("MITER_EXP_UGAIN_D0", "5"), ("MITER_EXP_UGAIN_D0", "Inf")])
def test_bad_values_raise(key: str, bad: str) -> None:
    extra = {"MITER_EXP_UGAIN": "pq"} if key == "MITER_EXP_UGAIN_D0" else {}
    with pytest.raises(ValueError, match=key):
        _fit("bin", 200, {key: bad, **extra}, n_estimators=2)
