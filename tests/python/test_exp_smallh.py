"""MITER_EXP_SMALLH (research switch): the secant information H~ = H x / log(1 + x), x = R |G| / H, wherever a
unit's hessian sum acts as its information (leaf step, debiased gains, pooled noise, Smyth fit, A2, B2, nu, EBCAT),
plus MAXT / A1-SF calibration per class of per-class multiclass trees; "eb" adds the pooled leaf prior
(exp_noise::leaf_tau2). Needs MITER_EXP_UGAIN=pq; squared loss (R = 0) is untouched."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

# The FULL engine the switch modifies (R3 arms), without the Python-side STEP / ES switches.
_FULL = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=replace",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_PSEL": "1",
}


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


def _data(kind: str, n: int = 400) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, 5))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["c"] = pd.Categorical(rng.integers(0, 12, size=n).astype(str))
    s = X[:, 0] + 0.6 * X[:, 1] + 0.5 * (df["c"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + rng.normal(size=n)
    if kind == "bin":
        return df, (s + rng.normal(size=n) > 0.8).astype(int)
    if kind == "rare":  # 1 % positives, unrelated to x: the first trees isolate them on rows called ~certain
        y = np.zeros(n, dtype=int)
        y[rng.choice(n, 4, replace=False)] = 1
        return df, y
    if kind == "mc3":  # 3 classes: one tree per class; class 2 rare
        y = np.digitize(s + rng.normal(size=n), [0.0, 2.2])
        return df, y
    return df, np.digitize(s + rng.normal(size=n), [-1.0, -0.2, 0.5, 1.3])  # 5 classes: shared trees


def _fit(kind: str, smallh: str | None, lam: float = 1.0, n_jobs: int = 1, **kw: Any) -> Any:
    X, y = _data(kind)
    est = MiterRegressor if kind == "reg" else MiterClassifier
    m = est(n_estimators=20, learning_rate=0.1, max_depth=5, lambda_l2=lam, random_state=2, n_jobs=n_jobs, **kw)
    with _env({**_FULL, "MITER_EXP_SMALLH": smallh}):
        m.fit(X, y)
    return m


def _json(m: Any) -> str:
    from miter import _core

    return str(_core.model_to_json(m._model, 0))


def _max_step(m: Any) -> float:
    js = json.loads(_json(m))
    vals: list[float] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("leaf_value", "leaf_values"):
                    vals.extend(v if isinstance(v, list) else [v])
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(js)
    return max(abs(float(v)) for v in vals) / 0.1


@pytest.mark.parametrize("kind", ["bin", "mc3", "mc5", "reg"])
def test_unset_and_zero_are_identical(kind: str) -> None:
    assert _json(_fit(kind, None)) == _json(_fit(kind, "0"))


def test_regression_is_untouched() -> None:
    # Squared loss: R = 0, H~ = H bit for bit (and one gradient stream, so no MAXT change either).
    assert _json(_fit("reg", "1")) == _json(_fit("reg", None))
    assert _json(_fit("reg", "eb")) != _json(_fit("reg", None))  # eb's pooled prior acts on any loss


@pytest.mark.parametrize("kind", ["bin", "mc3", "mc5"])
def test_changes_every_classification_path(kind: str) -> None:
    # binary, per-class multiclass (3 classes) and shared multiclass (5 classes) are all reached.
    assert _json(_fit(kind, "1")) != _json(_fit(kind, None))
    assert _json(_fit(kind, "eb")) != _json(_fit(kind, "1"))


@pytest.mark.parametrize("kind", ["bin", "mc3", "mc5"])
def test_nocap_token_drops_the_smoothness_cap(kind: str) -> None:
    # "nocap": the secant information without the rows * sup h cap (a different model); "1,eb" == "eb".
    assert _json(_fit(kind, "nocap")) != _json(_fit(kind, "1"))
    assert _json(_fit(kind, "1,eb")) == _json(_fit(kind, "eb"))


def test_weights_turn_the_cap_off() -> None:
    # With sample weights rows * sup h is unknown: SMALLH=1 then equals nocap (unit weights would not).
    X, y = _data("bin")
    w = np.random.default_rng(1).uniform(0.5, 2.0, size=len(y))
    preds = {}
    for v in ("1", "nocap"):
        with _env({**_FULL, "MITER_EXP_SMALLH": v}):
            m = MiterClassifier(n_estimators=10, max_depth=4, random_state=2, n_jobs=1).fit(X, y, sample_weight=w)
        preds[v] = m.predict_proba(X)
    np.testing.assert_array_equal(preds["1"], preds["nocap"])


def test_bad_values_raise() -> None:
    with pytest.raises(ValueError, match="MITER_EXP_SMALLH"):
        _fit("bin", "2")
    X, y = _data("bin")
    with _env({"MITER_EXP_SMALLH": "1", "MITER_EXP_UGAIN": None}), pytest.raises(ValueError, match="UGAIN=pq"):
        MiterClassifier(n_estimators=3).fit(X, y)


def test_confidently_wrong_leaf_is_bounded_at_lambda_zero() -> None:
    # lambda 0: rare positives on rows the model calls ~certain negative. Newton's step -G/H grows like 1/p;
    # the secant step is log(1 + |G|/H) <= log(rows / H) per tree.
    plain = _max_step(_fit("rare", None, lam=0.0))
    sec = _max_step(_fit("rare", "1", lam=0.0))
    assert plain > 20.0
    assert sec < 12.0


def test_secant_step_formula_on_a_pure_leaf() -> None:
    # One tree, one split isolating the positives: the leaf moves by log(1 + |G| / H) (R = 1, lambda 0).
    n = 200
    X = pd.DataFrame({"x": np.r_[np.zeros(n - 4), np.ones(4)]})
    y = np.r_[np.zeros(n - 4, dtype=int), np.ones(4, dtype=int)]
    with _env({"MITER_EXP_UGAIN": "pq", "MITER_EXP_SMALLH": "1"}):
        m = MiterClassifier(
            n_estimators=1, learning_rate=1.0, max_depth=1, lambda_l2=0.0, min_data_in_leaf=1,
            min_sum_hessian_in_leaf=0.0, random_state=0, n_jobs=1,
        )
        m.fit(X, y)
    p0 = 4 / n
    raw = m.predict_proba(X.iloc[[-1]])[0, 1]
    want = math.log(p0 / (1 - p0)) + math.log1p(1 / p0)  # |G| / H = 4 (1 - p0) / (4 p0 (1 - p0)) = 1 / p0
    assert abs(math.log(raw / (1 - raw)) - want) < 1e-5


@pytest.mark.parametrize("kind", ["bin", "mc3", "mc5"])
def test_thread_count_does_not_change_the_model(kind: str) -> None:
    X, _ = _data(kind)
    p1 = _fit(kind, "eb", n_jobs=1).predict_proba(X)
    p2 = _fit(kind, "eb", n_jobs=2).predict_proba(X)
    np.testing.assert_array_equal(p1, p2)
