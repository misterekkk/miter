"""MITER_EXP_BRD (research switch, off by default): pieces of the BRD v2.1 prototype (notes/gemini_brd_v21/) on the
engine. Tokens: units (lambda in units of one row's sup hessian, F2c/F2d), phi (one empirical-Bayes classification
phi per level, F2b), sparsebin (sandwich floor on binary categoricals, F4a), stop (in-currency stop without a
validation set, F8), mccal (per-class MAXT calibration, F5), catsc (EBCAT's DerSimonian-Laird Q from the
self-concordant 2LL under SMALLH, §6.2). Mirrors of the prototype's invariance tests (unit_tests_v21.py)."""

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

# The engine the tokens act on (NEW2 without the Python-side STEP / ES switches).
_FULL = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_A1": "sf",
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


def _data(
    kind: str, n: int = 400, cats: bool = True
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, 4))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    s = X[:, 0] + 0.6 * X[:, 1]
    if cats:
        c = rng.integers(0, 12, size=n)
        b = (rng.random((n, 3)) < np.array([0.02, 0.1, 0.4])).astype(int)
        df["c"] = pd.Categorical(c.astype(str))
        for j in range(3):
            df[f"b{j}"] = pd.Categorical(b[:, j].astype(str))
        s = s + 0.5 * (c % 3) + 1.2 * b[:, 0] + 0.5 * b[:, 1]
    if kind == "reg":
        return df, s + rng.normal(size=n)
    if kind == "bin":
        return df, (s + rng.normal(size=n) > 0.8).astype(int)
    if kind == "mc3":  # 3 classes: one tree per class
        return df, np.digitize(s + rng.normal(size=n), [0.0, 2.2])
    if kind == "noise":
        return df, (rng.random(n) < 0.5).astype(int)
    raise ValueError(kind)


def _fit(
    kind: str,
    brd: str | None,
    extra: dict[str, str | None] | None = None,
    cats: bool = True,
    sample_weight: Any = None,
    **kw: Any,
) -> Any:
    X, y = _data(kind, cats=cats)
    est = MiterRegressor if kind == "reg" else MiterClassifier
    params = dict(
        n_estimators=20,
        learning_rate=0.1,
        max_depth=5,
        lambda_l2=1.0,
        random_state=2,
        n_jobs=1,
        early_stopping_rounds=None,
    )
    params.update(kw)
    m = est(**params)
    with _env({**_FULL, **(extra or {}), "MITER_EXP_BRD": brd}):
        m.fit(X, y, sample_weight=sample_weight)
    return m


def _pred(kind: str, m: Any) -> np.ndarray:
    X, _ = _data(kind, cats=m.n_features_in_ > 4)
    return m.predict(X) if kind == "reg" else m.predict_proba(X)


@pytest.mark.parametrize("kind", ["bin", "mc3", "reg"])
def test_unset_and_zero_are_the_engine(kind: str) -> None:
    a = _pred(kind, _fit(kind, None))
    b = _pred(kind, _fit(kind, "0"))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("value", "env"),
    [
        ("units,bogus", {}),
        ("phi", {"MITER_EXP_UGAIN": None}),
        ("sparsebin", {"MITER_EXP_UGAIN": None}),
        ("catsc", {"MITER_EXP_SMALLH": None}),
        ("stop", {"MITER_EXP_MAXT": None, "MITER_EXP_B2": None, "MITER_EXP_A1": None}),
        ("mccal", {"MITER_EXP_MAXT": None, "MITER_EXP_B2": None, "MITER_EXP_A1": None}),
    ],
)
def test_bad_values_raise(value: str, env: dict[str, str | None]) -> None:
    with pytest.raises(ValueError, match="MITER_EXP"):
        _fit("bin", value, extra=env)


def _one_split(units: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One depth-1 tree at learning rate 1 on one binary feature, no other switch: the leaf values are
    -G / (H + lambda) at the base score."""
    rng = np.random.default_rng(0)
    n = 400
    x = (rng.random(n) < 0.3).astype(float)
    y = (rng.random(n) < np.where(x > 0, 0.8, 0.3)).astype(int)
    m = MiterClassifier(
        n_estimators=1,
        learning_rate=1.0,
        max_depth=1,
        lambda_l2=1.0,
        random_state=0,
        n_jobs=1,
        early_stopping_rounds=None,
    )
    with _env({"MITER_EXP_BRD": "units" if units else None}):
        m.fit(x[:, None], y)
    f = m.predict_proba(x[:, None])[:, 1]
    return x, y, np.log(f / (1.0 - f))


@pytest.mark.parametrize(("units", "lam"), [(False, 1.0), (True, 0.25)])
def test_units_prior_is_one_rows_information(units: bool, lam: float) -> None:
    """BRD F2c/F2d (prototype Test 7): after the unit fix the leaf's prior precision in hessian units is one row's
    sup information, 1/4 for log loss (lambda_l2 = 1 multiplies it), not lambda_l2 itself."""
    x, y, F = _one_split(units)
    p0 = y.mean()
    want = np.empty_like(F)
    for v in (0.0, 1.0):
        s = x == v
        G = np.sum(p0 - y[s])
        H = s.sum() * p0 * (1.0 - p0)
        want[s] = np.log(p0 / (1.0 - p0)) - G / (H + lam)
    np.testing.assert_allclose(F, want, rtol=0, atol=1e-5)


def test_units_regression_unchanged_and_weight_scale_invariant() -> None:
    """Squared loss with unit weights: one row's information is 1 = lambda_l2, bit-identical. w -> 4 w (exact in
    float): with units the prior scales with the weights and the fit does not move; without it, it does."""
    np.testing.assert_array_equal(
        _pred("reg", _fit("reg", "units")), _pred("reg", _fit("reg", None))
    )
    w = np.random.default_rng(1).uniform(0.5, 2.0, size=400)
    for brd, same in (("units", True), (None, False)):
        a = _pred("bin", _fit("bin", brd, sample_weight=w))
        b = _pred("bin", _fit("bin", brd, sample_weight=4.0 * w))
        if same:
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
        else:
            assert np.abs(a - b).max() > 1e-6


def test_phi_classification_only_unweighted() -> None:
    """BRD F2b: one empirical-Bayes phi per level for log loss; squared loss and weighted fits keep the Smyth fit."""
    assert not np.array_equal(
        _pred("bin", _fit("bin", "phi")), _pred("bin", _fit("bin", None))
    )
    np.testing.assert_array_equal(
        _pred("reg", _fit("reg", "phi")), _pred("reg", _fit("reg", None))
    )
    w = np.random.default_rng(1).uniform(0.5, 2.0, size=400)
    np.testing.assert_array_equal(
        _pred("bin", _fit("bin", "phi", sample_weight=w)),
        _pred("bin", _fit("bin", None, sample_weight=w)),
    )


def test_sparsebin_acts_on_binary_categoricals_only() -> None:
    assert not np.array_equal(
        _pred("bin", _fit("bin", "sparsebin")), _pred("bin", _fit("bin", None))
    )
    np.testing.assert_array_equal(
        _pred("bin", _fit("bin", "sparsebin", cats=False)),
        _pred("bin", _fit("bin", None, cats=False)),
    )


def _strong_cat(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """30 categories with large log-odds effects: bins the model gets confidently wrong (large x)."""
    rng = np.random.default_rng(seed)
    n = 600
    c = rng.integers(0, 30, size=n)
    eff = rng.normal(scale=2.5, size=30)
    X = pd.DataFrame({"x0": rng.normal(size=n), "c": pd.Categorical(c.astype(str))})
    p = 1.0 / (1.0 + np.exp(-(eff[c] + 0.5 * X["x0"].to_numpy())))
    return X, (rng.random(n) < p).astype(int)


def test_catsc_acts_on_ebcat_under_smallh() -> None:
    sh = {"MITER_EXP_SMALLH": "1"}
    # Strong categorical effects (the libm's log1p moves SMALLH fits a little across platforms; a
    # weak categorical can leave EBCAT's decision unchanged on one of them).
    moved = []
    for seed in range(3):
        X, y = _strong_cat(seed)
        out = []
        for brd in ("catsc", None):
            m = MiterClassifier(
                n_estimators=40,
                learning_rate=0.1,
                max_depth=4,
                lambda_l2=1.0,
                random_state=2,
                n_jobs=1,
                early_stopping_rounds=None,
            )
            with _env({**_FULL, **sh, "MITER_EXP_BRD": brd}):
                m.fit(X, y)
            out.append(m.predict_proba(X))
        moved.append(not np.array_equal(out[0], out[1]))
    assert any(moved)
    np.testing.assert_array_equal(
        _pred("bin", _fit("bin", "catsc", sh, cats=False)),
        _pred("bin", _fit("bin", None, sh, cats=False)),
    )
    # Squared loss: SMALLH's R = 0, nothing to correct.
    np.testing.assert_array_equal(
        _pred("reg", _fit("reg", "catsc", sh)), _pred("reg", _fit("reg", None, sh))
    )


def test_mccal_per_class_streams() -> None:
    assert not np.array_equal(
        _pred("mc3", _fit("mc3", "mccal")), _pred("mc3", _fit("mc3", None))
    )
    np.testing.assert_array_equal(
        _pred("bin", _fit("bin", "mccal")), _pred("bin", _fit("bin", None))
    )
    # Under SMALLH the streams are per class already, each on its own recal schedule.
    sh = {"MITER_EXP_SMALLH": "1"}
    np.testing.assert_array_equal(
        _pred("mc3", _fit("mc3", "mccal", sh)), _pred("mc3", _fit("mc3", None, sh))
    )


def _n_calibrations(
    tmp_path: Any,
    brd: str | None,
    rounds: int = 40,
    extra: dict[str, str | None] | None = None,
) -> int:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 6))
    y = np.digitize(X[:, 0] + 0.7 * X[:, 1] + rng.normal(size=600), [-0.7, 0.7])
    log = tmp_path / f"maxt_{brd}_{sorted((extra or {}).items())}.log"
    m = MiterClassifier(
        n_estimators=rounds,
        learning_rate=0.1,
        max_depth=4,
        lambda_l2=1.0,
        random_state=1,
        n_jobs=1,
        early_stopping_rounds=None,
        multiclass_trees="per_class",
    )
    with _env(
        {**_FULL, **(extra or {}), "MITER_EXP_BRD": brd, "MITER_EXP_MAXT_LOG": str(log)}
    ):
        m.fit(X, y)
    return sum(1 for _ in open(log)) if log.exists() else 0


def test_mccal_recal_schedule_per_stream(tmp_path: Any) -> None:
    """Audit W1 Issue 1: with recal=1 each class stream recalibrates at its own rounds 0, 1, 2, 4, ..., 32: K = 3,
    40 rounds = 3 x 7 = 21 calibrations. Without mccal one stream on the global tree index 3t + k is unchanged: trees
    0, 1, 2, 4, ..., 64 = 8."""
    assert _n_calibrations(tmp_path, "mccal") == 21
    # bug-perclass-recal-index: SMALLH's per-class streams use their own rounds too.
    assert _n_calibrations(tmp_path, None, extra={"MITER_EXP_SMALLH": "1"}) == 21
    assert _n_calibrations(tmp_path, None) == 8


def test_units_multiclass() -> None:
    """Audit W1 (c): per-class softmax trees take lambda x 1/2 (sup 2p(1-p)); a shared round grows its structure on
    the unit-hessian sketch with lambda x 1 and its class leaves take lambda x 1/2."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(500, 3))
    for k_cls, mode, depth, rounds in ((3, "per_class", 4, 15), (5, "shared", 1, 1)):
        y = np.digitize(
            3.0 * X[:, 0] + rng.normal(size=500), np.linspace(-2, 2, k_cls - 1)
        )
        out = {}
        for brd, lam in (("units", 1.0), (None, 0.5), (None, 1.0)):
            m = MiterClassifier(
                n_estimators=rounds,
                learning_rate=1.0 if mode == "shared" else 0.1,
                max_depth=depth,
                lambda_l2=lam,
                random_state=2,
                n_jobs=1,
                early_stopping_rounds=None,
                multiclass_trees=mode,
            )
            with _env({"MITER_EXP_BRD": brd}):
                m.fit(X, y)
            out[(brd, lam)] = (m.predict_proba(X), list(m.feature_importances_))
        np.testing.assert_allclose(
            out[("units", 1.0)][0], out[(None, 0.5)][0], rtol=0, atol=1e-12
        )
        assert not np.allclose(out[("units", 1.0)][0], out[(None, 1.0)][0])
        if mode == "shared":
            assert out[("units", 1.0)][1] == out[(None, 1.0)][1]


@pytest.mark.parametrize(
    ("kw", "acts"),
    [
        # The partition search's EBCAT only (symmetric_axis.cpp): CTR off.
        ({"max_ctr_complexity": 0}, True),
        # The CTR's EBCAT only (symmetric_ctr.cpp): no partition group reaches min_data_per_group.
        ({"min_data_per_group": 100000}, True),
        # Neither: catsc has nothing to act on.
        ({"min_data_per_group": 100000, "max_ctr_complexity": 0}, False),
    ],
)
def test_catsc_each_call_site(kw: dict[str, int], acts: bool) -> None:
    """Audit W1 (b): catsc acts at each of its two EBCAT call sites on its own."""
    moved = []
    for seed in range(3):
        X, y = _strong_cat(seed)
        out = []
        for brd in ("catsc", None):
            m = MiterClassifier(
                n_estimators=40,
                learning_rate=0.1,
                max_depth=4,
                lambda_l2=1.0,
                random_state=2,
                n_jobs=1,
                early_stopping_rounds=None,
                **kw,
            )
            with _env({**_FULL, "MITER_EXP_SMALLH": "1", "MITER_EXP_BRD": brd}):
                m.fit(X, y)
            out.append(m.predict_proba(X))
        moved.append(not np.array_equal(out[0], out[1]))
    assert any(moved) == acts


def test_noop_tokens_warn() -> None:
    """Audit W1 Issue 8: a token that cannot act on this fit says so, once per fit; a fit where all act is silent."""
    with pytest.warns(RuntimeWarning, match="phi"):
        _fit("reg", "phi")
    with pytest.warns(RuntimeWarning, match="stop"):
        X, y = _data("bin")
        m = MiterClassifier(
            n_estimators=5, n_jobs=1, max_depth=3, early_stopping_rounds=5
        )
        with _env({**_FULL, "MITER_EXP_BRD": "stop"}):
            m.fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])])
    with pytest.warns(RuntimeWarning, match="mccal"):
        _fit("bin", "mccal")
    with pytest.warns(RuntimeWarning, match="sparsebin"):
        _fit("bin", "sparsebin", cats=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _fit("bin", "units,phi,sparsebin,stop", n_estimators=5)


def test_stop_in_currency() -> None:
    """BRD F8 (prototype: 7_pure_noise stops at ~55 rounds): without a validation set the fit stops once the rolling
    W = max(10, 1 / lr) mean of the rounds' evidence above MAXT's bar stays <= 0 for W rounds; a signal runs longer.
    With a validation set the switch does nothing (its early stopping rules)."""
    kw = dict(n_estimators=600, learning_rate=0.05)
    noise = _fit("noise", "stop", **kw)
    sig = _fit("bin", "stop", **kw)
    assert noise.best_iteration_ < 150
    assert sig.best_iteration_ > noise.best_iteration_
    assert _fit("noise", None, **kw).best_iteration_ == 600
    X, y = _data("bin")
    out = []
    for brd in ("stop", None):
        m = MiterClassifier(
            random_state=2,
            n_jobs=1,
            max_depth=5,
            lambda_l2=1.0,
            early_stopping_rounds=30,
            **kw,
        )
        with _env({**_FULL, "MITER_EXP_BRD": brd}):
            m.fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])])
        out.append(m.predict_proba(X))
    np.testing.assert_array_equal(out[0], out[1])


def test_stop_per_class_trees_only() -> None:
    """Shared multiclass trees (one structure per round on a random projection of the K gradients) have no
    per-class evidence: stop leaves them alone; per-class trees of the same data may stop."""
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(400, 4)), columns=[f"x{i}" for i in range(4)])
    y = rng.integers(0, 5, size=400)
    out = {}
    for brd in ("stop", None):
        m = MiterClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            lambda_l2=1.0,
            random_state=2,
            n_jobs=1,
            early_stopping_rounds=None,
            multiclass_trees="shared",
        )
        with _env({**_FULL, "MITER_EXP_BRD": brd}):
            m.fit(X, y)
        out[brd] = m.predict_proba(X)
        assert m.best_iteration_ == 300
    np.testing.assert_array_equal(out["stop"], out[None])
    m = MiterClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        lambda_l2=1.0,
        random_state=2,
        n_jobs=1,
        early_stopping_rounds=None,
        multiclass_trees="per_class",
    )
    with _env({**_FULL, "MITER_EXP_BRD": "stop"}):
        m.fit(X, y)
    assert m.best_iteration_ < 300


@pytest.mark.parametrize("kind", ["bin", "mc3"])
def test_all_thread_count_independent(kind: str) -> None:
    sh = {"MITER_EXP_SMALLH": "1"}
    a = _pred(kind, _fit(kind, "all", sh, n_jobs=1))
    b = _pred(kind, _fit(kind, "all", sh, n_jobs=4))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("ugain", [True, False])
def test_obl_acts_and_is_thread_count_independent(ugain: bool) -> None:
    """MITER_EXP_BRD=obl: whitened oblique directions with exact integer projections and hybrid bins, on the
    UGAIN path and on the plain exact path; n_jobs does not change a bit."""
    rng = np.random.default_rng(11)
    n = 600
    a = rng.normal(size=n)
    X = np.column_stack(
        [a, 0.95 * a + 0.3 * rng.normal(size=n), rng.normal(size=(n, 3))]
    )
    y = (X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=n) > 0).astype(int)
    env = dict(_FULL) if ugain else {k: None for k in _FULL}
    out = []
    for brd, nj in (("obl", 1), ("obl", 4), (None, 1)):
        m = MiterClassifier(
            n_estimators=30,
            max_depth=4,
            lambda_l2=1.0,
            random_state=3,
            n_jobs=nj,
            early_stopping_rounds=None,
        )
        with _env({**env, "MITER_EXP_BRD": brd}):
            m.fit(X, y)
        out.append(m.predict_proba(X))
    np.testing.assert_array_equal(out[0], out[1])
    assert not np.array_equal(out[0], out[2])


@pytest.mark.parametrize("kind", ["bin", "reg"])
def test_wy_bp_bagging_no_corruption(kind: str) -> None:
    """Bug 2026-12-15 (notes/bug_bp_bagging/): with bagging_fraction < 1 the WY shadows' (g, h)
    buffers were sized to the bag but written for every row (heap overflow; with BRD=bp the fit
    crashed with SIGTRAP / SEGV). The shadows now permute the bag's own rows: fits run and repeat."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 13))
    s = X[:, 0] + rng.normal(size=160)
    y = (s > 0).astype(int) if kind == "bin" else s
    est = MiterClassifier if kind == "bin" else MiterRegressor
    env = {"MITER_EXP_UGAIN": "pq", "MITER_EXP_BRD": "wy,bp"}
    with _env(env), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preds = []
        for seed in (0, 1, 0):
            m = est(
                bagging_fraction=0.8, lambda_l2=1.0, n_estimators=80, random_state=seed
            ).fit(X, y)
            preds.append(m.predict_proba(X) if kind == "bin" else m.predict(X))
    assert np.all(np.isfinite(preds[0]))
    np.testing.assert_array_equal(preds[0], preds[2])
