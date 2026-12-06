"""MITER_EXP_UGAIN (research switch): debiased all-pairs gain and level stop, symmetric trees."""

from __future__ import annotations

import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor


@contextmanager
def _env(mode: str | None, z: str | None = None) -> Iterator[None]:
    keys = {"MITER_EXP_UGAIN": mode, "MITER_EXP_UGAIN_Z": z}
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


def _data(kind: str, n: int, noise_only: bool = False) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(n, 6))
    X[::7, 2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # K1 splits
    df["c_big"] = pd.Categorical(rng.integers(0, 9, size=n).astype(str))  # CTR splits
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    s = s + 0.4 * (df["c_big"].cat.codes.to_numpy() % 3)
    if noise_only:
        s = np.zeros(n)
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]), MiterClassifier


def _fit(kind: str, n: int, mode: str | None, z: str | None = None, **kw: Any) -> Any:
    X, y, est = _data(kind, n, kw.pop("noise_only", False))
    params: dict[str, Any] = dict(n_estimators=25, random_state=3, n_jobs=1)
    params.update(kw)
    with _env(mode, z):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_off_is_unchanged_and_on_changes_the_model(kind: str) -> None:
    base = _pred(_fit(kind, 800, None), kind, 800)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 800, "0"), kind, 800))
    for mode in ("1", "2"):
        assert not np.array_equal(base, _pred(_fit(kind, 800, mode), kind, 800))


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
@pytest.mark.parametrize("mode", ["1", "2"])
def test_thread_count_independent(kind: str, mode: str) -> None:
    # 40k rows: the parallel axis, categorical, oblique and CTR paths run.
    a = _pred(_fit(kind, 40000, mode, n_jobs=1), kind, 40000)
    b = _pred(_fit(kind, 40000, mode, n_jobs=4), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.filterwarnings("ignore:.*grow_policy='leafwise':RuntimeWarning")
def test_bagging_and_leafwise_run() -> None:
    a = _fit("bin", 3000, "2", bagging_fraction=0.7)
    assert np.isfinite(_pred(a, "bin", 3000)).all()
    # Leaf-wise trees are not changed by the switch.
    lw = dict(grow_policy="leafwise")
    with pytest.warns(RuntimeWarning, match="grow_policy='leafwise'"):
        m = _fit("bin", 1500, "2", **lw)
    np.testing.assert_array_equal(_pred(_fit("bin", 1500, None, **lw), "bin", 1500), _pred(m, "bin", 1500))


def _noise_spread(p: int, mode: str | None, z: str | None = None) -> float:
    rng = np.random.default_rng(5)
    X = rng.integers(0, 2, size=(600, 1)).astype(float) if p == 1 else rng.normal(size=(600, p))
    y = rng.normal(size=600)
    with _env(mode, z):
        m = MiterRegressor(n_estimators=40, random_state=1, n_jobs=1).fit(X, y)
    return float(np.std(m.predict(X)))


def test_noise_gives_flatter_models() -> None:
    # One candidate split on pure noise: its debiased gain is <= 0 about half the time.
    assert _noise_spread(1, "1") < _noise_spread(1, None)
    assert _noise_spread(1, "2", "1") <= _noise_spread(1, "1")
    # Many candidates: the maximum stays optimistic; the LCB stop with z = 3 removes most splits.
    assert _noise_spread(8, "2", "3") < 0.5 * _noise_spread(8, None)


def test_save_load_and_pickle(tmp_path) -> None:  # type: ignore[no-untyped-def]
    m = _fit("bin", 900, "2")
    p = _pred(m, "bin", 900)
    f = tmp_path / "m.json"
    m.save_model(str(f))
    np.testing.assert_array_equal(p, _pred(MiterClassifier.load_model(str(f)), "bin", 900))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 900))


def test_z_changes_mode_2_only() -> None:
    a = _pred(_fit("bin", 900, "2", "1"), "bin", 900)
    b = _pred(_fit("bin", 900, "2", "3"), "bin", 900)
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(
        _pred(_fit("bin", 900, "1", "1"), "bin", 900), _pred(_fit("bin", 900, "1", "3"), "bin", 900)
    )


@pytest.mark.parametrize(("mode", "z"), [("3", None), ("yes", None), ("2", "0"), ("2", "-1"), ("2", "x")])
def test_bad_spec_raises(mode: str, z: str | None) -> None:
    with pytest.raises(Exception, match="MITER_EXP_UGAIN"):
        _fit("bin", 300, mode, z)


def test_qhist_combination_raises() -> None:
    os.environ["MITER_EXP_QHIST"] = "6"
    try:
        with pytest.raises(Exception, match="MITER_EXP_UGAIN"):
            _fit("bin", 300, "1")
    finally:
        os.environ.pop("MITER_EXP_QHIST", None)


def _nosub_data(kind: str, n: int) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(21)
    X = rng.normal(size=(n, 7))
    X[rng.random(size=(n, 7)) < 0.15] = np.nan  # NaN bins on every numeric feature
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(7)])
    df["c3"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # K1 splits
    df["c12"] = pd.Categorical(rng.integers(0, 12, size=n).astype(str))  # grouped / CTR splits
    s = np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2]) - np.isnan(X[:, 3])
    s = s + 0.5 * (df["c12"].cat.codes.to_numpy() % 4) - 0.6 * (df["c3"].cat.codes.to_numpy() == 2)
    if kind == "reg":
        return df, s + rng.standard_t(3, size=n), MiterRegressor
    if kind == "bin":
        return df, (s + rng.logistic(size=n) > 0).astype(int), MiterClassifier
    return df, np.digitize(s + rng.normal(size=n), [-1.2, -0.3, 0.4, 1.2]), MiterClassifier  # 5 classes, shared


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5"])
@pytest.mark.parametrize("mode", ["1", "2"])
def test_q_subtraction_equals_direct_sums(kind: str, mode: str) -> None:
    # UGAIN builds the large child's Q histogram as parent - small (histogram subtraction).
    # MITER_EXP_UGAIN_NOSUB=1 (test hook) sums every histogram from the rows instead. The sums differ
    # only in their last bits, so the models must give the same predictions: depth 6, NaN bins,
    # categorical (K1, grouped, CTR) splits, bagging, H3 (binary <= 1,000 rows), 1 and 4 threads (40k rows:
    # the parallel and wave paths).
    cases: list[tuple[int, dict[str, Any]]] = [
        (900, {}),
        (5000, {"bagging_fraction": 0.7, "min_data_in_leaf": 3}),
        (40000, {"n_jobs": 4}),
        (40000, {"n_jobs": 1}),
    ]
    for n, kw in cases:
        X, y, est = _nosub_data(kind, n)
        params: dict[str, Any] = dict(n_estimators=12, max_depth=6, random_state=4, n_jobs=1, m_mult=0)
        params.update(kw)
        preds = []
        for nosub in (None, "1"):
            os.environ.pop("MITER_EXP_UGAIN_NOSUB", None)
            if nosub is not None:
                os.environ["MITER_EXP_UGAIN_NOSUB"] = nosub
            try:
                with _env(mode):
                    m = est(**params).fit(X, y)
            finally:
                os.environ.pop("MITER_EXP_UGAIN_NOSUB", None)
            preds.append(m.predict(X) if kind == "reg" else m.predict_proba(X))
        np.testing.assert_array_equal(preds[0], preds[1], err_msg=f"{kind} n={n} {kw}")


def test_nosub_hook_is_inert_without_ugain_and_validated_with_it() -> None:
    base = _pred(_fit("bin", 800, None), "bin", 800)
    os.environ["MITER_EXP_UGAIN_NOSUB"] = "1"
    try:
        np.testing.assert_array_equal(base, _pred(_fit("bin", 800, None), "bin", 800))
    finally:
        os.environ.pop("MITER_EXP_UGAIN_NOSUB", None)
    os.environ["MITER_EXP_UGAIN_NOSUB"] = "yes"
    try:
        with pytest.raises(Exception, match="MITER_EXP_UGAIN_NOSUB"):
            _fit("bin", 300, "1")
    finally:
        os.environ.pop("MITER_EXP_UGAIN_NOSUB", None)
