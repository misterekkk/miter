"""MITER_EXP_CTRREG=borders (research switch, off by default; src/core/exp_ctrreg.hpp): regression CTRs on the
target binarized at CatBoost's MinEntropy border (the share of rows above it, priors 0, 0.5, 1). Here: the model's
CTR tables against a numpy reference, run and thread-count determinism, save/load and pickle, the off switch."""

from __future__ import annotations

import json
import os
import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterRegressor, _core


@contextmanager
def _ctrreg(value: str | None) -> Iterator[None]:
    old = os.environ.get("MITER_EXP_CTRREG")
    if value is None:
        os.environ.pop("MITER_EXP_CTRREG", None)
    else:
        os.environ["MITER_EXP_CTRREG"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MITER_EXP_CTRREG", None)
        else:
            os.environ["MITER_EXP_CTRREG"] = old


def _data(n: int = 900, seed: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 12, n)
    x = rng.normal(size=n)
    y = 0.4 * (c % 5) + 0.5 * x + 0.3 * rng.normal(size=n)
    y[rng.choice(n, 6, replace=False)] += 200.0  # a few extreme targets
    df = pd.DataFrame({"x": x, "c": pd.Categorical([f"k{v}" for v in c])})
    return df, y


def _fit(df: pd.DataFrame, y: np.ndarray, n_jobs: int = 1) -> MiterRegressor:
    return MiterRegressor(
        n_estimators=30,
        learning_rate=0.2,
        grow_policy="symmetric",
        max_depth=4,
        max_ctr_complexity=1,
        early_stopping_rounds=None,
        n_jobs=n_jobs,
        random_state=11,
    ).fit(df, y)


def _min_entropy_border(y: np.ndarray) -> float:
    """numpy copy of CatBoost's MinEntropy border with one border (unweighted counts)."""
    v, cnt = np.unique(y, return_counts=True)
    cum = np.cumsum(cnt)[:-1].astype(np.float64)
    n = float(len(y))

    def pen(w: np.ndarray) -> np.ndarray:
        return w * np.log(w + 1e-8)

    t = int(np.argmin(pen(cum) + pen(n - cum)))
    return float(0.5 * v[t] + 0.5 * v[t + 1])


def _tables(m: MiterRegressor) -> list[dict[str, Any]]:
    return list(json.loads(_core.model_to_json(m._model)).get("ctr_tables", []))


def test_tables_equal_numpy_reference() -> None:
    df, y = _data()
    with _ctrreg("borders"):
        m = _fit(df, y)
    tabs = [t for t in _tables(m) if t["kind"] == 0]
    assert tabs, "no TargetMean CTR table: the test does not exercise the switch"
    b = _min_entropy_border(y)
    above = (
        pd.Series(y > b)
        .groupby(df["c"].astype(str), observed=True)
        .agg(["sum", "count"])
    )
    for t in tabs:
        prior = t["default_value"]
        assert prior in (0.0, 0.5, 1.0)
        ref = np.sort(
            ((above["sum"] + prior) / (above["count"] + 1.0)).to_numpy(np.float32)
        )
        got = np.sort(np.asarray(t["values"], dtype=np.float32))
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=0)
    with _ctrreg(None):
        off = _fit(df, y)
    # MEAN: tables hold category means of y, pulled above 1 by the extreme targets.
    assert max(max(t["values"]) for t in _tables(off) if t["kind"] == 0) > 1.0


def test_determinism_save_load_and_off_switch(tmp_path: Path) -> None:
    df, y = _data(seed=5)
    with _ctrreg("borders"):
        m1 = _fit(df, y, n_jobs=1)
        m1b = _fit(df, y, n_jobs=1)
        m4 = _fit(df, y, n_jobs=4)
    p1 = m1.predict(df)
    np.testing.assert_array_equal(p1, m1b.predict(df))
    np.testing.assert_array_equal(p1, m4.predict(df))
    path = tmp_path / "ctrreg.json"
    m1.save_model(str(path))
    np.testing.assert_array_equal(p1, MiterRegressor.load_model(str(path)).predict(df))
    np.testing.assert_array_equal(p1, pickle.loads(pickle.dumps(m1)).predict(df))
    with _ctrreg(None):
        off = _fit(df, y)
        # The switch acts at fit only: prediction of a borders model does not read it.
        np.testing.assert_array_equal(p1, m1.predict(df))
    with _ctrreg("off"):
        off2 = _fit(df, y)
    np.testing.assert_array_equal(off.predict(df), off2.predict(df))
    assert not np.array_equal(off.predict(df), p1)


def test_unknown_value_raises() -> None:
    df, y = _data(n=200)
    with _ctrreg("median"), pytest.raises(ValueError, match="MITER_EXP_CTRREG"):
        _fit(df, y)
