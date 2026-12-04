"""With MITER_EXP_COMPACT_TREES=1 the lignum predictor is built from the oblivious trees (lignum's
symmetric kernel only, no node trees): its predictions equal the full-form predictor's and
miter's evaluator bit for bit, and save() still writes the full-form lignum file."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import (
    _eval_raw,
    _lignum_kb_per_tree,
    _lignum_parts,
    _prepare_predict_inputs,
)


@pytest.fixture(autouse=True)
def _reset_switch() -> Iterator[None]:
    yield
    _core._set_compact_trees(-1)


def _data(n: int = 700, seed: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "small": pd.Categorical(rng.integers(0, 6, n).astype(str)),
            "big": pd.Categorical(rng.integers(0, 40, n).astype(str)),
        }
    )
    X.loc[rng.random(n) < 0.08, "a"] = np.nan
    z = (
        X["a"].fillna(-1).to_numpy()
        + X["b"].to_numpy() * X["c"].to_numpy()
        + (X["small"].cat.codes.to_numpy() % 3) * 0.6
        + (X["big"].cat.codes.to_numpy() % 5) * 0.15
        + 0.3 * rng.normal(size=n)
    )
    return X, z


CASES: list[tuple[str, int, dict[str, Any]]] = [
    ("bin", 2, {}),
    ("bin", 2, {"max_depth": 8, "k_proj": 3, "n_jobs": 4}),
    ("reg", 1, {"max_depth": 3, "max_ctr_complexity": 3}),
    ("multi", 3, {"multiclass_trees": "per_class"}),
    ("multi", 5, {"multiclass_trees": "shared", "max_depth": 7}),
    ("multi", 11, {"multiclass_trees": "shared", "max_depth": 2}),
]


def _fit(task: str, k: int, kw: dict[str, Any]) -> tuple[Any, pd.DataFrame]:
    _core._set_compact_trees(1)
    X, z = _data()
    y = z if task == "reg" else np.digitize(z, np.quantile(z, np.linspace(0, 1, k + 1)[1:-1]))
    Est = miter.MiterRegressor if task == "reg" else miter.MiterClassifier
    params = {"n_estimators": 30, "learning_rate": 0.3, "random_state": 2, "early_stopping_rounds": None, **kw}
    return Est(**params).fit(X, y), X


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


@pytest.mark.parametrize(("task", "k", "kw"), CASES)
def test_oblivious_predictor_equals_full_form(task: str, k: int, kw: dict[str, Any], tmp_path: Path) -> None:
    m, X = _fit(task, k, kw)
    model = m._model
    assert _core._lignum_shape(model)[1]
    lp = _core.LignumPredictor(model, 0)
    assert lp.symmetric_only and lp.binned
    inputs = [X, X.iloc[:5], X.iloc[:70]]
    got = [m._predict_raw(x) for x in inputs]
    prefix = m._predict_raw(X, num_iteration=7)
    # The same model through the full-form predictor (switch off) and through the evaluator.
    _core._set_compact_trees(0)
    assert not _core._lignum_shape(model)[1]
    assert not _core.LignumPredictor(model, 0).symmetric_only
    m._lignum_cache = {}
    for x, g in zip(inputs, got, strict=True):
        np.testing.assert_array_equal(_bits(g), _bits(m._predict_raw(x)))
        mixed, dense = _prepare_predict_inputs(model, x, True)
        np.testing.assert_array_equal(_bits(g), _bits(_eval_raw(model, mixed, dense, 0)))
    np.testing.assert_array_equal(_bits(prefix), _bits(m._predict_raw(X, num_iteration=7)))
    # save() of a predictor built from oblivious trees writes the full-form file.
    full_file, compact_file = tmp_path / "full.bin", tmp_path / "compact.bin"
    _core.LignumPredictor(model, 0).save(str(full_file))
    _core._set_compact_trees(1)
    lp.save(str(compact_file))
    assert compact_file.read_bytes() == full_file.read_bytes()


@pytest.mark.parametrize(
    ("task", "k", "kw"),
    [
        ("multi", 5, {"multiclass_trees": "shared", "max_depth": 7, "n_estimators": 150}),
        ("multi", 3, {"multiclass_trees": "per_class", "max_depth": 8, "n_estimators": 120}),
    ],
)
def test_oblivious_predictor_in_parts(task: str, k: int, kw: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Ranges of rounds built from oblivious trees chain to the whole model bit for bit."""
    m, X = _fit(task, k, kw)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "0")
    whole = m._predict_raw(X)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    m._lignum_cache = {}
    parts = _lignum_parts(m._model, 0)
    assert parts is not None and len(parts) > 1
    np.testing.assert_array_equal(_bits(m._predict_raw(X)), _bits(whole))


def test_kb_per_tree_estimate() -> None:
    m, _ = _fit("multi", 5, {"multiclass_trees": "shared", "max_depth": 7})
    oblivious = _lignum_kb_per_tree(m._model)
    _core._set_compact_trees(0)
    full = _lignum_kb_per_tree(m._model)
    # 2^7 leaves of 5 values: the leaf table is 5.1 KB.
    assert 5.1 < oblivious < 10 < full


def test_no_cache_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """MITER_EXP_LIGNUM_CACHE=0 builds the predictor per call and keeps nothing, same predictions."""
    m, X = _fit("multi", 5, {"multiclass_trees": "shared", "max_depth": 7})
    cached = m._predict_raw(X)
    assert m._lignum_cache
    m._lignum_cache = {}
    monkeypatch.setenv("MITER_EXP_LIGNUM_CACHE", "0")
    np.testing.assert_array_equal(_bits(m._predict_raw(X)), _bits(cached))
    assert not m._lignum_cache
