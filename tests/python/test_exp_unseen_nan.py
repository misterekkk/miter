"""MITER_EXP_UNSEEN_NAN (TabArena wrapper): categorical values no training row had predict as NaN."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest

_STUBS = [
    "autogluon",
    "autogluon.common",
    "autogluon.common.features",
    "autogluon.common.features.types",
    "autogluon.core",
    "autogluon.core.constants",
    "autogluon.core.models",
]


@pytest.fixture
def tabarena() -> Iterator[Any]:
    """miter.tabarena imported against minimal autogluon stubs (autogluon is not a dependency)."""
    saved = {name: sys.modules.get(name) for name in [*_STUBS, "miter.tabarena"]}
    try:
        for name in _STUBS:
            sys.modules[name] = types.ModuleType(name)
        t = sys.modules["autogluon.common.features.types"]
        t.R_CATEGORY, t.R_FLOAT, t.R_INT, t.R_OBJECT = (
            "category",
            "float",
            "int",
            "object",
        )  # type: ignore[attr-defined]
        c = sys.modules["autogluon.core.constants"]
        c.BINARY, c.MULTICLASS, c.REGRESSION = "binary", "multiclass", "regression"  # type: ignore[attr-defined]
        sys.modules["autogluon.core.models"].AbstractModel = object  # type: ignore[attr-defined]
        sys.modules.pop("miter.tabarena", None)
        import miter.tabarena as mod

        yield mod
    finally:
        for name, m in saved.items():
            if m is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = m


def _data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    cats = [f"l{i}" for i in range(30)]
    lv = rng.integers(0, 20, n)  # training-like rows use levels l0..l19
    x = rng.normal(size=n)
    eff = np.linspace(-1, 1, 30)
    y = (rng.random(n) < 1 / (1 + np.exp(-(eff[lv] + x)))).astype(int)
    df = pd.DataFrame(
        {"c": pd.Categorical([cats[i] for i in lv], categories=cats), "x": x}
    )
    return df, y


def _model(mod: Any, problem_type: str = "binary") -> Any:
    m = mod.MiterModel()
    m.problem_type = problem_type
    m.random_seed = 0
    m.params_trained = {}
    m.preprocess = lambda X, **kw: X
    m._get_model_params = lambda: {
        "n_estimators": 30,
        "learning_rate": 0.1,
        "k_proj": 0,
    }
    return m


def _test_rows() -> pd.DataFrame:
    cats = [f"l{i}" for i in range(30)]
    df, _ = _data(400, 7)
    df["c"] = pd.Categorical(
        np.where(np.arange(400) % 4 == 0, "l25", df["c"].astype(str)), categories=cats
    )
    df.loc[5, "c"] = np.nan
    return df


def test_env_values(tabarena: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MITER_EXP_UNSEEN_NAN", raising=False)
    assert tabarena._unseen_nan_from_env() is False
    monkeypatch.setenv("MITER_EXP_UNSEEN_NAN", "0")
    assert tabarena._unseen_nan_from_env() is False
    monkeypatch.setenv("MITER_EXP_UNSEEN_NAN", "1")
    assert tabarena._unseen_nan_from_env() is True
    monkeypatch.setenv("MITER_EXP_UNSEEN_NAN", "yes")
    with pytest.raises(ValueError, match="MITER_EXP_UNSEEN_NAN"):
        tabarena._unseen_nan_from_env()


def test_unseen_to_nan_maps_only_unseen_values(tabarena: Any) -> None:
    train = pd.DataFrame(
        {
            "c": pd.Categorical(["a", "b", None, "a"], categories=["a", "b", "z"]),
            "x": [1.0, 2, 3, 4],
        }
    )
    seen = tabarena._seen_levels(train)
    assert list(seen) == ["c"] and set(seen["c"]) == {"a", "b"}
    test = pd.DataFrame(
        {
            "c": pd.Categorical(["a", "z", None, "b"], categories=["a", "b", "z"]),
            "x": [1.0, 2, 3, 4],
        }
    )
    out = tabarena._unseen_to_nan(test, seen)
    assert out["c"].isna().tolist() == [False, True, True, False]
    assert isinstance(out["c"].dtype, pd.CategoricalDtype)
    assert test["c"].isna().tolist() == [False, False, True, False]  # input untouched
    same = pd.DataFrame(
        {"c": pd.Categorical(["a", "b"], categories=["a", "b", "z"]), "x": [1.0, 2]}
    )
    assert tabarena._unseen_to_nan(same, seen) is same  # no copy when nothing changes


@pytest.mark.parametrize("problem_type", ["binary", "regression"])
def test_off_is_the_plain_wrapper_and_on_predicts_unseen_as_nan(
    tabarena: Any, monkeypatch: pytest.MonkeyPatch, problem_type: str
) -> None:
    X, y = _data(600, 0)
    if problem_type == "regression":
        y = y.astype(float) + X["x"].to_numpy()
    Xt = _test_rows()
    monkeypatch.delenv("MITER_EXP_UNSEEN_NAN", raising=False)
    off = _model(tabarena, problem_type)
    off._fit(X, y)
    assert off._seen_levels is None
    monkeypatch.setenv("MITER_EXP_UNSEEN_NAN", "1")
    on = _model(tabarena, problem_type)
    on._fit(X, y)
    monkeypatch.delenv(
        "MITER_EXP_UNSEEN_NAN"
    )  # read at fit: prediction does not need the switch
    # training is unchanged: the same trees
    from miter import _core

    assert _core.model_to_json(off.model._model, 3) == _core.model_to_json(
        on.model._model, 3
    )
    p_off, p_on = off._predict_proba(Xt), on._predict_proba(Xt)
    unseen = (Xt["c"].astype(object) == "l25").to_numpy()
    np.testing.assert_array_equal(
        p_off[~unseen], p_on[~unseen]
    )  # seen rows and NaN rows identical
    Xn = Xt.copy()
    Xn["c"] = Xn["c"].where(~unseen)
    np.testing.assert_array_equal(
        p_on, off._predict_proba(Xn)
    )  # unseen rows = the NaN prediction
