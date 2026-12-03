"""Models above the lignum memory budget are predicted in ranges of rounds (MITER_LIGNUM_MAX_MB)."""

from __future__ import annotations

import miter
import numpy as np
import pandas as pd
import pytest
from miter.booster import _lignum_parts


def _data(kind: str) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    X.loc[rng.random(n) < 0.05, "f2"] = np.nan
    X["c"] = pd.Categorical(rng.choice(list("abcde"), n))
    s = X.f0 + X.f1 * X.f3 + (X.c.cat.codes % 3)
    if kind == "reg":
        return X, (s + rng.normal(size=n) * 0.3).to_numpy()
    if kind == "bin":
        return X, (s > 0.5).astype(int).to_numpy()
    return X, pd.qcut(s, 6, labels=False).to_numpy()


@pytest.mark.parametrize("inputs", ["mixed", "f64", "f32"])
@pytest.mark.parametrize("kind", ["reg", "bin", "shared", "per_class"])
def test_parts_match_whole(kind: str, inputs: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each range adds its trees to the previous ranges' raw scores: bit for bit the whole model."""
    X, y = _data(kind)
    if inputs != "mixed":  # numeric matrices: lignum's direct and column paths
        X = X.drop(columns="c").to_numpy(dtype=np.float64 if inputs == "f64" else np.float32)
    if kind == "reg":
        m = miter.MiterRegressor(n_estimators=120, early_stopping_rounds=None, random_state=0)
    else:
        kw = {"multiclass_trees": kind} if kind in ("shared", "per_class") else {}
        m = miter.MiterClassifier(n_estimators=120, early_stopping_rounds=None, random_state=0, **kw)
    m.fit(X, y)
    pred = m.predict if kind == "reg" else m.predict_proba
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "0")
    m._lignum_cache = {}
    whole = pred(X)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    parts = _lignum_parts(m._model, 0)
    assert parts is not None and len(parts) > 1
    assert parts[0][0] == 0 and parts[-1][1] == m._model.best_iteration
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:], strict=False))
    m._lignum_cache = {}
    split = pred(X)
    np.testing.assert_array_equal(split.view(np.uint64), whole.view(np.uint64))
    # a prefix of the rounds (num_iteration) is split too, and matches the unsplit prefix
    split50 = m._predict_raw(X, num_iteration=50)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "0")
    unsplit50 = m._predict_raw(X, num_iteration=50)
    np.testing.assert_array_equal(split50.view(np.uint64), unsplit50.view(np.uint64))
    # and both equal miter's own evaluator
    m._lignum = lambda n: None  # type: ignore[method-assign]
    evaluator = m._predict_raw(X)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    np.testing.assert_array_equal(m.__class__._predict_raw(m, X).view(np.uint64), evaluator.view(np.uint64))


def test_small_model_not_split(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _data("bin")
    m = miter.MiterClassifier(n_estimators=20, early_stopping_rounds=None, random_state=0).fit(X, y)
    monkeypatch.delenv("MITER_LIGNUM_MAX_MB", raising=False)
    assert _lignum_parts(m._model, 0) is None
