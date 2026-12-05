"""num_iteration above the rounds the model holds is an error (as in CatBoost and XGBoost).

Early stopping keeps only the rounds up to best_iteration_. Such a num_iteration used to be capped
silently, so it returned the best-iteration prediction.
"""

from __future__ import annotations

from typing import Any

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import _prepare_predict_inputs


def _data(n: int = 400, cat: bool = False) -> tuple[Any, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=[f"f{i}" for i in range(4)])
    s = X.f0 + X.f1**2 - 1
    if cat:
        X["c"] = pd.Categorical(rng.choice(list("abcdef"), n))
        s = s + (X.c.cat.codes % 3)
    y = (s + 0.7 * rng.normal(size=n) > 0).astype(int).to_numpy()
    return (X if cat else X.to_numpy()), y


def _early_stopped(kind: str, cat: bool = False) -> tuple[Any, Any]:
    X, y = _data(cat=cat)
    tr, va = slice(0, 300), slice(300, None)
    Xtr = X.iloc[tr] if cat else X[tr]
    Xva = X.iloc[va] if cat else X[va]
    if kind == "reg":
        m: Any = miter.MiterRegressor(n_estimators=400, learning_rate=0.3, early_stopping_rounds=10)
    else:
        m = miter.MiterClassifier(n_estimators=400, learning_rate=0.3, early_stopping_rounds=10)
    m.fit(Xtr, y[tr], eval_set=[(Xva, y[va])])
    assert m._model.n_rounds == m.best_iteration_ < 400  # early stopping kept the best rounds only
    return m, Xva


@pytest.mark.parametrize("cat", [False, True])
@pytest.mark.parametrize("kind", ["reg", "clf"])
def test_num_iteration_past_kept_rounds_raises(kind: str, cat: bool) -> None:
    m, X = _early_stopped(kind, cat)
    kept = m.best_iteration_
    methods = [m.predict] if kind == "reg" else [m.predict, m.predict_proba]
    for method in methods:
        default = method(X)
        # up to the rounds held: unchanged
        np.testing.assert_array_equal(method(X, num_iteration=kept), default)
        assert not np.array_equal(m._predict_raw(X, num_iteration=1), m._predict_raw(X))
        for k in (kept + 1, kept + 50, 10**6):
            with pytest.raises(ValueError, match=rf"num_iteration={k} is more than the {kept}"):
                method(X, num_iteration=k)


def test_num_iteration_past_kept_rounds_raises_in_core() -> None:
    """The _core functions and lignum predictors (C++) reject it too."""
    m, X = _early_stopped("clf")
    kept = m._model.n_rounds
    arr = np.ascontiguousarray(X, dtype=np.float64)
    for fn in (_core.predict_raw_f64, _core.predict_proba_f64):
        fn(m._model, arr, kept)
        with pytest.raises(ValueError, match="num_iteration"):
            fn(m._model, arr, kept + 1)
    with pytest.raises(ValueError, match="num_iteration"):
        _core.predict_raw_f32(m._model, arr.astype(np.float32), kept + 1)
    _core.LignumPredictor(m._model, kept)
    with pytest.raises(ValueError, match="num_iteration"):
        _core.LignumPredictor(m._model, kept + 1)

    mc, Xc = _early_stopped("clf", cat=True)
    (n_rows, num_cols, vocabs, idx), _ = _prepare_predict_inputs(mc._model, Xc, True)  # type: ignore[misc]
    kept = mc._model.n_rounds
    for fn in (_core.predict_raw_mixed, _core.predict_proba_mixed):
        fn(mc._model, n_rows, num_cols, vocabs, idx, kept)
        with pytest.raises(ValueError, match="num_iteration"):
            fn(mc._model, n_rows, num_cols, vocabs, idx, kept + 1)


def test_num_iteration_without_early_stopping_and_after_load(tmp_path: Any) -> None:
    X, y = _data()
    m = miter.MiterRegressor(n_estimators=20, early_stopping_rounds=None).fit(X, y)
    np.testing.assert_array_equal(m.predict(X, num_iteration=20), m.predict(X))
    with pytest.raises(ValueError, match="num_iteration=21 is more than the 20"):
        m.predict(X, num_iteration=21)
    path = str(tmp_path / "m.json")
    m.save_model(path)
    loaded = miter.MiterRegressor.load_model(path)
    with pytest.raises(ValueError, match="num_iteration=21"):
        loaded.predict(X, num_iteration=21)


def test_num_iteration_past_kept_rounds_raises_when_predicted_in_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Models above the lignum memory budget (predicted in ranges of rounds) check it too."""
    from miter import booster

    m, X = _early_stopped("reg")
    # 500 KB per tree: a budget of 1 MB splits the model into ranges of 2 rounds
    monkeypatch.setattr(booster, "_lignum_kb_per_tree", lambda model: 500.0)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    kept = m.best_iteration_
    assert booster._lignum_parts(m._model, 0) is not None
    np.testing.assert_array_equal(m.predict(X, num_iteration=kept), m.predict(X))
    with pytest.raises(ValueError, match="num_iteration"):
        m.predict(X, num_iteration=kept + 1)
