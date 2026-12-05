"""Research switch MITER_EXP_CTR_ONLY (stage-6 prereg): in symmetric trees, categorical features that
are CTR candidates of the fit take no K1 (one-vs-rest / partition) split, only CTR splits. Off when
unset or "0"; leaf-wise trees (no CTRs) and fits without CTRs are unchanged."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor, _core
from miter.booster import _extract_mixed_predict_inputs

MC2 = {"max_cat_to_onehot": 2, "ctr_min_cardinality": 2}


def _data(n: int, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    c3 = rng.integers(0, 3, n)
    c40 = rng.integers(0, 40, n)
    X = pd.DataFrame({"x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    X["c2"] = pd.Categorical(rng.choice(["u", "v"], n))
    X["c3"] = pd.Categorical(np.array(["p", "q", "r"])[c3])
    X["c40"] = pd.Categorical([f"k{v}" for v in c40])
    z = 1.5 * (c3 == 1) - 1.0 * (c3 == 2) + 0.3 * np.sin(c40) + 0.3 * X["x0"].to_numpy()
    y = (z + rng.normal(scale=0.5, size=n) > 0.2).astype(int)
    return X, y


def _fit(monkeypatch: Any, on: str | None, **kw: Any) -> Any:
    if on is None:
        monkeypatch.delenv("MITER_EXP_CTR_ONLY", raising=False)
    else:
        monkeypatch.setenv("MITER_EXP_CTR_ONLY", on)
    X, y = _data(kw.pop("n", 600))
    args = dict(n_estimators=30, learning_rate=0.1, early_stopping_rounds=None, n_jobs=1, random_state=2)
    return MiterClassifier(**{**args, **kw}).fit(X, y), X


def _kinds(est: Any, tmp_path: Path) -> list[tuple[str, int]]:
    import json

    p = tmp_path / "m.json"
    est.save_model(str(p))
    out: list[tuple[str, int]] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if o.get("kind") in ("categorical", "ctr") and "feature" in o:
                out.append((o["kind"], int(o["feature"])))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(json.loads(p.read_text()))
    return out


def test_unset_and_zero_are_off(monkeypatch: Any) -> None:
    a, X = _fit(monkeypatch, None, **MC2)
    b, _ = _fit(monkeypatch, "0", **MC2)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_ctr_candidates_take_no_k1_split(monkeypatch: Any, tmp_path: Path) -> None:
    off, X = _fit(monkeypatch, None, **MC2)
    on, _ = _fit(monkeypatch, "1", **MC2)
    k_off, k_on = _kinds(off, tmp_path), _kinds(on, tmp_path)
    c2, c3, c40 = (list(X.columns).index(c) for c in ("c2", "c3", "c40"))
    assert any(k == "categorical" and f in (c3, c40) for k, f in k_off)  # today: K1 splits on them
    assert not any(k == "categorical" and f in (c3, c40) for k, f in k_on)
    assert on._model.n_ctr_tables > 0  # the 3-value signal is reached through CTRs
    assert not np.array_equal(off.predict_proba(X), on.predict_proba(X))
    assert c2 not in {f for k, f in k_on if k == "ctr"}  # 2 values: no CTR candidate


def test_default_bounds_keep_low_cardinality_k1(monkeypatch: Any, tmp_path: Path) -> None:
    # Default bounds (CTR above 4 categories): c3 is no CTR candidate and keeps its K1 splits.
    on, X = _fit(monkeypatch, "1")
    c40 = list(X.columns).index("c40")
    assert not any(k == "categorical" and f == c40 for k, f in _kinds(on, tmp_path))


@pytest.mark.parametrize("kw", [{"grow_policy": "leafwise"}, {"max_ctr_complexity": 0}])
def test_inactive_without_ctrs(monkeypatch: Any, kw: dict[str, Any]) -> None:
    a, X = _fit(monkeypatch, None, **MC2, **kw)
    b, _ = _fit(monkeypatch, "1", **MC2, **kw)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("n", [300, 3000])
def test_threads_save_load_pickle_bitwise(monkeypatch: Any, tmp_path: Path, n: int) -> None:
    one, X = _fit(monkeypatch, "1", n=n, **MC2)
    four, _ = _fit(monkeypatch, "1", n=n, n_jobs=4, **MC2)
    T = X.iloc[:200].copy()
    for c in ("c3", "c40"):
        v = T[c].astype(object)
        v.iloc[:5] = "UNSEEN"
        v.iloc[5:10] = None
        T[c] = pd.Categorical(v)
    p1 = one.predict_proba(T)
    np.testing.assert_array_equal(p1, four.predict_proba(T))
    path = tmp_path / "m.json"
    one.save_model(str(path))
    np.testing.assert_array_equal(p1, MiterClassifier.load_model(str(path)).predict_proba(T))
    np.testing.assert_array_equal(p1, pickle.loads(pickle.dumps(one)).predict_proba(T))


def test_regression_and_multiclass_run(monkeypatch: Any) -> None:
    monkeypatch.setenv("MITER_EXP_CTR_ONLY", "1")
    X, y = _data(500)
    MiterRegressor(n_estimators=10, n_jobs=1, early_stopping_rounds=None, **MC2).fit(X, y.astype(float))
    ym = (y + (X["x1"].to_numpy() > 0)).astype(int)
    MiterClassifier(n_estimators=10, n_jobs=1, early_stopping_rounds=None, **MC2).fit(X, ym)


@pytest.mark.parametrize("n", [300, 3000])
def test_lignum_parity(monkeypatch: Any, tmp_path: Path, n: int) -> None:
    est, X = _fit(monkeypatch, "1", n=n, **MC2)
    model = est._model
    nr, num, vocab, idx = _extract_mixed_predict_inputs(X, model, fitted_on_dataframe=True)
    ref = np.asarray(_core.predict_raw_mixed(model, nr, num, vocab, idx, 0)).reshape(len(X), -1)
    np.testing.assert_array_equal(np.asarray(est._predict_raw(X)).reshape(len(X), -1), ref)
    lignum = pytest.importorskip("lignum")
    monkeypatch.setenv("LIGNUM_CACHE_DIR", str(tmp_path / "lc"))
    path = tmp_path / "model.bin"
    _core.LignumPredictor(model, 0).save(str(path))
    for binned in (True, False):
        got = lignum.load(path, binned=binned).predict(X, raw_score=True)
        np.testing.assert_array_equal(np.asarray(got).reshape(len(X), -1), ref)
