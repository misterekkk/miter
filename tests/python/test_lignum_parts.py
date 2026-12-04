"""Models above the lignum memory budget are predicted in ranges of rounds (MITER_LIGNUM_MAX_MB)."""

from __future__ import annotations

import miter
import numpy as np
import pandas as pd
import pytest
from miter import booster
from miter.booster import _lignum_parts


@pytest.fixture
def _big_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    """50 KB per tree, so that MITER_LIGNUM_MAX_MB=1 splits these small models in any tree form
    (built from oblivious trees lignum holds far less: see _lignum_kb_per_tree)."""
    monkeypatch.setattr(booster, "_lignum_kb_per_tree", lambda model: 50.0)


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
@pytest.mark.usefixtures("_big_trees")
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


@pytest.mark.usefixtures("_big_trees")
def test_parts_k_gt_3_fallback_to_evaluator(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    """C++-trained / JSON models with oblique k > 3 cannot export to lignum and must fall back in _predict_raw_parts."""
    import json
    from pathlib import Path

    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 5))
    y = (X[:, 0] + X[:, 1] > 0.0).astype(int)
    m = miter.MiterClassifier(n_estimators=80, early_stopping_rounds=None, m_mult=0, random_state=0).fit(X, y)
    p = Path(str(tmp_path)) / "k4.json"
    m.save_model(str(p), format_version=1)  # full trees: a "nodes" list per tree
    data = json.loads(p.read_text())
    # Patch node 0 of tree 0 to an oblique k=4 split (which lignum export rejects with ValueError).
    node0 = data["trees"][0]["nodes"][0]
    node0["kind"] = "oblique"
    node0["k"] = 4
    node0["features"] = [0, 1, 2, 3]
    node0["weights"] = [1, -1, 1, -1]
    node0["threshold"] = 0
    node0.pop("feature", None)
    node0.pop("threshold_u16", None)
    p.write_text(json.dumps(data))
    loaded = miter.MiterClassifier.load_model(str(p))

    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    parts = _lignum_parts(loaded._model, 0)
    assert parts is not None and len(parts) > 1
    got = loaded.predict_proba(X)
    loaded._lignum = lambda n: None  # type: ignore[method-assign]
    expected = loaded.__class__.predict_proba(loaded, X)
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


@pytest.mark.usefixtures("_big_trees")
def test_parts_mixed_dtype_numeric_dataframe_and_ctr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mixed-dtype numeric DataFrames, small batches (<64), and CTR models work bit-identically under parts."""
    rng = np.random.default_rng(11)
    n = 500
    X_num = pd.DataFrame({
        "f0": rng.normal(size=n).astype(np.float32),
        "f1": rng.integers(-20, 20, size=n, dtype=np.int64),
        "f2": rng.normal(size=n).astype(np.float64),
        "f3": rng.normal(size=n).astype(np.float32),
    })
    y_bin = (X_num["f0"] + 0.1 * X_num["f1"] > 0).astype(int).to_numpy()
    m_num = miter.MiterClassifier(n_estimators=120, early_stopping_rounds=None, random_state=0).fit(X_num, y_bin)

    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    assert _lignum_parts(m_num._model, 0) is not None
    for batch in (X_num, X_num.iloc[:17]):
        split_raw = m_num._predict_raw(batch)
        monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "0")
        whole_raw = m_num._predict_raw(batch)
        np.testing.assert_array_equal(split_raw.view(np.uint64), whole_raw.view(np.uint64))
        monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")

    # CTR + shared multiclass small batch (<64)
    X_cat, y_mc = _data("shared")
    X_cat["hi"] = pd.Categorical([f"h{v}" for v in rng.integers(0, 40, len(X_cat))])
    m_ctr = miter.MiterClassifier(
        n_estimators=60,
        early_stopping_rounds=None,
        multiclass_trees="shared",
        max_ctr_complexity=1,
        ctr_min_cardinality=0,
        ctr_combo_min_rows=0,
        random_state=0,
    ).fit(X_cat, y_mc)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "1")
    assert _lignum_parts(m_ctr._model, 0) is not None
    small = X_cat.iloc[:13]
    split_ctr = m_ctr._predict_raw(small)
    monkeypatch.setenv("MITER_LIGNUM_MAX_MB", "0")
    whole_ctr = m_ctr._predict_raw(small)
    np.testing.assert_array_equal(split_ctr.view(np.uint64), whole_ctr.view(np.uint64))
