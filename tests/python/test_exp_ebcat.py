"""MITER_EXP_EBCAT (research switch): empirical-Bayes (DerSimonian-Laird) shrinkage of the
per-category gradient sums before the grouped (partition) categorical split search, symmetric and
leaf-wise trees (exp/ebcat, notes/idcat/EBCAT_PREREG_DRAFT.md)."""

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
from miter import MiterClassifier, MiterRegressor

KEYS = ("MITER_EXP_EBCAT", "MITER_EXP_PSEL", "MITER_EXP_UGAIN", "MITER_EXP_QHIST")


@contextmanager
def _env(**vals: str) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in KEYS}
    for k in KEYS:
        os.environ.pop(k, None)
    for name, val in vals.items():
        os.environ["MITER_EXP_" + name.upper()] = val
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _data(kind: str, n: int) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(n, 4))
    X[::7, 2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # one-hot K1 splits
    df["c_mid"] = pd.Categorical(rng.integers(0, 12, size=n).astype(str))  # grouped, signal
    df["c_noise"] = pd.Categorical(rng.integers(0, 60, size=n).astype(str))  # grouped, noise
    eff = np.array([0.8, -0.6, 0.0, 0.5, -0.9, 0.3, 0.0, -0.2, 0.7, -0.4, 0.1, 0.0])
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    s = s + eff[df["c_mid"].cat.codes.to_numpy()]
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc3":  # per-class trees (K < 4)
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]), MiterClassifier


def _fit(kind: str, n: int, env: dict[str, str], **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(
        n_estimators=25, random_state=3, n_jobs=1, early_stopping_rounds=None
    )
    params.update(kw)
    with _env(**env):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


def _cat_splits(m: Any, tmp: Path, feature: int) -> int:
    """Categorical (K1) splits on `feature` over all trees of the model."""
    f = tmp / "m.json"
    m.save_model(str(f))
    count = 0
    for t in json.loads(f.read_text())["trees"]:
        for nd in t.get("levels", []) + t.get("nodes", []):
            if nd.get("kind") == "categorical" and nd.get("feature") == feature:
                count += 1
    return count


KINDS = ["reg", "bin", "mc3", "mc"]
POLICIES = ["symmetric", "leafwise"]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kind", KINDS)
def test_off_is_unchanged_and_on_changes_the_model(kind: str, policy: str) -> None:
    if policy == "leafwise" and kind == "mc":
        pytest.skip("leaf-wise multiclass is per-class trees, covered by mc3")
    base = _pred(_fit(kind, 800, {}, grow_policy=policy), kind, 800)
    np.testing.assert_array_equal(
        base, _pred(_fit(kind, 800, {"ebcat": "0"}, grow_policy=policy), kind, 800)
    )
    on = _pred(_fit(kind, 800, {"ebcat": "1"}, grow_policy=policy), kind, 800)
    assert not np.array_equal(base, on)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("env", [{"ebcat": "1"}, {"ebcat": "1", "psel": "1"}])
def test_thread_count_independent(kind: str, env: dict[str, str]) -> None:
    # 40k rows: the parallel categorical path runs.
    a = _pred(_fit(kind, 40000, env, n_estimators=6, n_jobs=1), kind, 40000)
    b = _pred(_fit(kind, 40000, env, n_estimators=6, n_jobs=4), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["bin", "mc3"])
def test_thread_count_independent_leafwise(kind: str) -> None:
    kw: dict[str, Any] = dict(n_estimators=6, grow_policy="leafwise")
    a = _pred(_fit(kind, 40000, {"ebcat": "1"}, n_jobs=1, **kw), kind, 40000)
    b = _pred(_fit(kind, 40000, {"ebcat": "1"}, n_jobs=4, **kw), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("policy", POLICIES)
def test_save_load_and_pickle(tmp_path: Path, policy: str) -> None:
    m = _fit("bin", 600, {"ebcat": "1"}, grow_policy=policy)
    p = _pred(m, "bin", 600)
    for fv in (None, 1):
        m.save_model(str(tmp_path / "m.json"), format_version=fv)
        loaded = MiterClassifier.load_model(str(tmp_path / "m.json"))
        np.testing.assert_array_equal(p, _pred(loaded, "bin", 600))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 600))


def test_psel_composes() -> None:
    # PSEL ranks the families on EBCAT's shrunken gains: a model of its own.
    e = _pred(_fit("bin", 900, {"ebcat": "1"}), "bin", 900)
    p = _pred(_fit("bin", 900, {"psel": "1"}), "bin", 900)
    ep = _pred(_fit("bin", 900, {"ebcat": "1", "psel": "1"}), "bin", 900)
    assert not np.array_equal(ep, e)
    assert not np.array_equal(ep, p)
    np.testing.assert_array_equal(
        ep, _pred(_fit("bin", 900, {"ebcat": "1", "psel": "1"}), "bin", 900)
    )


def _noise_cat(n: int, levels: int, seed: int, signal: float) -> tuple[pd.DataFrame, np.ndarray]:
    """A numeric signal x and a categorical c with `levels` levels; y = x + signal * effect(c)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    c = rng.integers(0, levels, size=n)
    eff = rng.choice([-1.0, 1.0], size=levels)
    y = 0.5 * x + signal * eff[c] + rng.normal(size=n)
    X = pd.DataFrame({"x": x, "c": pd.Categorical([f"L{v}" for v in c])})
    return X, y


@pytest.mark.parametrize("policy", POLICIES)
def test_noise_categorical_takes_no_partition_split(tmp_path: Path, policy: str) -> None:
    # 100 pure-noise levels: the unshrunken search memorises the noise (many partition splits on
    # c); with EBCAT tau2 is 0 at almost every node / level, so (almost) none.
    base = 0
    eb = 0
    for seed in range(3):
        X, y = _noise_cat(1500, 100, seed, 0.0)
        kw: dict[str, Any] = dict(
            n_estimators=30,
            random_state=seed,
            n_jobs=1,
            grow_policy=policy,
            max_ctr_complexity=0,
            early_stopping_rounds=None,
        )
        with _env():
            base += _cat_splits(MiterRegressor(**kw).fit(X, y), tmp_path, 1)
        with _env(ebcat="1"):
            eb += _cat_splits(MiterRegressor(**kw).fit(X, y), tmp_path, 1)
    assert base >= 30, base
    assert eb <= 0.1 * base, (eb, base)


@pytest.mark.parametrize("policy", POLICIES)
def test_strong_categorical_signal_still_splits(tmp_path: Path, policy: str) -> None:
    X, y = _noise_cat(1500, 20, 0, 1.0)
    kw: dict[str, Any] = dict(
        n_estimators=20,
        random_state=0,
        n_jobs=1,
        grow_policy=policy,
        max_ctr_complexity=0,
        early_stopping_rounds=None,
    )
    with _env(ebcat="1"):
        m = MiterRegressor(**kw).fit(X, y)
    # Every tree's first split is the categorical partition (20 levels, effects +-1: the signal
    # is far above the noise). Leaf-wise, the deeper re-splits on c that chase the leftover noise
    # are mostly gone (not asserted).
    m.save_model(str(tmp_path / "s.json"))
    for t in json.loads((tmp_path / "s.json").read_text())["trees"]:
        first = (t.get("levels") or t.get("nodes"))[0]
        assert first["kind"] == "categorical" and first["feature"] == 1, first


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("val", ["2", "yes", "on"])
def test_bad_value_raises(policy: str, val: str) -> None:
    with pytest.raises(Exception, match="MITER_EXP_EBCAT"):
        _fit("bin", 300, {"ebcat": val}, grow_policy=policy)


def test_not_combined_with_qhist() -> None:
    with pytest.raises(Exception, match="MITER_EXP_EBCAT cannot be combined"):
        _fit("bin", 300, {"ebcat": "1", "qhist": "6"})


@pytest.mark.parametrize("ugain", ["1", "pq"])
def test_combines_with_ugain(ugain: str) -> None:
    # The shrunken partition is scored by its posterior expected gain (tests/python/test_exp_noise.py).
    a = _pred(_fit("bin", 800, {"ebcat": "1", "ugain": ugain}), "bin", 800)
    b = _pred(_fit("bin", 800, {"ugain": ugain}), "bin", 800)
    assert np.isfinite(a).all()
    assert not np.array_equal(a, b)


def test_leafwise_does_not_warn() -> None:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _fit("bin", 300, {"ebcat": "1"}, grow_policy="leafwise")


# MITER_EXP_EBCAT=ctr=trend (tracker ebcat-ctr-token): the CTR bins are shrunk toward a per-leaf
# line in the CTR value (an empirical-Bayes meta-regression), not toward the leaf mean.


def _ctr_splits(m: Any, tmp: Path) -> int:
    f = tmp / "c.json"
    m.save_model(str(f))
    return sum(
        nd.get("kind") == "ctr"
        for t in json.loads(f.read_text())["trees"]
        for nd in t.get("levels", []) + t.get("nodes", [])
    )


@pytest.mark.parametrize("kind", KINDS)
def test_ctr_trend_changes_the_model_and_is_deterministic(kind: str) -> None:
    full = _pred(_fit(kind, 800, {"ebcat": "full", "ugain": "pq"}), kind, 800)
    tr = _pred(_fit(kind, 800, {"ebcat": "full,ctr=trend", "ugain": "pq"}), kind, 800)
    assert np.isfinite(tr).all()
    assert not np.array_equal(full, tr)
    np.testing.assert_array_equal(
        tr, _pred(_fit(kind, 800, {"ebcat": "full,ctr=trend", "ugain": "pq"}), kind, 800)
    )
    # "ctr=trend" implies ctr: the same model as "1,ctr,ctr=trend".
    np.testing.assert_array_equal(
        _pred(_fit(kind, 800, {"ebcat": "ctr=trend"}), kind, 800),
        _pred(_fit(kind, 800, {"ebcat": "1,ctr,ctr=trend"}), kind, 800),
    )


@pytest.mark.parametrize("ugain", ["", "pq"])
def test_ctr_trend_without_ctr_features_is_bit_identical(ugain: str) -> None:
    # Only the CTR jobs change: without CTR candidates the model is that of "full".
    env = {"ugain": ugain} if ugain else {}
    a = _pred(_fit("bin", 800, {"ebcat": "full", **env}, max_ctr_complexity=0), "bin", 800)
    b = _pred(
        _fit("bin", 800, {"ebcat": "full,ctr=trend", **env}, max_ctr_complexity=0), "bin", 800
    )
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("val", ["ctr=foo", "trend", "ctr=", "full,ctr=Trend"])
def test_ctr_trend_bad_value_raises(val: str) -> None:
    with pytest.raises(Exception, match="MITER_EXP_EBCAT"):
        _fit("bin", 300, {"ebcat": val})


@pytest.mark.parametrize("kind", ["reg", "mc"])
def test_ctr_trend_thread_count_independent(kind: str) -> None:
    env = {"ebcat": "full,ctr=trend", "ugain": "pq"}
    a = _pred(_fit(kind, 40000, env, n_estimators=6, n_jobs=1), kind, 40000)
    b = _pred(_fit(kind, 40000, env, n_estimators=6, n_jobs=4), kind, 40000)
    np.testing.assert_array_equal(a, b)


def test_ctr_trend_save_load() -> None:
    m = _fit("bin", 600, {"ebcat": "full,ctr=trend", "ugain": "pq"})
    p = _pred(m, "bin", 600)
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 600))


def test_ctr_trend_noise_and_signal(tmp_path: Path) -> None:
    # 100 levels, 15 rows each. Pure noise: well under half the CTR splits made without the ctr
    # token (the trend is one charged degree of freedom, like an ordered feature under UGAIN;
    # "full" removes a little more). A weak per-level effect (+-0.3 sd): the exchangeable
    # shrinkage removes most CTR splits; the trend (the CTR's order is the signal) keeps more.
    kw: dict[str, Any] = dict(n_estimators=30, n_jobs=1, early_stopping_rounds=None)
    counts: dict[tuple[float, str], int] = {}
    for signal in (0.0, 0.3):
        for seed in range(2):
            X, y = _noise_cat(1500, 100, seed, signal)
            for eb in ("full", "full,ctr=trend", "1,pen,smooth"):
                with _env(ebcat=eb, ugain="pq"):
                    m = MiterRegressor(random_state=seed, **kw).fit(X, y)
                key = (signal, eb)
                counts[key] = counts.get(key, 0) + _ctr_splits(m, tmp_path)
    assert counts[(0.0, "full,ctr=trend")] <= 0.5 * counts[(0.0, "1,pen,smooth")], counts
    assert counts[(0.3, "full,ctr=trend")] > counts[(0.3, "full")], counts
