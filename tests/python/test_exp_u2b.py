"""MITER_EXP_A1 (closed-form look-elsewhere family penalty) and MITER_EXP_B2 (full depth, then
bottom-up level pruning on the debiased gain): research switches, symmetric trees (exp/ugain2-b)."""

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

KEYS = (
    "MITER_EXP_A1",
    "MITER_EXP_B2",
    "MITER_EXP_B2_LOG",
    "MITER_EXP_UGAIN",
    "MITER_EXP_PSEL",
    "MITER_EXP_MAXT",
)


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
    X = rng.normal(size=(n, 6))
    X[::7, 2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # one-hot K1 splits
    df["c_mid"] = pd.Categorical(rng.integers(0, 7, size=n).astype(str))  # grouped K1 splits
    df["c_big"] = pd.Categorical(rng.integers(0, 9, size=n).astype(str))  # CTR splits
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    s = s + 0.4 * (df["c_big"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc3":  # per-class trees (K < 4)
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]), MiterClassifier


def _fit(kind: str, n: int, env: dict[str, str], **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(n_estimators=25, random_state=3, n_jobs=1)
    params.update(kw)
    with _env(**env):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


def _depths(m: Any, tmp: Path) -> np.ndarray:
    f = tmp / "m.json"
    m.save_model(str(f))
    return np.array([t["depth"] for t in json.loads(f.read_text())["trees"]], dtype=int)


KINDS = ["reg", "bin", "mc3", "mc"]
ARMS: list[dict[str, str]] = [
    {"a1": "1"},
    {"ugain": "1", "a1": "q"},
    {"b2": "1"},
    {"ugain": "1", "b2": "1"},
    {"ugain": "1", "a1": "1", "b2": "pen"},
    {"psel": "1", "b2": "pen"},
]


@pytest.mark.parametrize("kind", KINDS)
def test_off_is_unchanged_and_on_changes_the_model(kind: str) -> None:
    base = _pred(_fit(kind, 800, {}), kind, 800)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 800, {"a1": "0", "b2": "0"}), kind, 800))
    np.testing.assert_array_equal(
        _pred(_fit(kind, 800, {"ugain": "1"}), kind, 800),
        _pred(_fit(kind, 800, {"ugain": "1", "a1": "0", "b2": "0"}), kind, 800),
    )
    for env in ({"a1": "1"}, {"ugain": "1", "a1": "q"}):
        assert not np.array_equal(base, _pred(_fit(kind, 800, env), kind, 800)), env


def test_a1_takes_precedence_over_psel() -> None:
    a = _pred(_fit("bin", 900, {"a1": "1"}), "bin", 900)
    b = _pred(_fit("bin", 900, {"a1": "1", "psel": "1"}), "bin", 900)
    c = _pred(_fit("bin", 900, {"psel": "1"}), "bin", 900)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("env", ARMS)
def test_thread_count_independent(kind: str, env: dict[str, str]) -> None:
    # 40k rows: the parallel axis, categorical, oblique and CTR paths run.
    a = _pred(_fit(kind, 40000, env, n_estimators=6, n_jobs=1), kind, 40000)
    b = _pred(_fit(kind, 40000, env, n_estimators=6, n_jobs=4), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("env", ARMS)
def test_save_load_and_pickle(tmp_path: Path, env: dict[str, str]) -> None:
    m = _fit("bin", 600, env)
    p = _pred(m, "bin", 600)
    for fv in (None, 1):
        m.save_model(str(tmp_path / "m.json"), format_version=fv)
        loaded = MiterClassifier.load_model(str(tmp_path / "m.json"))
        np.testing.assert_array_equal(p, _pred(loaded, "bin", 600))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 600))


def test_b2_grows_past_the_level_stop(tmp_path: Path) -> None:
    # min_gain_to_split huge: every level stops at the root without B2; B2 ignores the level stop
    # and keeps the levels whose debiased gain sums to > 0 (a clear signal here).
    kw: dict[str, Any] = dict(min_gain_to_split=1e12, n_estimators=10)
    d_base = _depths(_fit("reg", 800, {}, **kw), tmp_path)
    d_b2 = _depths(_fit("reg", 800, {"b2": "1"}, **kw), tmp_path)
    assert d_base.max() == 0
    assert d_b2.min() >= 3, d_b2


def _noise_bits(n: int = 200, p: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame((rng.random((n, p)) < 0.5).astype(float), columns=[f"b{i}" for i in range(p)])
    return X, rng.normal(size=n)


def test_b2_prunes_noise_and_logs(tmp_path: Path) -> None:
    X, y = _noise_bits()
    log = tmp_path / "b2.log"
    kw: dict[str, Any] = dict(n_estimators=8, random_state=0, n_jobs=1, early_stopping_rounds=None)
    with _env(b2="1", b2_log=str(log)):
        m = MiterRegressor(**kw).fit(X, y)
    lines = [ln.split() for ln in log.read_text().splitlines()]
    assert len(lines) == 8 and all(ln[0] == "b2" for ln in lines)
    grown = np.array([int(ln[3].split("=")[1]) for ln in lines])
    kept = np.array([int(ln[4].split("=")[1]) for ln in lines])
    np.testing.assert_array_equal(kept, _depths(m, tmp_path))
    assert (grown == 6).all() and (kept < grown).all(), (grown, kept)
    # Pruning stops at the first level from the bottom whose tail sum is > 0.
    for ln, k in zip(lines, kept, strict=True):
        gains = np.array([float(v) for v in ln[5:]])
        assert k == 0 or gains[k - 1 :].sum() > 0
        assert all(gains[j:].sum() <= 0 for j in range(k, len(gains)))


def test_b2_pruned_leaves_are_the_merged_children(tmp_path: Path) -> None:
    # One tree, learning_rate 1, squared loss (g = F0 - y, h = 1): every leaf, pruned or not, must
    # hold -sum(g) / (n_leaf + lambda) over its rows.
    X, y = _noise_bits()
    lam = 3.0
    with _env(b2="1"):
        m = MiterRegressor(n_estimators=1, learning_rate=1.0, lambda_l2=lam, random_state=0,
                           n_jobs=1, early_stopping_rounds=None).fit(X, y)
    p = m.predict(X)
    vals, inv = np.unique(p, return_inverse=True)
    assert len(vals) < 8  # pruned below the 3 distinct binary features' 8 cells
    m.save_model(str(tmp_path / "m.json"))
    f0 = float(json.loads((tmp_path / "m.json").read_text())["init_score"])
    for j, v in enumerate(vals):
        rows = inv == j
        assert v - f0 == pytest.approx(np.sum(y[rows] - f0) / (rows.sum() + lam), rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("kind", ["bin", "mc"])
def test_sflip_shadows_leave_a1_and_b2_untouched(kind: str) -> None:
    # MAXT kappa = 0 keeps every level, so its 16 shadow growths must not change the model.
    for env in ({"a1": "1", "b2": "pen"}, {"ugain": "1", "a1": "q", "b2": "1"}):
        a = _pred(_fit(kind, 700, env), kind, 700)
        b = _pred(_fit(kind, 700, {**env, "maxt": "kappa=0,floor=0"}), kind, 700)
        np.testing.assert_array_equal(a, b)


def test_leafwise_ignores_the_switches() -> None:
    a = _pred(_fit("bin", 600, {}, grow_policy="leafwise"), "bin", 600)
    b = _pred(_fit("bin", 600, {"a1": "1", "b2": "1"}, grow_policy="leafwise"), "bin", 600)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "env",
    [{"a1": "2"}, {"a1": "q"}, {"b2": "yes"}, {"b2": "pen"}, {"ugain": "1", "b2": "pen"}],
)
def test_bad_spec_raises(env: dict[str, str]) -> None:
    with pytest.raises(Exception, match="MITER_EXP_(A1|B2)"):
        _fit("bin", 300, env)
