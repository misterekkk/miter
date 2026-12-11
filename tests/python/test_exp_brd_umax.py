"""MITER_EXP_BRD=umax (research switch, off by default; notes/bardrift/REPORT.md): a level's net evidence is
dev_d = U_max - null_bar with U_max the largest -ln p over the level's candidate families (the charged Storey list, the
set the Westfall-Young shadows maximise over), not the U of the risk-ranked chosen split. The max itself (incl. the
Sidak-charged oblique winner) is a gtest (ExpBrdCore.UmaxIsTheShadowsJointMax); here: the token's checks, the logged
dev against a numpy reference from the same per-family ln p values, no extra depth on noise, thread independence."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

_KEYS = [
    "MITER_EXP_UGAIN",
    "MITER_EXP_A2",
    "MITER_EXP_EBCAT",
    "MITER_EXP_QB",
    "MITER_EXP_SMALLH",
    "MITER_EXP_BRD",
    "MITER_EXP_BRD_LEVEL_LOG",
    "MITER_EXP_BRD_TREE_LOG",
]
_BRD = "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,catanova,ctrbrd"
_ENV = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
}


@contextmanager
def _env(keys: dict[str, str]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in _KEYS}
    for k in _KEYS:
        os.environ.pop(k, None)
    os.environ.update(keys)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _website(n: int = 1200, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Website-like: a few real numeric / interaction / categorical effects among many weak columns."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12))
    c = rng.integers(0, 6, n)
    b = rng.integers(0, 2, n)
    z = 0.8 * X[:, 0] + 0.6 * (X[:, 1] > 0.5) * X[:, 2] + 0.5 * (c == 2) - 0.3 * b
    y = (z + rng.logistic(size=n) > 0).astype(int)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(12)])
    df["c"] = pd.Categorical(c)
    df["b"] = pd.Categorical(b)
    return df, y


def _noise(n: int = 1000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 10)), rng.normal(size=n)


def _fit(brd: str, X: Any, y: Any, tmp: Path | None = None, reg: bool = False, **kw: Any) -> Any:
    params: dict[str, Any] = dict(n_estimators=40, random_state=3, n_jobs=1, early_stopping_rounds=None)
    params.update(kw)
    env = {**_ENV, "MITER_EXP_BRD": brd}
    if tmp is not None:
        env["MITER_EXP_BRD_LEVEL_LOG"] = str(tmp / "level.log")
        env["MITER_EXP_BRD_TREE_LOG"] = str(tmp / "tree.log")
    m = (MiterRegressor if reg else MiterClassifier)(**params)
    with _env(env):
        m.fit(X, y)
    return m


def _levels(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text().splitlines():
        kv = dict(t.split("=", 1) for t in line.split()[1:])
        lps = np.array([float(x) for x in kv["lps"].split(",")]) if kv["lps"] else np.zeros(0)
        out.append({
            "pair": kv["pair"] == "1",
            "nullbar": float(kv["nullbar"]),
            "u": float(kv["u"]),
            "umax": float(kv["umax"]),
            "dev": float(kv["dev"]),
            "lps": lps,
        })
    return out


def _mean_kept(path: Path) -> float:
    kept = [int(t.split("=")[1]) for line in path.read_text().splitlines() for t in line.split() if t.startswith("kept=")]
    return float(np.mean(kept))


def test_needs_wy() -> None:
    X, y = _noise(200)
    with pytest.raises(ValueError, match="umax needs wy"):
        _fit("units,umax", X, y, reg=True, n_estimators=2)


@pytest.mark.parametrize("umax", [False, True])
def test_dev_matches_numpy_reference(tmp_path: Path, umax: bool) -> None:
    """Off: dev = U(chosen) - bar (the engine before the switch). On: dev = max_i(-ln p_i) - bar over the logged
    Storey list, to 1e-9; a pair-seeded level keeps its own pair U (V21's evidence)."""
    X, y = _website()
    _fit(_BRD + (",umax" if umax else ""), X, y, tmp_path)
    lv = _levels(tmp_path / "level.log")
    plain = [r for r in lv if not r["pair"] and r["lps"].size > 0]
    assert len(plain) > 50
    n_diff = 0
    for r in plain:
        ref_umax = float(np.max(-r["lps"]))
        assert r["umax"] == pytest.approx(ref_umax, abs=1e-12)
        assert r["u"] <= ref_umax + 1e-12  # the chosen split is one of the list's families
        ref = (ref_umax if umax else r["u"]) - r["nullbar"]
        assert abs(r["dev"] - ref) <= 1e-9
        n_diff += r["u"] < ref_umax - 1e-9
    assert n_diff > 0  # the chosen split is not always the best-U family (the bar-drift mismatch)


def test_changes_website_not_noise_depth(tmp_path: Path) -> None:
    X, y = _website()
    a = _fit(_BRD, X, y).predict_proba(X)
    b = _fit(_BRD + ",umax", X, y).predict_proba(X)
    assert not np.array_equal(a, b)
    Xn, yn = _noise()
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    _fit(_BRD, Xn, yn, tmp_path / "off", reg=True)
    _fit(_BRD + ",umax", Xn, yn, tmp_path / "on", reg=True)
    assert _mean_kept(tmp_path / "on" / "tree.log") <= _mean_kept(tmp_path / "off" / "tree.log")


def test_thread_count_independent() -> None:
    brd = _BRD + ",umax"  # catanova included: its ANOVA once read stale cells of empty leaves
    X, y = _website(2000, seed=4)
    a = _fit(brd, X, y, n_jobs=1).predict_proba(X)
    b = _fit(brd, X, y, n_jobs=4).predict_proba(X)
    np.testing.assert_array_equal(a, b)


def test_catanova_thread_count_independent() -> None:
    """catanova without umax: an empty leaf's histogram cells (never written by the subtraction build) are zeros for
    the ANOVA, not the buffer's stale thread-dependent contents."""
    X, y = _website(2000, seed=4)
    a = _fit(_BRD, X, y, n_jobs=1).predict_proba(X)
    b = _fit(_BRD, X, y, n_jobs=4).predict_proba(X)
    np.testing.assert_array_equal(a, b)
