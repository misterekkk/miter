"""MITER_EXP_BRD=noprune (research switch, off by default; notes/d6): wy's per-level evidence no longer prunes the
symmetric trees (no lookahead stop while growing, no kept-prefix cut afterwards), so a constant max_depth is the only
depth rule. The evidence is still computed (bp's posterior leaves use it)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
}
_TOK = "units,phi,catsc,obl,{core},oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,pairall"


@contextmanager
def _env(keys: dict[str, str | None]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in keys}
    for k, v in keys.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _data(
    kind: str, n: int = 600, p: int = 6, seed: int = 5
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["c"] = pd.Categorical(rng.integers(0, 5, size=n).astype(str))
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 2]
    if kind == "reg":
        return df, s + 0.5 * rng.normal(size=n)
    if kind == "bin":
        return df, (s + rng.logistic(size=n) > 0.3).astype(int)
    if kind == "mc5":
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.8, 0.0, 0.7, 1.5])
    if kind == "noise":
        return df, (rng.random(n) < 0.4).astype(int)
    if kind == "mcnoise":
        return df, rng.integers(0, 5, size=n)
    if kind == "regweak":
        return df, 0.2 * X[:, 0] + rng.normal(size=n)
    raise ValueError(kind)


def _fit(kind: str, core: str, log: Any = None, data: Any = None, **kw: Any) -> Any:
    X, y = _data(kind) if data is None else data
    est = MiterRegressor if kind.startswith("reg") else MiterClassifier
    params = dict(
        n_estimators=25,
        learning_rate=0.1,
        max_depth=4,
        lambda_l2=1.0,
        random_state=3,
        n_jobs=1,
        early_stopping_rounds=None,
    )
    params.update(kw)
    env: dict[str, str | None] = {**_BASE, "MITER_EXP_BRD": _TOK.format(core=core)}
    env["MITER_EXP_MC"] = "shex" if kind.startswith("mc") else None
    env["MITER_EXP_BRD_TREE_LOG"] = None if log is None else str(log)
    with _env(env):
        return est(**params).fit(X, y)


def _rows(path: Any) -> list[dict[str, float]]:
    out = []
    for line in path.read_text().splitlines():
        f = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
        out.append({k: float(v) for k, v in f.items()})
    return out


def _pred(m: Any, X: Any) -> np.ndarray:
    return m.predict(X) if isinstance(m, MiterRegressor) else m.predict_proba(X)


def test_noprune_needs_wy() -> None:
    X, y = _data("bin")
    with (
        _env({**_BASE, "MITER_EXP_BRD": "noprune"}),
        pytest.raises(ValueError, match="noprune needs wy"),
    ):
        MiterClassifier(n_estimators=2, max_depth=3, n_jobs=1).fit(X, y)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5", "noise"])
@pytest.mark.parametrize("core", ["wy,bp,noprune", "core,ebdqw,noprune"])
def test_every_tree_keeps_full_depth(kind: str, core: str, tmp_path: Any) -> None:
    """With noprune no level is cut: kept = grown = max_depth for every fitted tree, also on pure noise (where the
    pruned engine keeps about one level)."""
    rows = _rows_of(kind, core, tmp_path)
    kept = np.array([r["kept"] for r in rows])
    grown = np.array([r["grown"] for r in rows])
    assert len(rows) > 0
    np.testing.assert_array_equal(kept, grown)
    assert kept.min() == 4


def _rows_of(kind: str, core: str, tmp_path: Any) -> list[dict[str, float]]:
    path = tmp_path / f"{kind}.log"
    _fit(kind, core, log=path)
    return _rows(path)


def test_pruning_on_cuts_noise(tmp_path: Any) -> None:
    """Control: the same fit without noprune keeps fewer levels on pure noise, so the switch acts."""
    pruned = np.array([r["kept"] for r in _rows_of("noise", "wy,bp", tmp_path)])
    assert pruned.mean() < 4.0


@pytest.mark.parametrize("kind", ["regweak", "noise", "mcnoise"])
def test_noprune_changes_model_and_is_finite(kind: str) -> None:
    X, _ = _data(kind)
    a = _pred(_fit(kind, "wy,bp"), X)
    b = _pred(_fit(kind, "wy,bp,noprune"), X)
    assert np.all(np.isfinite(b))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc5"])
def test_noprune_thread_count_independent(kind: str) -> None:
    data = _data(kind, n=3000, p=12, seed=8)
    a = _pred(_fit(kind, "wy,bp,noprune", data=data, n_jobs=1, n_estimators=8), data[0])
    b = _pred(_fit(kind, "wy,bp,noprune", data=data, n_jobs=4, n_estimators=8), data[0])
    np.testing.assert_array_equal(a, b)
