"""Wide-data fixes (notes/wide_fix_v4; research switches, off by default), MITER_EXP_BRD tokens:
wbar (the level's chance bar = the WY-calibrated u0, no Storey m_bar), wpair (the pair screen seeds the pair's
column with the larger split gain), pairmt (pair screen and pairall's selection threaded, same bits).
The screen's threaded loops are also gtests (tests/cpp/test_exp_pair.cpp)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from miter import MiterClassifier

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_SMALLH": "1",
}
_BRD = "units,phi,core,pair,pairall"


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


def _fit(brd: str, X: Any, y: Any, log: Path | None = None, **kw: Any) -> MiterClassifier:
    params: dict[str, Any] = dict(n_estimators=20, max_depth=4, random_state=1, n_jobs=1, early_stopping_rounds=None,
                                  grow_policy="symmetric", m_mult=0)
    params.update(kw)
    m = MiterClassifier(**params)
    with _env({**_BASE, "MITER_EXP_BRD": brd, "MITER_EXP_BRD_TREE_LOG": str(log) if log else None}):
        m.fit(X, y)
    return m


def _root_devs(log: Path) -> list[float]:
    out = []
    for line in log.read_text().splitlines():
        lv = [t for t in line.split() if "/" in t]
        if line.startswith("brd_tree") and lv:
            out.append(float(lv[0].split("/")[0]))
    return out


@pytest.mark.parametrize(("brd", "msg"), [("units,phi,wbar", "wbar needs wy"),
                                          ("units,phi,core,wpair", "wpair and pairmt need pair"),
                                          ("units,phi,core,pairmt", "wpair and pairmt need pair")])
def test_token_checks(brd: str, msg: str) -> None:
    X = np.random.default_rng(0).normal(size=(100, 3))
    with pytest.raises(ValueError, match=msg):
        _fit(brd, X, (X[:, 0] > 0).astype(int), n_estimators=2)


def test_pairmt_same_bits() -> None:
    """Threaded pair screen and pairall selection: the same model as the sequential path."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 300))
    y = ((np.sign(X[:, 7] * X[:, 250]) + 0.8 * rng.normal(size=400)) > 0).astype(int)
    a = _fit(_BRD, X, y, n_jobs=4).predict_proba(X)
    b = _fit(_BRD + ",pairmt", X, y, n_jobs=4).predict_proba(X)
    c = _fit(_BRD + ",pairmt", X, y, n_jobs=1).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


def test_wbar_raises_the_noise_bar(tmp_path: Path) -> None:
    """Pure noise on 400 sparse 0/1 columns: their discrete p-values are not uniform, Storey's m_bar is ~4 against
    m_eff ~78 and the old bar sits ~3 nats below the WY u0 (continuous columns' p-values are conservative and Storey
    is ~m_eff there: notes/wide_fix_v4/item1). wbar's first tree has a root dev lower by about that much."""
    rng = np.random.default_rng(2)
    X = (rng.random((600, 400)) < 0.02).astype(float)
    y = (rng.random(600) < 0.5).astype(int)
    la, lb = tmp_path / "a.log", tmp_path / "b.log"
    _fit(_BRD, X, y, log=la, n_estimators=1)
    _fit(_BRD + ",wbar", X, y, log=lb, n_estimators=1)
    da, db = _root_devs(la), _root_devs(lb)
    assert len(da) == len(db) == 1
    assert db[0] < da[0] - 1.0


def _xor_swap() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    n, p = 1200, 30
    X = rng.normal(size=(n, p))
    y = ((np.sign(X[:, 0]) * np.sign(X[:, 1]) + 0.6 * rng.normal(size=n)) > 0).astype(int)
    return X, y, np.r_[1, 0, np.arange(2, p)]


def test_wpair_column_order() -> None:
    """An XOR of columns 0 and 1 seeded by the pair screen at the root: with wpair, swapping the two columns gives the
    same model (the seed is the column whose median split gains more, whatever its index)."""
    X, y, sw = _xor_swap()
    a = _fit(_BRD + ",wpair", X, y, n_estimators=3, max_depth=3).predict_proba(X)
    b = _fit(_BRD + ",wpair", X[:, sw], y, n_estimators=3, max_depth=3).predict_proba(X[:, sw])
    np.testing.assert_array_equal(a, b)


def test_without_wpair_the_column_order_matters() -> None:
    """The same data without wpair: the seed is the lower column index, so the swap changes the model."""
    X, y, sw = _xor_swap()
    a = _fit(_BRD, X, y, n_estimators=3, max_depth=3).predict_proba(X)
    b = _fit(_BRD, X[:, sw], y, n_estimators=3, max_depth=3).predict_proba(X[:, sw])
    assert np.abs(a - b).max() > 1e-3
