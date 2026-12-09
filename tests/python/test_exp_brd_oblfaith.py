"""MITER_EXP_BRD=oblraw / obldual0 / oblnan0 (= oblfaith; research switch, off by default): piece 6 of the BRD core
port, the oblique path made faithful to the BRD v2.1 prototype (notes/miter_v2/PORT_CORE.md). Also a test for
AUDIT_W23's mutation M5c (the NaN rows' place in the obl scan)."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor, _core

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_QB": "dual",
}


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


def _data(kind: str, n: int = 1500, p: int = 6, seed: int = 11, nan: float = 0.2) -> tuple[pd.DataFrame, np.ndarray]:
    """Two skewed columns (QB=dual copies them), an oblique signal, `nan` of the cells NaN."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    s = X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3]
    X[:, 0] = np.exp(1.5 * X[:, 0])
    X[:, 4] = np.exp(2.0 * X[:, 4])
    X[rng.uniform(size=X.shape) < nan] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    if kind == "bin":
        return df, (s + 0.3 * rng.normal(size=n) > 0).astype(int)
    return df, s + 0.3 * rng.normal(size=n)


def _fit(kind: str, brd: str, data: Any, **kw: Any) -> Any:
    X, y = data
    est = MiterRegressor if kind == "reg" else MiterClassifier
    params = dict(
        n_estimators=15,
        learning_rate=0.1,
        max_depth=6,
        lambda_l2=1.0,
        random_state=2,
        n_jobs=1,
        early_stopping_rounds=None,
        grow_policy="symmetric",
    )
    params.update(kw)
    m = est(**params)
    with _env({**_BASE, "MITER_EXP_BRD": brd}):
        m.fit(X, y)
    return m


def _pred(m: Any, X: Any) -> np.ndarray:
    return m.predict(X) if isinstance(m, MiterRegressor) else m.predict_proba(X)


def _oblique_levels(j: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for t in j["trees"]:
        for nd in t.get("levels", t.get("nodes", [])):
            if nd.get("kind") == "oblique":
                out.append(nd)
    return out


@pytest.mark.parametrize("tok", ["oblraw", "obldual0", "oblnan0", "oblfaith"])
def test_needs_obl(tok: str) -> None:
    with pytest.raises(ValueError, match="need obl"):
        _fit("bin", f"units,{tok}", _data("bin", n=200), n_estimators=2)


@pytest.mark.parametrize("tok", ["oblraw", "obldual0", "oblnan0", "oblfaith"])
def test_tokens_act(tok: str) -> None:
    data = _data("bin")
    a = _pred(_fit("bin", "units,obl", data), data[0])
    b = _pred(_fit("bin", f"units,obl,{tok}", data), data[0])
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("kind", ["bin", "reg"])
def test_oblnan0_train_equals_predict(kind: str, tmp_path: Any) -> None:
    """oblnan0: a row with some (not all) NaN inputs of an oblique split is projected with them at z = 0, in the
    grower's routing (train_loss_) and in the model's (predict), and the model keeps that through save / load."""
    data = _data(kind)
    df, y = data
    m = _fit(kind, "units,phi,obl,core,oblfaith" if kind == "bin" else "units,obl,core,oblfaith", data,
             record_train_loss=True)
    j = json.loads(_core.model_to_json(m._model))
    filled = [nd for nd in _oblique_levels(j) if "nan_fill" in nd]
    assert filled, "no oblique split with NaN fill: the test lost its subject"
    if kind == "bin":
        pr = np.clip(m.predict_proba(df)[:, 1], 1e-15, 1 - 1e-15)
        loss = float(np.mean(-(y * np.log(pr) + (1 - y) * np.log(1 - pr))))
    else:
        loss = float(np.mean((m.predict(df) - y) ** 2))
    assert m.train_loss_[-1] == pytest.approx(loss, rel=1e-9)
    for fv in (None, 1):
        path = str(tmp_path / f"m{fv}.json")
        m.save_model(path, format_version=fv)
        m2 = type(m).load_model(path)
        np.testing.assert_array_equal(_pred(m2, df), _pred(m, df))


def test_oblfaith_fill_is_the_raw_mean() -> None:
    """oblfaith: each NaN input's fill code is its column's raw mean on the code scale (z = 0 of the raw-moment
    whitener): floor((mean - lo) * scale + 0.5) - 32768, with mean from the model's oblique_raw_moments."""
    data = _data("reg")
    m = _fit("reg", "units,obl,core,oblfaith", data)
    j = json.loads(_core.model_to_json(m._model))
    mom = j["oblique_raw_moments"]
    mean = {int(mom[i]): mom[i + 1] for i in range(0, len(mom), 3)}
    df = data[0]
    for f, mu in mean.items():
        assert mu == pytest.approx(float(np.nanmean(df.iloc[:, f].to_numpy())), rel=1e-12)
    n_checked = 0
    for nd in _oblique_levels(j):
        if "nan_fill" not in nd:
            continue
        for f, c in zip(nd["features"], nd["nan_fill"], strict=True):
            q = j["quantizers"][f]
            assert f in mean  # obldual0: never a dual copy
            want = min(max(math.floor((mean[f] - q["lo"]) * q["scale"] + 0.5), 0), 65534) - 32768
            assert c == want
            n_checked += 1
    assert n_checked > 0


@pytest.mark.parametrize("kind", ["bin", "reg"])
def test_oblfaith_thread_count_independent(kind: str) -> None:
    data = _data(kind, n=3000, p=12, seed=8, nan=0.15)
    brd = "units,phi,obl,core,oblfaith" if kind == "bin" else "units,obl,core,oblfaith"
    a = _pred(_fit(kind, brd, data, n_jobs=1, n_estimators=12), data[0])
    b = _pred(_fit(kind, brd, data, n_jobs=4, n_estimators=12), data[0])
    np.testing.assert_array_equal(a, b)


def test_obl_nan_side_decides_the_split() -> None:
    """AUDIT_W23 mutation M5c (NaN rows binned at projection 0 during the obl scan): one depth-1 tree on a contrast
    x0 - x1 > 0.3 whose NaN rows (x0 missing, 10 %) all have y = 1. The oblique root must send them to the y = 1
    side, and its split gain must be the gain of the rows as routed. With the mutation the scan sees the NaN rows at
    projection 0 (in the y = 0 region) next to an empty NaN bin, so the tie sends them left: either to the y = 0 leaf
    (wrong prediction) or away from where the scan counted them (split_gain != the routed gain)."""
    rng = np.random.default_rng(5)
    n = 4000
    X = rng.uniform(size=(n, 2))
    y = (X[:, 0] - X[:, 1] > 0.3).astype(float)
    nan_rows = rng.uniform(size=n) < 0.1
    X[nan_rows, 0] = np.nan
    y[nan_rows] = 1.0
    m = MiterRegressor(n_estimators=1, learning_rate=1.0, max_depth=1, grow_policy="symmetric", random_state=3,
                       early_stopping_rounds=None, n_jobs=1, lambda_l2=0.0)
    with _env({k: None for k in _BASE} | {"MITER_EXP_BRD": "obl"}):
        m.fit(X, y)
    j = json.loads(_core.model_to_json(m._model))
    assert _oblique_levels(j), "the root is not oblique: the test lost its subject"
    pred = m.predict(X)
    hi = float(np.mean(pred[(~nan_rows) & (y == 1.0)]))
    lo = float(np.mean(pred[(~nan_rows) & (y == 0.0)]))
    assert hi > lo + 0.5
    np.testing.assert_allclose(pred[nan_rows], hi, atol=0.05)
    # The stored gain is the routed rows' gain GL^2/HL + GR^2/HR - G^2/H (lambda 0; g = F0 - y, h = 1, up to the
    # loss's constant factor).
    g = j["init_score"] - y
    right = pred == pred.max()
    routed = g[right].sum() ** 2 / right.sum() + g[~right].sum() ** 2 / (~right).sum() - g.sum() ** 2 / n
    stored = _oblique_levels(j)[0]["split_gain"]
    assert min(abs(stored - c * routed) for c in (0.5, 1.0, 2.0)) < 1e-6 * stored


# MITER_EXP_BRD=regfaith (= ksmyth, welch, pbox): piece 3, the prototype's regression noise.


def _reg_heavy(n: int = 1200, seed: int = 4, scale: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Regression with Student-t3 noise and a 6-level categorical (pbox acts on it)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    c = rng.integers(0, 6, size=n)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["c"] = pd.Categorical(c.astype(str))
    y = X[:, 0] + 0.6 * X[:, 1] * X[:, 2] + 0.5 * (c % 3) + rng.standard_t(3, size=n)
    return df, scale * y


@pytest.mark.parametrize("tok", ["ksmyth", "welch", "pbox", "regfaith"])
def test_regfaith_needs_pq(tok: str) -> None:
    m = MiterRegressor(n_estimators=2, grow_policy="symmetric")
    with _env({k: None for k in _BASE} | {"MITER_EXP_BRD": tok}), pytest.raises(ValueError, match="need MITER_EXP_UGAIN=pq"):
        m.fit(*_reg_heavy(n=200))


@pytest.mark.parametrize("tok", ["ksmyth", "welch", "pbox", "regfaith"])
def test_regfaith_tokens_act_on_regression(tok: str) -> None:
    data = _reg_heavy()
    base = "units,obl,core"
    a = _fit("reg", base, data, n_estimators=30).predict(data[0])
    b = _fit("reg", f"{base},{tok}", data, n_estimators=30).predict(data[0])
    assert not np.array_equal(a, b)


def test_regfaith_no_effect_on_classification() -> None:
    data = _data("bin", n=800)
    a = _pred(_fit("bin", "units,phi,obl,core", data), data[0])
    b = _pred(_fit("bin", "units,phi,obl,core,regfaith", data), data[0])
    np.testing.assert_array_equal(a, b)


def test_regfaith_target_scale_invariant() -> None:
    """y -> 1000 y: the same model up to the scale (ksmyth's phi scales as c^2, the Welch floor and Pitman-Box are
    ratios)."""
    a = _fit("reg", "units,obl,core,regfaith", _reg_heavy(), n_estimators=12)
    b = _fit("reg", "units,obl,core,regfaith", _reg_heavy(scale=1000.0), n_estimators=12)
    X = _reg_heavy()[0]
    np.testing.assert_allclose(b.predict(X), 1000.0 * a.predict(X), rtol=1e-4, atol=1e-3)


def test_regfaith_thread_count_independent() -> None:
    data = _reg_heavy(n=3000)
    a = _fit("reg", "units,obl,core,oblraw,oblnan0,regfaith", data, n_jobs=1, n_estimators=12).predict(data[0])
    b = _fit("reg", "units,obl,core,oblraw,oblnan0,regfaith", data, n_jobs=4, n_estimators=12).predict(data[0])
    np.testing.assert_array_equal(a, b)
