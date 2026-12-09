"""MITER_EXP_BRD=oblfine (research switch, off by default): oblique projections on the inputs' 24-bit fine codes
(notes/obl_gap_49/REPORT.md, "Fix proposal: token oblfine"). The fine code of x is the Q16 map with 8 more bits:
c_f = clamp(floor((x - lo) * scale * 256 + 0.5), 0, 65534 * 256) - 32768 * 256, int64 sums and thresholds; the
QB=dual quantile copies leave the oblique pool."""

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
    "MITER_EXP_OBL_QBINS": "1",
}
_FINE = "units,phi,obl,core,oblraw,oblnan0,oblfine"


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


def _data(kind: str, n: int = 1500, p: int = 6, seed: int = 11, nan: float = 0.1) -> tuple[pd.DataFrame, np.ndarray]:
    """A contrast on columns spanning orders of magnitude (most rows share a few Q16 codes), `nan` of cells NaN."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    X = np.exp(3.0 * Z)
    s = Z[:, 0] - Z[:, 1] + 0.5 * Z[:, 2]
    X[rng.uniform(size=X.shape) < nan] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    if kind == "bin":
        return df, (s + 0.3 * rng.normal(size=n) > 0).astype(int)
    return df, s + 0.3 * rng.normal(size=n)


def _fit(kind: str, brd: str, data: Any, **kw: Any) -> Any:
    X, y = data
    est = MiterRegressor if kind == "reg" else MiterClassifier
    params = dict(n_estimators=15, learning_rate=0.1, max_depth=6, lambda_l2=1.0, random_state=2, n_jobs=1,
                  early_stopping_rounds=None, grow_policy="symmetric")
    params.update(kw)
    m = est(**params)
    with _env({**_BASE, "MITER_EXP_BRD": brd}):
        m.fit(X, y)
    return m


def _pred(m: Any, X: Any) -> np.ndarray:
    return m.predict(X) if isinstance(m, MiterRegressor) else m.predict_proba(X)


def _oblique_levels(j: dict[str, Any]) -> list[dict[str, Any]]:
    return [nd for t in j["trees"] for nd in t.get("levels", t.get("nodes", [])) if nd.get("kind") == "oblique"]


def _fine_code(q: dict[str, Any], x: float) -> int | None:
    """The fine code of one value from the model's quantizer (linear map only; None for knots)."""
    if q.get("knots"):
        return None
    if math.isnan(x):
        return -(2**31)
    v = (x - q["lo"]) * q["scale"] * 256.0
    top = 65534 * 256
    c = 0 if v <= 0 else (top if v >= top else min(math.floor(v + 0.5), top))
    return c - 32768 * 256


def test_needs_obl() -> None:
    with pytest.raises(ValueError, match="need obl"):
        _fit("bin", "units,oblfine", _data("bin", n=200), n_estimators=2)


@pytest.mark.parametrize("kind", ["bin", "reg"])
def test_fine_nodes_train_equals_predict(kind: str, tmp_path: Any) -> None:
    """Every oblique split is fine, never on a dual copy; the grower's routing (train_loss_) equals the model's
    (predict); save / load (both JSON formats) and pickle keep the predictions bit for bit."""
    import pickle

    data = _data(kind)
    df, y = data
    m = _fit(kind, _FINE if kind == "bin" else "units,obl,core,oblraw,oblnan0,oblfine", data,
             record_train_loss=True)
    j = json.loads(_core.model_to_json(m._model))
    obl = _oblique_levels(j)
    assert obl, "no oblique split: the test lost its subject"
    assert all(nd.get("fine") is True for nd in obl)
    n_in = df.shape[1]
    assert all(f < n_in for nd in obl for f in nd["features"])  # dual copies are out of the pool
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
    np.testing.assert_array_equal(_pred(pickle.loads(pickle.dumps(m)), df), _pred(m, df))


def test_eval_set_path_equals_predict() -> None:
    """The validation scores the booster keeps per round (Dataset::transform fine codes) equal predict's."""
    df, y = _data("bin", n=2000)
    m = MiterClassifier(n_estimators=20, learning_rate=0.1, max_depth=6, random_state=2, n_jobs=1,
                        early_stopping_rounds=1000, grow_policy="symmetric")
    with _env({**_BASE, "MITER_EXP_BRD": _FINE}):
        m.fit(df[:1500], y[:1500], eval_set=[(df[1500:], y[1500:])])
    pr = np.clip(m.predict_proba(df[1500:]), 1e-15, 1.0)
    loss = float(np.mean(-np.log(pr[np.arange(500), y[1500:]])))
    assert m.val_loss_[m.best_iteration_ - 1] == pytest.approx(loss, rel=1e-12)


def test_routing_by_hand() -> None:
    """The model's rule, recomputed from its JSON: fine codes from the quantizer, NaN inputs at fill * 256 (all
    NaN: nan_go_left), left iff sum w_q c_q < threshold. Checked on depth-1 trees, where a level's side is the
    prediction's."""
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(2000, 2))
    X = np.exp(2.0 * Z)
    X[rng.uniform(size=X.shape) < 0.1] = np.nan
    df = pd.DataFrame(X, columns=["x0", "x1"])
    y = (Z[:, 0] - Z[:, 1] > 0).astype(float)
    m = MiterRegressor(n_estimators=1, learning_rate=1.0, max_depth=1, grow_policy="symmetric", random_state=3,
                       early_stopping_rounds=None, n_jobs=1, lambda_l2=0.0)
    with _env({**_BASE, "MITER_EXP_BRD": "obl,oblnan0,oblfine"}):
        m.fit(df, y)
    j = json.loads(_core.model_to_json(m._model))
    obl = _oblique_levels(j)
    assert obl, "the root is not oblique: the test lost its subject"
    nd = obl[0]
    qs = [j["quantizers"][f] for f in nd["features"]]
    if any(q.get("knots") for q in qs):
        pytest.skip("a knots quantizer")
    fill = nd.get("nan_fill", [0] * nd["k"])
    pred = m.predict(df)
    X = df.to_numpy()
    side = []
    for i in range(len(X)):
        acc, nn = 0, 0
        for q, f, w, fl in zip(qs, nd["features"], nd["weights"], fill, strict=True):
            c = _fine_code(q, float(X[i, f]))
            if c == -(2**31):
                nn += 1
                c = fl * 256
            acc += w * c
        side.append(nd["nan_go_left"] if nn == nd["k"] else acc < nd["threshold"])
    side = np.array(side)
    assert side.any() and (~side).any()
    assert len(np.unique(pred[side])) == 1 and len(np.unique(pred[~side])) == 1
    assert pred[side][0] != pred[~side][0]


def test_old_model_json_loads(tmp_path: Any) -> None:
    """A model without the "fine" key (the format of every model before the switch) loads and routes on Q16
    codes."""
    data = _data("bin", n=600)
    m = _fit("bin", "units,phi,obl,core", data, n_estimators=5)
    assert _oblique_levels(json.loads(_core.model_to_json(m._model)))
    path = str(tmp_path / "old.json")
    m.save_model(path)
    assert '"fine"' not in open(path).read()
    m2 = MiterClassifier.load_model(path)
    np.testing.assert_array_equal(m2.predict_proba(data[0]), m.predict_proba(data[0]))


def test_thread_count_independent() -> None:
    data = _data("bin", n=3000, p=10, seed=8)
    a = _pred(_fit("bin", _FINE, data, n_jobs=1, n_estimators=12), data[0])
    b = _pred(_fit("bin", _FINE, data, n_jobs=4, n_estimators=12), data[0])
    np.testing.assert_array_equal(a, b)


def test_fine_resolves_low_end() -> None:
    """On columns spanning orders of magnitude the fine projection separates rows that share Q16 codes: the
    in-sample loss with oblfine is below the Q16 one (dual copies off in both, obldual0)."""
    df, y = _data("bin", n=2000, p=4, nan=0.0)
    kw = dict(n_estimators=40, max_depth=4, record_train_loss=True)
    a = _fit("bin", "units,phi,obl,core,obldual0", (df, y), **kw)
    b = _fit("bin", "units,phi,obl,core,oblfine", (df, y), **kw)
    assert b.train_loss_[-1] < a.train_loss_[-1]
