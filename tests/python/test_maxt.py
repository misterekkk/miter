"""MITER_EXP_MAXT / MITER_EXP_PSEL (research switches): SFLIP-calibrated level stop and
multiplicity-adjusted family choice, symmetric trees (exp/maxt, notes/maxt/PREREG.md)."""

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

KEYS = ("MITER_EXP_MAXT", "MITER_EXP_PSEL", "MITER_EXP_MAXT_LOG")


@contextmanager
def _env(maxt: str | None = None, psel: str | None = None, log: str | None = None) -> Iterator[None]:
    vals = dict(zip(KEYS, (maxt, psel, log), strict=True))
    old = {k: os.environ.get(k) for k in KEYS}
    for k, v in vals.items():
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


def _data(kind: str, n: int) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(n, 6))
    X[::7, 2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # K1 one-hot splits
    df["c_mid"] = pd.Categorical(rng.integers(0, 7, size=n).astype(str))  # K1 grouped splits
    df["c_big"] = pd.Categorical(rng.integers(0, 9, size=n).astype(str))  # CTR splits
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + np.nan_to_num(X[:, 2])
    s = s + 0.4 * (df["c_big"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc3":  # per-class trees (K < 4)
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]), MiterClassifier  # shared


def _fit(kind: str, n: int, maxt: str | None = None, psel: str | None = None, **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    log = kw.pop("log", None)
    # max_depth=6 pinned: the default depth rule gives these small fits depth 5.
    params: dict[str, Any] = dict(n_estimators=25, random_state=3, n_jobs=1, max_depth=6)
    params.update(kw)
    with _env(maxt, psel, log):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


def _depths(m: Any, tmp: Path) -> np.ndarray:
    f = tmp / "m.json"
    m.save_model(str(f))
    return np.array([t["depth"] for t in json.loads(f.read_text())["trees"]], dtype=float)


KINDS = ["reg", "bin", "mc3", "mc"]


@pytest.mark.parametrize("kind", KINDS)
def test_off_is_unchanged_and_on_changes_the_model(kind: str) -> None:
    base = _pred(_fit(kind, 800), kind, 800)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 800, "0", "0"), kind, 800))
    assert not np.array_equal(base, _pred(_fit(kind, 800, "kappa=1,floor=0"), kind, 800))
    assert not np.array_equal(base, _pred(_fit(kind, 800, None, "1"), kind, 800))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bagging", [1.0, 0.7])
def test_sflip_leaves_the_fit_untouched(kind: str, bagging: float) -> None:
    # kappa = 0 keeps every level (a valid split has gain > 0): the 16 shadow growths (axis,
    # categorical, oblique, CTR candidates, H3 on binary) must not change a bit of the model.
    kw: dict[str, Any] = {"bagging_fraction": bagging}
    if kind == "mc" and bagging < 1.0:
        kw["multiclass_trees"] = "per_class"
    base = _pred(_fit(kind, 900, **kw), kind, 900)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 900, "kappa=0,floor=0", **kw), kind, 900))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("maxt", "psel"), [("kappa=1,floor=0", None), (None, "1"), ("2", "1")])
def test_thread_count_independent(kind: str, maxt: str | None, psel: str | None) -> None:
    # 40k rows: the parallel axis, categorical, oblique and CTR paths run.
    a = _pred(_fit(kind, 40000, maxt, psel, n_estimators=8, n_jobs=1), kind, 40000)
    b = _pred(_fit(kind, 40000, maxt, psel, n_estimators=8, n_jobs=4), kind, 40000)
    np.testing.assert_array_equal(a, b)


def test_h3_replace_equals_stack_with_h3_off() -> None:
    a = _pred(_fit("bin", 700, "kappa=1,h3=replace"), "bin", 700)
    b = _pred(_fit("bin", 700, "kappa=1", honest_min_depth="off"), "bin", 700)
    c = _pred(_fit("bin", 700, "kappa=1"), "bin", 700)  # stack: H3 auto stays on
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_noise_stops_early_signal_does_not(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    n, p = 500, 8
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y_noise = rng.integers(0, 2, size=n)
    s = 2 * X["x0"] + np.sin(2 * X["x1"]) + X["x2"] * X["x3"]
    y_sig = (s + 0.3 * rng.normal(size=n) > 0).astype(int).to_numpy()
    kw: dict[str, Any] = dict(
        n_estimators=30, random_state=1, n_jobs=1, honest_min_depth="off", max_depth=6
    )
    with _env("kappa=1,floor=0"):
        d_noise = _depths(MiterClassifier(**kw).fit(X, y_noise), tmp_path)
        d_sig = _depths(MiterClassifier(**kw).fit(X, y_sig), tmp_path)
    with _env():
        d_base = _depths(MiterClassifier(**kw).fit(X, y_noise), tmp_path)
    assert d_base.min() == 6  # without the switch every noise tree is full depth
    assert np.mean(d_noise <= 1) > 0.5, d_noise
    assert np.mean(d_sig[:10] >= 3) > 0.8, d_sig  # the early trees, while the signal lasts
    assert np.mean(d_sig >= 1) > np.mean(d_noise >= 1) + 0.3, (d_sig, d_noise)


def test_log_records_calibration(tmp_path: Path) -> None:
    log = tmp_path / "maxt.log"
    _fit("bin", 600, "kappa=1,reps=4", log=str(log))
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("maxt n_root=600 reps=4 ")
    assert "d5:" in lines[0] and "cnt=4" in lines[0]


def test_save_load_and_pickle(tmp_path: Path) -> None:
    m = _fit("bin", 600, "kappa=2", "1")
    p = _pred(m, "bin", 600)
    m.save_model(str(tmp_path / "m.json"))
    np.testing.assert_array_equal(p, _pred(MiterClassifier.load_model(str(tmp_path / "m.json")), "bin", 600))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 600))


def test_leafwise_ignores_the_switches() -> None:
    a = _pred(_fit("bin", 600, grow_policy="leafwise"), "bin", 600)
    with pytest.warns(RuntimeWarning, match="grow_policy='leafwise'"):
        m = _fit("bin", 600, "kappa=1,floor=0", "1", grow_policy="leafwise")
    b = _pred(m, "bin", 600)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("maxt", "psel"),
    [("kappa=-1", None), ("foo=1", None), ("h3=both", None), ("floor=9", None), ("reps=0", None),
     ("kappa=x", None), (None, "2")],
)
def test_bad_spec_raises(maxt: str | None, psel: str | None) -> None:
    with pytest.raises(Exception, match="MITER_EXP_(MAXT|PSEL)"):
        _fit("bin", 300, maxt, psel)
