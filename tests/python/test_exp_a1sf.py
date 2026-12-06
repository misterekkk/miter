"""MITER_EXP_A1=sf (A1-SF): A1's look-elsewhere p-values recalibrated per family class (one-cut axis,
axis scan, one-hot, grouped categorical) and depth on SFLIP shadow growths of the fit's first tree.
Research switch, symmetric trees (exp/a1sf, notes/full/A1SF_REPORT.md)."""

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
    "MITER_EXP_A1_LOG",
    "MITER_EXP_A2",
    "MITER_EXP_B2",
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
    rng = np.random.default_rng(13)
    X = rng.normal(size=(n, 5))
    X[::9, 2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["b"] = (rng.random(n) < 0.4).astype(float)  # one-cut feature
    df["c_small"] = pd.Categorical(rng.integers(0, 3, size=n).astype(str))  # one-hot
    df["c_mid"] = pd.Categorical(rng.integers(0, 8, size=n).astype(str))  # grouped
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 3] + 0.5 * df["b"].to_numpy()
    s = s + 0.4 * (df["c_mid"].cat.codes.to_numpy() % 3)
    if kind == "reg":
        return df, s + 0.3 * rng.normal(size=n), MiterRegressor
    if kind == "bin":
        return df, (s + 0.5 * rng.normal(size=n) > 0).astype(int), MiterClassifier
    return (
        df,
        np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]),
        MiterClassifier,
    )


def _fit(kind: str, n: int, env: dict[str, str], **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(
        n_estimators=20, random_state=3, n_jobs=1, early_stopping_rounds=None
    )
    params.update(kw)
    with _env(**env):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


KINDS = ["reg", "bin", "mc"]
U2 = {"ugain": "1", "a2": "1"}
SF_ARMS: list[dict[str, str]] = [{"a1": "sf"}, {**U2, "a1": "sf"}]


@pytest.mark.parametrize("kind", KINDS)
def test_off_is_unchanged_and_sf_changes_the_model(kind: str) -> None:
    base = _pred(_fit(kind, 900, {}), kind, 900)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 900, {"a1": "0"}), kind, 900))
    sf = _pred(_fit(kind, 900, {"a1": "sf"}), kind, 900)
    assert not np.array_equal(sf, base)


def test_sf_is_not_a1() -> None:
    # The recalibration changes some choice on these fits (which one depends on the platform's
    # data draw, so only "some" is asserted).
    differs = [
        not np.array_equal(
            _pred(_fit(kind, 900, {**u, "a1": "sf"}), kind, 900),
            _pred(_fit(kind, 900, {**u, "a1": "1"}), kind, 900),
        )
        for kind in KINDS
        for u in ({}, U2)
    ]
    assert any(differs)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("env", SF_ARMS)
def test_thread_count_independent(kind: str, env: dict[str, str]) -> None:
    # 40k rows: the parallel axis and categorical paths run (oblique too).
    a = _pred(_fit(kind, 40000, env, n_estimators=5, n_jobs=1), kind, 40000)
    b = _pred(_fit(kind, 40000, env, n_estimators=5, n_jobs=4), kind, 40000)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("env", SF_ARMS)
def test_save_load_and_pickle_exact(env: dict[str, str], tmp_path: Path) -> None:
    m = _fit("bin", 800, env)
    p = _pred(m, "bin", 800)
    m.save_model(str(tmp_path / "m.json"))
    m2 = MiterClassifier.load_model(str(tmp_path / "m.json"))
    np.testing.assert_array_equal(p, _pred(m2, "bin", 800))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 800))


def test_log_reports_fitted_classes(tmp_path: Path) -> None:
    log = tmp_path / "a1.log"
    _fit("bin", 900, {**U2, "a1": "sf", "a1_log": str(log)})
    lines = log.read_text().splitlines()
    assert len(lines) == 1  # calibrated once per fit (before the first tree)
    assert lines[0].startswith("a1sf n_root=900 reps=16")
    # one-cut, scan, one-hot and grouped classes all have a root fit
    for c in range(4):
        assert f" c{c}.d0:" in lines[0], c


def test_min_gain_to_split_still_decides_whether_a_level_exists(tmp_path: Path) -> None:
    # A1-SF ranks every feasible family, but a level is grown only if some family's gain is above
    # min_gain_to_split: a huge bar gives stumps (depth 0), as without the switch.
    for env in ({**U2, "a1": "sf"}, {"a1": "sf"}):
        m = _fit("reg", 600, env, min_gain_to_split=1e12)
        m.save_model(str(tmp_path / "m.json"))
        trees = json.loads((tmp_path / "m.json").read_text())["trees"]
        assert all(t["depth"] == 0 for t in trees), env


def _root_shares(env: dict[str, str], R: int, tmp: Path) -> np.ndarray:
    f = tmp / "r.json"
    cnt = np.zeros(4)
    with _env(**env):
        for seed in range(R):
            rng = np.random.default_rng(seed)
            n = 400
            X = pd.DataFrame(
                {"bin": (rng.random(n) < 0.5).astype(float), "cont": rng.normal(size=n)}
            )
            X["cat"] = pd.Categorical(rng.integers(0, 12, n).astype(str))
            y = rng.integers(0, 2, n)
            m = MiterClassifier(
                n_estimators=1,
                random_state=seed,
                n_jobs=1,
                honest_min_depth="off",
                m_mult=0,
                max_ctr_complexity=0,
                early_stopping_rounds=None,
            ).fit(X, y)
            m.save_model(str(f))
            lv = json.loads(f.read_text())["trees"][0]["levels"]
            cnt[int(lv[0]["feature"]) if lv else 3] += 1
    return cnt / R


@pytest.mark.parametrize("env", SF_ARMS)
def test_null_root_choice_is_near_uniform_over_feature_types(
    env: dict[str, str], tmp_path: Path
) -> None:
    # Pure noise, one binary / one continuous / one 12-category feature (notes/ugain2/IMPL_B.md):
    # A1 gives about 57/32/11 %; calibrated p-values make the three about equally likely.
    sh = _root_shares(env, 90, tmp_path)
    assert sh[3] == 0.0
    assert np.all(sh[:3] > 0.2) and np.all(sh[:3] < 0.47), sh


def test_works_with_maxt_and_b2(tmp_path: Path) -> None:
    for env in ({**U2, "a1": "sf", "maxt": "kappa=1"}, {**U2, "a1": "sf", "b2": "pen"}):
        m = _fit("bin", 700, env)
        assert np.all(np.isfinite(_pred(m, "bin", 700)))


@pytest.mark.parametrize("bad", ["SF", "sf1", "2"])
def test_bad_spec_raises(bad: str) -> None:
    with pytest.raises(Exception, match="MITER_EXP_A1"):
        _fit("bin", 300, {"a1": bad})


def test_leafwise_ignores_sf_and_warns() -> None:
    a = _pred(_fit("bin", 600, {}, grow_policy="leafwise"), "bin", 600)
    with pytest.warns(
        RuntimeWarning, match="MITER_EXP_A1 set but grow_policy='leafwise'"
    ):
        m = _fit("bin", 600, {"a1": "sf"}, grow_policy="leafwise")
    np.testing.assert_array_equal(a, _pred(m, "bin", 600))
