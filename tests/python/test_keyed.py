"""fit(groups=) / fit(time=) on the R6 engine (keyed lever 2; notes/port_v4/KEYED_PORT.md).

Checked here: input checks (one key, no missing values, length, column names, multiclass refused);
the keyed null is used by MITER_EXP_BRD=raw / wy when the keys support it (>= 4 groups and not all
singletons, >= 12 eras) and not otherwise; MITER_EXP_KEYED=iid turns it off; keys without
structure (singleton groups, one time) give bit-identical models; on clustered noise the keyed
null is stricter than the row permutations; lever 10 (row cross-fitting) is skipped with keys.
Every keyed draw checks in C++ that each parent's gradient total is kept (a violation raises), so
each keyed fit below also checks the conservation; tests/cpp/test_exp_keyed.cpp checks it, the
group sign sharing and the CTR leave-out of a row's own group directly."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

_ENV = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_MC": "shex",
}
_V4 = (
    "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,pairall,"
    "catanova,paircat,catpool,catbin,catcomb,raw,hub"
)


@contextmanager
def _env(brd: str | None = _V4, **extra: str) -> Iterator[None]:
    keys = {**(_ENV if brd is not None else {}), **({"MITER_EXP_BRD": brd} if brd else {}), **extra}
    old = {k: os.environ.get(k) for k in [*keys, *(k for k in os.environ if k.startswith("MITER_EXP_"))]}
    for k in old:
        os.environ.pop(k, None)
    os.environ.update(keys)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _params(**kw: Any) -> dict[str, Any]:
    p: dict[str, Any] = dict(n_estimators=40, learning_rate=0.05, random_state=3, n_jobs=1,
                             early_stopping_rounds=None, lambda_l2=1.0)
    p.update(kw)
    return p


def _grouped(n: int = 400, n_groups: int = 40, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g = rng.integers(0, n_groups, n)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    X["cat"] = pd.Categorical(rng.choice(list("pqrstu"), size=n))
    y = X["a"].to_numpy() + 1.5 * rng.normal(size=n_groups)[g] + 0.5 * rng.normal(size=n)
    return X, y, g


def test_input_checks() -> None:
    X, y, g = _grouped(120)
    m = MiterRegressor(**_params(n_estimators=5))
    with pytest.raises(ValueError, match="at most one"):
        m.fit(X, y, groups=g, time=g)
    with pytest.raises(ValueError, match="missing"):
        m.fit(X, y, groups=np.where(np.arange(120) == 3, np.nan, g.astype(float)))
    with pytest.raises(ValueError, match="missing"):
        m.fit(X, y, time=np.where(np.arange(120) == 3, np.nan, g.astype(float)))
    with pytest.raises(ValueError, match="values, X has"):
        m.fit(X, y, groups=g[:-1])
    with pytest.raises(ValueError, match="1-D"):
        m.fit(X, y, groups=np.stack([g, g], axis=1))
    with pytest.raises(ValueError, match="no such column"):
        m.fit(X, y, groups="nope")
    with pytest.raises(ValueError, match="DataFrame"):
        m.fit(X[["a", "b"]].to_numpy(), y, groups="a")
    yk = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    with pytest.raises(ValueError, match="multiclass"):
        MiterClassifier(**_params(n_estimators=5)).fit(X, yk, groups=g)


def test_column_name_and_report() -> None:
    X, y, g = _grouped(200)
    X["pid"] = g
    with _env():
        m = MiterRegressor(**_params()).fit(X, y, groups="pid")
    assert m.n_features_in_ == 6  # the key column stays a feature
    info = m.keyed_info_
    assert info["kind"] == "group" and info["units"] == len(np.unique(g)) and info["support"]
    with _env():
        m.fit(X, y)
    assert not hasattr(m, "keyed_info_")  # refit without keys clears it


@pytest.mark.parametrize("kind", ["groups", "time"])
@pytest.mark.parametrize("est", [MiterRegressor, MiterClassifier])
def test_projected_null_used(kind: str, est: Any) -> None:
    X, y, g = _grouped(400)
    yy = y if est is MiterRegressor else (y > np.median(y)).astype(int)
    with _env():
        m = est(**_params()).fit(X, yy, **{kind: g})
    info = m.keyed_info_
    assert info["projected_null_used"]
    assert info["kind"] == ("group" if kind == "groups" else "time")
    # RELAY RAW: 39 draws at the root and 19 per later level tested; WY: whole calibrations.
    levels = len(re.findall(r" j\d+:", m.raw_info_))
    assert info["raw_levels"] == levels
    assert info["raw_draws"] == 39 + 19 * (levels - 1)
    assert info["wy_cals"] >= 1 and info["wy_draws"] % info["wy_cals"] == 0 and info["wy_draws"] > 0
    if kind == "time":
        assert info["block"] >= 1


@pytest.mark.parametrize(
    "keys",
    [
        {"groups": np.arange(300) % 3},  # 3 groups (< 4)
        {"groups": np.arange(300)},  # all singletons
        {"time": np.arange(300) % 11},  # 11 eras (< 12)
    ],
)
def test_support_rule_falls_back_to_iid(keys: dict[str, Any]) -> None:
    X, y, _ = _grouped(300)
    with _env():
        m = MiterRegressor(**_params(n_estimators=10)).fit(X, y, **keys)
    info = m.keyed_info_
    assert not info["support"] and not info["projected_null_used"]
    assert info["raw_draws"] == 0 and info["wy_draws"] == 0


def _pred(est: Any, X: Any, y: Any, **kw: Any) -> np.ndarray:
    m = est(**_params()).fit(X, y, **kw)
    return m.predict_proba(X) if est is MiterClassifier else m.predict(X)


@pytest.mark.parametrize("brd", [_V4, None])
@pytest.mark.parametrize("est", [MiterRegressor, MiterClassifier])
def test_keys_without_structure_are_bit_identical(brd: str | None, est: Any) -> None:
    # Singleton groups: CTR blocks, honest halves and MAXT signs per row, keyed null off by the
    # support rule. One time value: CTR order unchanged (ties keep the random order). brd=None is
    # the default engine (honest split selection on for these small binary fits).
    X, y, _ = _grouped(300)
    yy = y if est is MiterRegressor else (y > np.median(y)).astype(int)
    with _env(brd):
        base = _pred(est, X, yy)
        np.testing.assert_array_equal(_pred(est, X, yy, groups=np.arange(300) + 7), base)
        np.testing.assert_array_equal(_pred(est, X, yy, time=np.full(300, 2.5)), base)


def test_iid_ablation_turns_the_keyed_null_off() -> None:
    # Without categoricals and with WY on (honest off, no MAXT) the keys act only through the
    # null: MITER_EXP_KEYED=iid gives the unkeyed model back, bit for bit.
    X, y, g = _grouped(300)
    X = X.drop(columns="cat")
    with _env():
        base = _pred(MiterRegressor, X, y)
        keyed = _pred(MiterRegressor, X, y, groups=g)
    with _env(MITER_EXP_KEYED="iid"):
        m = MiterRegressor(**_params()).fit(X, y, groups=g)
        iid = m.predict(X)
    assert m.keyed_info_["support"] and m.keyed_info_["mode"] == "iid"
    assert not m.keyed_info_["projected_null_used"]
    np.testing.assert_array_equal(iid, base)
    assert not np.array_equal(keyed, base)
    with _env(MITER_EXP_KEYED="zz"), pytest.raises(ValueError, match="MITER_EXP_KEYED"):
        MiterRegressor(**_params()).fit(X, y, groups=g)


def _clustered_noise(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 24 groups; y = group effect + row noise; the features are group-level noise (constant in a
    # group), so no feature carries signal beyond the training groups. Row permutations break the
    # groups and make the group-level fit look like signal; group sign flips do not.
    rng = np.random.default_rng(seed)
    n_groups, per = 24, 25
    g = np.repeat(np.arange(n_groups), per)
    Xg = rng.normal(size=(n_groups, 4))
    X = Xg[g] + 1e-3 * rng.normal(size=(n_groups * per, 4))
    y = 2.0 * rng.normal(size=n_groups)[g] + 0.3 * rng.normal(size=n_groups * per)
    return X, y, g


def test_keyed_null_is_stricter_on_clustered_noise() -> None:
    ranks_iid, ranks_key = [], []
    for seed in range(4):
        X, y, g = _clustered_noise(seed)
        with _env():
            iid = MiterRegressor(**_params(n_estimators=5)).fit(X, y)
            key = MiterRegressor(**_params(n_estimators=5)).fit(X, y, groups=g)
        r_iid = int(re.search(r"j0:[^ ]*rank=(\d+)/", iid.raw_info_).group(1))  # type: ignore[union-attr]
        r_key = int(re.search(r"j0:[^ ]*rank=(\d+)/", key.raw_info_).group(1))  # type: ignore[union-attr]
        ranks_iid.append(r_iid)
        ranks_key.append(r_key)
        assert key.raw_depth_ <= iid.raw_depth_
    # The observed root split beats every row permutation (rank 1 of 40) but not the group flips.
    assert max(ranks_iid) == 1
    assert np.mean(ranks_key) > 3


def test_lever10_skipped_with_keys() -> None:
    rng = np.random.default_rng(5)
    n = 240
    X = rng.uniform(-2, 2, size=(n, 3))
    y = np.sin(2 * X[:, 0]) + 0.2 * rng.normal(size=n)
    g = np.arange(n) // 6
    with _env(MITER_EXP_L10="cf2,b1,b2,f1,f5"):
        m = MiterRegressor(**_params()).fit(X, y)
        assert m.l10_info_  # ran without keys
        m.fit(X, y, groups=g)
    assert m.l10_info_ == {} and m._l10 is None  # {}: the lever did not run (as above N_CAP)
