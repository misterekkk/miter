"""One noise estimate for the symmetric tree's statistics (research switches, notes/full/NOISE_AUDIT.md):
MITER_EXP_UGAIN=pq (pooled-noise Q, also used by A2, PSEL / MAXT's nu, B2 and EBCAT) and the EBCAT
tokens ctr (the CTR bins get the partition search's empirical-Bayes shrinkage) and pen (PSEL charges a
shrunken partition the look-elsewhere penalty of its cut position only)."""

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
    "MITER_EXP_UGAIN",
    "MITER_EXP_A2",
    "MITER_EXP_PSEL",
    "MITER_EXP_EBCAT",
    "MITER_EXP_MAXT",
    "MITER_EXP_B2",
    "MITER_EXP_LOO_F",
    "MITER_EXP_A1",
)
FULL = {
    "ugain": "pq",
    "a2": "1",
    "psel": "1",
    "maxt": "kappa=1,h3=replace",
    "b2": "sf",
    "ebcat": "full",
}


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


def _one_tree(X: pd.DataFrame, y: np.ndarray, env: dict[str, str], **kw: Any) -> MiterRegressor:
    params: dict[str, Any] = dict(
        n_estimators=1,
        learning_rate=1.0,
        max_depth=1,
        min_data_in_leaf=1,
        lambda_l2=0.0,
        random_state=0,
        n_jobs=1,
        early_stopping_rounds=None,
    )
    params.update(kw)
    with _env(**env):
        return MiterRegressor(**params).fit(X, y)


def _extreme_data(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """300 rows of unit noise and one extreme-but-real row: y = 40 exactly where x = 2 (above every
    other x), so the split x > 1 isolates a one-row leaf whose own sum of g^2 equals G^2."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=300)
    x[0] = 2.0
    y = rng.normal(size=300)
    y[0] = 40.0
    return pd.DataFrame({"x": x, "z": rng.normal(size=300)}), y


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pq_keeps_an_extreme_but_real_leaf(seed: int) -> None:
    X, y = _extreme_data(seed)
    old = _one_tree(X, y, {"ugain": "1", "a2": "1"}).predict(X)
    pq = _one_tree(X, y, {"ugain": "pq", "a2": "1"}).predict(X)
    plain = _one_tree(X, y, {}).predict(X)
    assert plain[0] > 39.0
    # UGAIN's own Q: the one-row leaf has Q = G^2, so its debiased gain and A2's factor are 0.
    assert old[0] < 5.0, old[0]
    # Pooled noise: G^2 = 40^2 far above the noise variance (about 1 + 40^2 / 300), leaf kept.
    assert pq[0] > 35.0, pq[0]
    np.testing.assert_allclose(pq[1:], pq[1], rtol=0, atol=1e-12)


def test_pq_still_shrinks_a_pure_noise_leaf() -> None:
    # One binary feature (one possible split, no selection), y pure noise: A2's factor
    # (1 - H phi / G^2)_+ is 0 whenever the leaf mean is within one standard error, and never
    # above 1, so the fitted values move far less than the unshrunken ones.
    plain_dev = []
    pq_dev = []
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        X = pd.DataFrame({"b": rng.integers(0, 2, size=400).astype(float)})
        y = rng.normal(size=400)
        p0 = _one_tree(X, y, {}).predict(X)
        p1 = _one_tree(X, y, {"ugain": "pq", "a2": "1"}).predict(X)
        plain_dev.append(np.abs(p0 - y.mean()).max())
        pq_dev.append(np.abs(p1 - y.mean()).max())
        assert pq_dev[-1] <= plain_dev[-1] + 1e-12
    assert np.mean(pq_dev) < 0.5 * np.mean(plain_dev), (np.mean(pq_dev), np.mean(plain_dev))
    assert sum(d < 1e-12 for d in pq_dev) >= 8


def _heavy_tail_rmse(env: dict[str, str]) -> float:
    errs = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(1200, 4))
        f = np.exp(1.5 * X[:, 0])  # heavy-tailed but deterministic signal
        y = f + 0.5 * rng.normal(size=1200)
        df = pd.DataFrame(X, columns=list("abcd"))
        with _env(**env):
            m = MiterRegressor(
                n_estimators=150, learning_rate=0.1, random_state=seed, n_jobs=1, early_stopping_rounds=None
            ).fit(df[:800], y[:800])
        errs.append(float(np.sqrt(np.mean((m.predict(df[800:]) - f[800:]) ** 2))))
    return float(np.mean(errs))


def test_pq_fits_heavy_tailed_signal_better_than_own_q() -> None:
    old = _heavy_tail_rmse({"ugain": "1", "a2": "1"})
    pq = _heavy_tail_rmse({"ugain": "pq", "a2": "1"})
    assert pq < 0.9 * old, (pq, old)


def _data(kind: str, n: int) -> tuple[pd.DataFrame, np.ndarray, Any]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, 4))
    X[::9, 1] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    df["c_mid"] = pd.Categorical(rng.integers(0, 12, size=n).astype(str))
    df["c_big"] = pd.Categorical(rng.integers(0, 60, size=n).astype(str))
    eff = rng.normal(size=12) * 0.6
    s = X[:, 0] + 0.5 * np.nan_to_num(X[:, 1]) * X[:, 2] + eff[df["c_mid"].cat.codes.to_numpy()]
    if kind == "reg":
        return df, s + 0.5 * rng.standard_t(3, size=n), MiterRegressor
    if kind == "bin":
        return df, (s + rng.logistic(size=n) > 0).astype(int), MiterClassifier
    if kind == "mc3":
        return df, np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]), MiterClassifier
    return df, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]), MiterClassifier


def _fit(kind: str, n: int, env: dict[str, str], **kw: Any) -> Any:
    X, y, est = _data(kind, n)
    params: dict[str, Any] = dict(n_estimators=20, random_state=2, n_jobs=1, early_stopping_rounds=None)
    params.update(kw)
    with _env(**env):
        return est(**params).fit(X, y)


def _pred(m: Any, kind: str, n: int) -> np.ndarray:
    X, _, _ = _data(kind, n)
    out: np.ndarray = m.predict(X) if kind == "reg" else m.predict_proba(X)
    return out


KINDS = ["reg", "bin", "mc3", "mc"]
ENVS = [
    {"ugain": "pq"},
    {"ugain": "pq", "a2": "1", "psel": "1"},
    {"ugain": "pq", "a2": "1", "psel": "1", "b2": "pen"},
    {"ugain": "pq", "a2": "1", "a1": "q"},
    FULL,
    {**FULL, "loo_f": "1"},
]


@pytest.mark.parametrize("kind", KINDS)
def test_pq_differs_from_own_q_and_explicit_off_is_unset(kind: str) -> None:
    base = _pred(_fit(kind, 700, {}), kind, 700)
    np.testing.assert_array_equal(base, _pred(_fit(kind, 700, {"ugain": "0", "ebcat": "0"}), kind, 700))
    own = _pred(_fit(kind, 700, {"ugain": "1", "a2": "1"}), kind, 700)
    pq = _pred(_fit(kind, 700, {"ugain": "pq", "a2": "1"}), kind, 700)
    assert np.isfinite(pq).all()
    assert not np.array_equal(own, pq)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("env", ENVS, ids=lambda e: ",".join(f"{k}={v}" for k, v in e.items()))
def test_thread_count_independent(kind: str, env: dict[str, str]) -> None:
    a = _pred(_fit(kind, 2500, env, n_jobs=1), kind, 2500)
    b = _pred(_fit(kind, 2500, env, n_jobs=4), kind, 2500)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)


def test_bagging_and_honest_run() -> None:
    for env in (FULL, {"ugain": "pq", "a2": "1"}):
        m = _fit("bin", 900, env, bagging_fraction=0.7)
        assert np.isfinite(_pred(m, "bin", 900)).all()
        # H3 (honest_min_depth) stacks under pq without MAXT's h3=replace.
        m = _fit("bin", 900, {"ugain": "pq", "a2": "1", "psel": "1"}, honest_min_depth=2)
        assert np.isfinite(_pred(m, "bin", 900)).all()


def test_save_load_and_pickle(tmp_path: Path) -> None:
    m = _fit("bin", 800, FULL)
    p = _pred(m, "bin", 800)
    for fv in (None, 1):
        m.save_model(str(tmp_path / "m.json"), format_version=fv)
        loaded = MiterClassifier.load_model(str(tmp_path / "m.json"))
        np.testing.assert_array_equal(p, _pred(loaded, "bin", 800))
    np.testing.assert_array_equal(p, _pred(pickle.loads(pickle.dumps(m)), "bin", 800))


@pytest.mark.parametrize(
    ("name", "val"),
    [("ugain", "PQ"), ("ugain", "pq2"), ("ebcat", "1,bogus"), ("ebcat", "ctr,"), ("ebcat", "fullx")],
)
def test_bad_values_raise(name: str, val: str) -> None:
    with pytest.raises(Exception, match="MITER_EXP_" + name.upper()):
        _fit("bin", 300, {name: val})


@pytest.mark.parametrize("val", ["1,ctr", "ctr", "pen", "1,pen", "full", "ctr,pen", "smooth", "1,smooth"])
def test_ebcat_tokens_accepted(val: str) -> None:
    assert np.isfinite(_pred(_fit("bin", 400, {"ebcat": val}), "bin", 400)).all()


def test_ebcat_pen_acts_only_through_psel() -> None:
    # 100 levels with a real effect, CTRs off: the grouped penalty b_L (C - 1) - c_L is far
    # above the ordered one of 99 cut positions, so the choice of family changes with "pen".
    X, y = _cat_levels(1500, 100, 0, 0.5)

    def pred(env: dict[str, str]) -> np.ndarray:
        with _env(**env):
            m = MiterRegressor(
                n_estimators=20, random_state=0, n_jobs=1, max_ctr_complexity=0, early_stopping_rounds=None
            ).fit(X, y)
        out: np.ndarray = m.predict(X)
        return out

    np.testing.assert_array_equal(pred({"ebcat": "1"}), pred({"ebcat": "1,pen"}))
    assert not np.array_equal(pred({"ebcat": "1", "psel": "1"}), pred({"ebcat": "1,pen", "psel": "1"}))


def test_ebcat_smooth_drops_the_fixed_priors_of_shrunken_partitions() -> None:
    # cat_smooth / cat_l2 act on shrunken partitions only through "smooth"; with EBCAT off the
    # token does not exist, and with them set to 0 by hand "smooth" changes nothing.
    X, y = _cat_levels(1500, 100, 0, 0.5)

    def pred(env: dict[str, str], **kw: Any) -> np.ndarray:
        with _env(**env):
            m = MiterRegressor(
                n_estimators=15, random_state=0, n_jobs=1, max_ctr_complexity=0, early_stopping_rounds=None, **kw
            ).fit(X, y)
        out: np.ndarray = m.predict(X)
        return out

    assert not np.array_equal(pred({"ebcat": "1"}), pred({"ebcat": "1,smooth"}))
    np.testing.assert_array_equal(
        pred({"ebcat": "1"}, cat_smooth=0.0, cat_l2=0.0), pred({"ebcat": "1,smooth"}, cat_smooth=0.0, cat_l2=0.0)
    )


def test_ebcat_ctr_acts_only_with_ctrs() -> None:
    a = _pred(_fit("reg", 800, {"ebcat": "1"}, max_ctr_complexity=0), "reg", 800)
    b = _pred(_fit("reg", 800, {"ebcat": "1,ctr"}, max_ctr_complexity=0), "reg", 800)
    np.testing.assert_array_equal(a, b)
    c = _pred(_fit("reg", 800, {"ebcat": "1"}), "reg", 800)
    d = _pred(_fit("reg", 800, {"ebcat": "1,ctr"}), "reg", 800)
    assert not np.array_equal(c, d)


def _cat_levels(n: int, levels: int, seed: int, signal: float) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    c = rng.integers(0, levels, size=n)
    eff = rng.choice([-1.0, 1.0], size=levels)
    y = 0.5 * x + signal * eff[c] + rng.normal(size=n)
    return pd.DataFrame({"x": x, "c": pd.Categorical([f"L{v}" for v in c])}), y


def _cat_and_ctr_splits(m: Any, tmp: Path) -> tuple[int, int]:
    f = tmp / "m.json"
    m.save_model(str(f))
    cat = ctr = 0
    for t in json.loads(f.read_text())["trees"]:
        for nd in t.get("levels", []) + t.get("nodes", []):
            cat += nd.get("kind") == "categorical"
            ctr += nd.get("kind") == "ctr"
    return cat, ctr


def test_noise_categorical_partition_and_ctr_both_shrunk(tmp_path: Path) -> None:
    # 100 pure-noise levels with CTRs on (default). UGAIN=pq alone splits on the column both as
    # partitions and as CTRs; EBCAT shrinks the partitions only, so the CTR family takes over;
    # EBCAT=1,ctr shrinks both families with the same machinery and both mostly vanish.
    tot: dict[str, list[int]] = {"pq": [0, 0], "eb": [0, 0], "ebctr": [0, 0]}
    envs = {
        "pq": {"ugain": "pq"},
        "eb": {"ugain": "pq", "ebcat": "1"},
        "ebctr": {"ugain": "pq", "ebcat": "1,ctr"},
    }
    for seed in range(3):
        X, y = _cat_levels(2500, 100, seed, 0.0)
        for name, env in envs.items():
            with _env(**env):
                m = MiterRegressor(n_estimators=30, random_state=seed, n_jobs=1, early_stopping_rounds=None).fit(X, y)
            cat, ctr = _cat_and_ctr_splits(m, tmp_path)
            tot[name][0] += cat
            tot[name][1] += ctr
    assert tot["pq"][0] >= 30 and tot["pq"][1] >= 10, tot
    assert tot["eb"][0] <= 0.1 * tot["pq"][0], tot
    assert tot["ebctr"][0] <= 0.1 * tot["pq"][0], tot
    assert tot["ebctr"][1] <= 0.5 * tot["eb"][1], tot


def test_signal_categorical_still_used_under_full(tmp_path: Path) -> None:
    # 20 levels with effects +-1 (far above the noise): the categorical stays the root of (almost)
    # every tree, as a shrunken partition or a shrunken CTR.
    X, y = _cat_levels(2000, 20, 0, 1.0)
    with _env(**FULL):
        m = MiterRegressor(n_estimators=20, random_state=0, n_jobs=1, early_stopping_rounds=None).fit(X, y)
    m.save_model(str(tmp_path / "s.json"))
    roots = [(t.get("levels") or t.get("nodes"))[0] for t in json.loads((tmp_path / "s.json").read_text())["trees"]]
    on_cat = sum(r["kind"] in ("categorical", "ctr") for r in roots)
    assert on_cat >= 0.9 * len(roots), [r["kind"] for r in roots]


def test_leafwise_warns_for_pq_but_runs() -> None:
    with pytest.warns(RuntimeWarning, match="MITER_EXP_UGAIN"):
        m = _fit("bin", 400, {"ugain": "pq"}, grow_policy="leafwise")
    assert np.isfinite(_pred(m, "bin", 400)).all()
