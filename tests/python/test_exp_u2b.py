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
    "MITER_EXP_MAXT_LOG",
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
        return (
            df,
            np.digitize(s + 0.5 * rng.normal(size=n), [-0.5, 0.5]),
            MiterClassifier,
        )
    return (
        df,
        np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0]),
        MiterClassifier,
    )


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
    kw: dict[str, Any] = dict(
        n_estimators=8, random_state=0, n_jobs=1, early_stopping_rounds=None, max_depth=6
    )
    with _env(b2="1", b2_log=str(log)):
        m = MiterRegressor(**kw).fit(X, y)
    lines = [ln.split() for ln in log.read_text().splitlines()]
    assert len(lines) == 8 and all(ln[0] == "b2" for ln in lines)
    grown = np.array([int(ln[3].split("=")[1]) for ln in lines])
    kept = np.array([int(ln[4].split("=")[1]) for ln in lines])
    np.testing.assert_array_equal(kept, _depths(m, tmp_path))
    assert (grown == 6).all() and (kept < grown).all(), (grown, kept)
    # The kept depth K maximises the prefix sum sum_{j < K} D_j (ties to the shallower depth).
    for ln, k in zip(lines, kept, strict=True):
        pref = np.concatenate([[0.0], np.cumsum([float(v) for v in ln[5:]])])
        assert k == int(np.argmax(pref)), (k, pref)


def test_b2_pruned_leaves_are_the_merged_children(tmp_path: Path) -> None:
    # One tree, learning_rate 1, squared loss (g = F0 - y, h = 1): every leaf, pruned or not, must
    # hold -sum(g) / (n_leaf + lambda) over its rows.
    X, y = _noise_bits()
    lam = 3.0
    with _env(b2="1"):
        m = MiterRegressor(
            n_estimators=1,
            learning_rate=1.0,
            lambda_l2=lam,
            random_state=0,
            n_jobs=1,
            early_stopping_rounds=None,
        ).fit(X, y)
    p = m.predict(X)
    vals, inv = np.unique(p, return_inverse=True)
    assert len(vals) < 8  # pruned below the 3 distinct binary features' 8 cells
    m.save_model(str(tmp_path / "m.json"))
    f0 = float(json.loads((tmp_path / "m.json").read_text())["init_score"])
    for j, v in enumerate(vals):
        rows = inv == j
        assert v - f0 == pytest.approx(
            np.sum(y[rows] - f0) / (rows.sum() + lam), rel=1e-6, abs=1e-9
        )


@pytest.mark.parametrize("kind", ["bin", "mc"])
def test_sflip_shadows_leave_a1_and_b2_untouched(kind: str) -> None:
    # MAXT kappa = 0 keeps every level, so its 16 shadow growths must not change the model.
    for env in ({"a1": "1", "b2": "pen"}, {"ugain": "1", "a1": "q", "b2": "1"}):
        a = _pred(_fit(kind, 700, env), kind, 700)
        b = _pred(_fit(kind, 700, {**env, "maxt": "kappa=0,floor=0"}), kind, 700)
        np.testing.assert_array_equal(a, b)


def test_leafwise_ignores_the_switches_and_warns() -> None:
    a = _pred(_fit("bin", 600, {}, grow_policy="leafwise"), "bin", 600)
    with pytest.warns(
        RuntimeWarning,
        match="MITER_EXP_A1, MITER_EXP_B2 set but grow_policy='leafwise'",
    ):
        m = _fit("bin", 600, {"a1": "1", "b2": "1"}, grow_policy="leafwise")
    np.testing.assert_array_equal(a, _pred(m, "bin", 600))


@pytest.mark.parametrize(
    "env",
    [{"a1": "2"}, {"b2": "yes"}, {"b2": "pen"}, {"maxt": "kappa=-1"}, {"psel": "2"}],
)
@pytest.mark.filterwarnings("ignore:.*grow_policy='leafwise':RuntimeWarning")
def test_bad_spec_raises_for_leafwise_too(env: dict[str, str]) -> None:
    with pytest.raises(Exception, match="MITER_EXP_(A1|B2|MAXT|PSEL)"):
        _fit("bin", 300, env, grow_policy="leafwise")


@pytest.mark.parametrize(
    "env",
    [
        {"a1": "2"},
        {"a1": "q"},
        {"b2": "yes"},
        {"b2": "pen"},
        {"ugain": "1", "b2": "pen"},
    ],
)
def test_bad_spec_raises(env: dict[str, str]) -> None:
    with pytest.raises(Exception, match="MITER_EXP_(A1|B2)"):
        _fit("bin", 300, env)


def _hand_d(X: pd.DataFrame, y: np.ndarray, m: Any, lam: float, tmp: Path) -> np.ndarray:
    """Per-level debiased gain sum (G^2 - Q) / (H + lam) over children minus parents, from the saved
    levels (binary features: the cell is the tuple of the levels' feature values)."""
    f = tmp / "m.json"
    m.save_model(str(f))
    j = json.loads(f.read_text())
    g = (np.float32(j["init_score"]) - y.astype(np.float32)).astype(
        np.float64
    )  # squared loss, h = 1
    feats = [int(lv["feature"]) for lv in j["trees"][0]["levels"]]

    def score(cols: list[int]) -> float:
        if not cols:
            keys = np.zeros(len(y), dtype=int)
        else:
            keys = np.unique(X.to_numpy()[:, cols], axis=0, return_inverse=True)[1].ravel()
        G = np.bincount(keys, weights=g)
        Q = np.bincount(keys, weights=g * g)
        H = np.bincount(keys).astype(float)
        return float(np.sum((G * G - Q) / (H + lam)))

    return np.array([score(feats[: d + 1]) - score(feats[:d]) for d in range(len(feats))])


def test_b2_level_gain_matches_a_hand_computation(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 300
    X = pd.DataFrame((rng.random((n, 4)) < 0.5).astype(float), columns=[f"b{i}" for i in range(4)])
    y = (2 * X.b0 + X.b1 + 0.8 * X.b2 + 0.3 * rng.normal(size=n)).to_numpy()
    lam = 3.0
    log = tmp_path / "b2.log"
    with _env(b2="1", b2_log=str(log)):
        m = MiterRegressor(
            n_estimators=1,
            max_depth=3,
            lambda_l2=lam,
            m_mult=0,
            efb=False,
            honest_min_depth="off",
            random_state=0,
            n_jobs=1,
            early_stopping_rounds=None,
        ).fit(X, y)
    ln = log.read_text().split()
    got = np.array([float(v) for v in ln[5:]])
    want = _hand_d(X, y, m, lam, tmp_path)
    assert len(got) == 3 and ln[4] == "kept=3"
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_a1_prefers_the_binary_feature_on_an_equal_partition(tmp_path: Path) -> None:
    # x0 continuous (one partition per bin edge), b1 = (x0 > 0): the same best partition. Without A1
    # the tie goes to the first feature; A1's look-elsewhere penalty for 1 cut vs ~254 picks b1.
    rng = np.random.default_rng(2)
    x0 = rng.normal(size=1000)
    X = pd.DataFrame({"x0": x0, "b1": (x0 > 0).astype(float)})
    y = (x0 > 0) + 0.5 * rng.normal(size=1000)
    kw: dict[str, Any] = dict(
        n_estimators=1,
        max_depth=1,
        m_mult=0,
        honest_min_depth="off",
        random_state=0,
        n_jobs=1,
        early_stopping_rounds=None,
    )

    def root(env: dict[str, str]) -> int:
        with _env(**env):
            m = MiterRegressor(**kw).fit(X, y)
        f = tmp_path / "r.json"
        m.save_model(str(f))
        return int(json.loads(f.read_text())["trees"][0]["levels"][0]["feature"])

    assert root({}) == 0
    assert root({"a1": "1"}) == 1


def test_a1_null_winner_shares_stay_flat_with_depth(tmp_path: Path) -> None:
    # Null: 10 binary + 10 continuous noise features, y independent. A1's p-values must stay
    # calibrated at every depth: with the row count of one leaf in eps (instead of all s leaves),
    # deep levels favoured continuous features (audit B: shares 0.48 / 0.50 at depths 4 / 5).
    n, reps = 6400, 60
    tot = np.zeros(6)
    cont = np.zeros(6)
    f = tmp_path / "m.json"
    with _env(a1="1"):
        for seed in range(reps):
            rng = np.random.default_rng(seed)
            X = pd.DataFrame(
                np.hstack(
                    [
                        (rng.random((n, 10)) < 0.5).astype(float),
                        rng.normal(size=(n, 10)),
                    ]
                ),
                columns=[f"b{i}" for i in range(10)] + [f"c{i}" for i in range(10)],
            )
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
            for dd, lv in enumerate(json.loads(f.read_text())["trees"][0]["levels"]):
                tot[dd] += 1
                cont[dd] += int(lv["feature"]) >= 10
    share = cont / np.maximum(tot, 1)
    assert tot[4] >= reps // 2 and tot[5] >= reps // 2, tot
    assert (cont[4] + cont[5]) / (tot[4] + tot[5]) < 0.4, share


def _sin_reg() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(5)
    X = rng.uniform(-2, 2, size=(1000, 4))
    y = np.sin(2 * X[:, 0]) * X[:, 1] + 0.5 * rng.normal(size=1000)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(4)]), y


def test_b2_pen_with_a1_does_not_prune_a_strong_signal(tmp_path: Path) -> None:
    # B2=pen with A1 subtracts only the look-elsewhere part nu * 2 ln(p_adj / p_single). The old
    # code subtracted the whole -2 ln p_adj score (a chi2_s -> -2 ln p change of scale) and pruned
    # 83% of these trees.
    X, y = _sin_reg()
    log = tmp_path / "b2.log"
    with _env(a1="1", b2="pen", b2_log=str(log)):
        MiterRegressor(
            n_estimators=150,
            learning_rate=0.1,
            early_stopping_rounds=None,
            random_state=0,
            n_jobs=1,
            honest_min_depth="off",
            max_depth=6,  # the default depth rule would give this 1,000-row fit depth 5
        ).fit(X, y)
    rows = [ln.split() for ln in log.read_text().splitlines()]
    grown = np.array([int(r[3].split("=")[1]) for r in rows])
    kept = np.array([int(r[4].split("=")[1]) for r in rows])
    assert len(rows) == 150
    assert np.mean(kept < grown) < 0.3, np.mean(kept < grown)


def test_b2_pen_with_a1_differs_from_b2() -> None:
    # Noise regression: the look-elsewhere part is > 0 for the scans, so B2=pen prunes more than
    # B2=1 (the old code gave identical models here).
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(250, 5)), columns=[f"x{i}" for i in range(5)])
    y = rng.normal(size=250)
    kw: dict[str, Any] = dict(
        n_estimators=60,
        learning_rate=0.1,
        early_stopping_rounds=None,
        random_state=0,
        n_jobs=1,
        honest_min_depth="off",
    )
    with _env(ugain="1", a1="1", b2="1"):
        a = MiterRegressor(**kw).fit(X, y).predict(X)
    with _env(ugain="1", a1="1", b2="pen"):
        b = MiterRegressor(**kw).fit(X, y).predict(X)
    assert not np.array_equal(a, b)


def test_maxt_shadows_are_unchanged_by_b2(tmp_path: Path) -> None:
    # MAXT's shadow trees calibrate the level stop: B2's min_gain override must not reach them
    # (with a huge min_gain_to_split the shadows stop at the root; the old code grew them).
    def cal(env: dict[str, str], name: str) -> list[str]:
        log = tmp_path / name
        _fit(
            "reg",
            800,
            {**env, "maxt": "kappa=1,floor=0", "maxt_log": str(log)},
            n_estimators=3,
            min_gain_to_split=1e12,
        )
        return [p for p in log.read_text().split() if not p.startswith("secs=")]

    a = cal({}, "a.log")
    assert a == cal({"b2": "1"}, "b.log")


def test_b2_sf_needs_maxt() -> None:
    X, y, est = _data("reg", 300)
    with _env(b2="sf"), pytest.raises(ValueError, match="needs MITER_EXP_MAXT"):
        est(n_estimators=3, n_jobs=1).fit(X, y)


def test_b2_sf_prunes_noise_keeps_floor_and_signal(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(600, 6)), columns=[f"x{i}" for i in range(6)])
    kw: dict[str, Any] = dict(n_estimators=20, random_state=0, n_jobs=1, max_depth=8, honest_min_depth="off")
    with _env(maxt="kappa=1,h3=replace", b2="sf"):
        noise = _depths(MiterRegressor(**kw).fit(X, rng.normal(size=600)), tmp_path)
        a = MiterRegressor(**kw).fit(X, X["x0"] * X["x1"] + X["x2"]).predict(X)
        b = MiterRegressor(**kw).fit(X, X["x0"] * X["x1"] + X["x2"]).predict(X)
    assert noise.min() >= 3 and noise.mean() < 8  # MAXT's floor kept, noise levels pruned
    np.testing.assert_array_equal(a, b)
