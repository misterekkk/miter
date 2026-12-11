"""MITER_EXP_BRD=core (= wy, ebdq, bp; research switch, off by default): the BRD v2.1 statistical core on the engine
(notes/miter_v2/PORT_CORE.md). wy: joint Westfall-Young bar, Storey m_bar, SBB evidence, lookahead keep rule; ebdq:
empirical-Bayes depth of evidence-free trees; bp: Gaussian tree posterior + exact 1-D MAP leaves. Null behaviour,
scale invariance, thread-count independence, the calibration schedule and the stop on BRD's statistic."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor

_BASE = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=stack,recal=1",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_A1": "sf",
    "MITER_EXP_SMALLH": "1",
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


def _data(
    kind: str, n: int = 500, p: int = 5, seed: int = 3
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    c = rng.integers(0, 6, size=n)
    df["c"] = pd.Categorical(c.astype(str))
    s = X[:, 0] + 0.7 * X[:, 1] * X[:, 2] + 0.4 * (c % 3)
    if kind == "reg":
        return df, s + 0.5 * rng.normal(size=n)
    if kind == "bin":
        return df, (s + rng.logistic(size=n) > 0.5).astype(int)
    if kind in ("mc3", "mc5"):
        cuts = [-0.3, 0.9] if kind == "mc3" else [-0.8, 0.0, 0.7, 1.5]
        return df, np.digitize(s + 0.5 * rng.normal(size=n), cuts)
    if kind == "noise":
        return df, (rng.random(n) < 0.4).astype(int)
    if kind == "regnoise":
        return df, 3.0 * rng.normal(size=n)
    raise ValueError(kind)


def _fit(
    kind: str,
    brd: str | None,
    extra: dict[str, str | None] | None = None,
    data: Any = None,
    sample_weight: Any = None,
    **kw: Any,
) -> Any:
    X, y = _data(kind) if data is None else data
    est = MiterRegressor if kind in ("reg", "regnoise") else MiterClassifier
    params = dict(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=6,
        lambda_l2=1.0,
        random_state=2,
        n_jobs=1,
        early_stopping_rounds=None,
    )
    params.update(kw)
    m = est(**params)
    with _env({**_BASE, **(extra or {}), "MITER_EXP_BRD": brd}):
        m.fit(X, y, sample_weight=sample_weight)
    return m


def _spread(a: np.ndarray) -> float:
    return float(np.std(a[:, 1] if a.ndim == 2 else a))


def _pred(m: Any, X: Any) -> np.ndarray:
    return m.predict(X) if isinstance(m, MiterRegressor) else m.predict_proba(X)


@pytest.mark.parametrize(
    ("value", "env"),
    [
        ("core", {"MITER_EXP_UGAIN": None, "MITER_EXP_SMALLH": None}),
        # ("core" without MITER_EXP_A1 is valid since v3-clean: wy uses A1's p-values itself;
        # tests/python/test_exp_v3clean.py)
        ("ebdq", {}),
        ("bp", {}),
        ("wy,bogus", {}),
    ],
)
def test_bad_values_raise(value: str, env: dict[str, str | None]) -> None:
    with pytest.raises(ValueError, match="MITER_EXP"):
        _fit("bin", value, extra=env)


@pytest.mark.parametrize("kind", ["bin", "mc3", "mc5", "reg"])
@pytest.mark.parametrize("tok", ["wy", "wy,ebdq", "core"])
def test_tokens_act(kind: str, tok: str) -> None:
    X, _ = _data(kind)
    a = _pred(_fit(kind, None), X)
    b = _pred(_fit(kind, tok), X)
    assert not np.array_equal(a, b)
    assert np.all(np.isfinite(b))


def _tree_log(
    kind: str, path: Any, brd: str = "core", **kw: Any
) -> list[dict[str, float]]:
    _fit(kind, brd, extra={"MITER_EXP_BRD_TREE_LOG": str(path)}, **kw)
    rows = []
    for line in path.read_text().splitlines():
        f = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
        rows.append({k: float(v) for k, v in f.items()})
    return rows


@pytest.mark.parametrize("kind", ["noise", "regnoise"])
def test_pure_noise_stays_shallow_and_flat(kind: str, tmp_path: Any) -> None:
    """On pure noise no level beats the bar: trees keep about one level (K_hat 1; the prototype's null control:
    depth ~1.1). The posterior leaves still move (q_d ~ 1 / (1 + m_bar) ~ 0.25-0.4 with 6 features, as in the
    prototype); without a holdout the stop ends that drift (test_stop_on_brd_evidence). Not more than NEW2's."""
    rows = _tree_log(kind, tmp_path / "t.log", n_estimators=60)
    kept = np.array([r["kept"] for r in rows])
    khat = np.array([r["khat"] for r in rows])
    # <= 1.3 on macOS; 1.32 / 1.47 on Linux and Windows (libm differences in the p-values flip near-ties).
    assert kept.mean() <= 1.6
    assert khat.max() <= 1.0
    X, y = _data(kind)
    core = _pred(_fit(kind, "core", n_estimators=60), X)
    base = _pred(_fit(kind, None, n_estimators=60), X)
    assert _spread(core) <= 1.05 * _spread(base)


def test_signal_grows_deep(tmp_path: Any) -> None:
    rows = _tree_log("reg", tmp_path / "t.log", n_estimators=30)
    assert rows[0]["kept"] >= 3  # the first trees carry evidence at several levels
    assert rows[0]["ev"] > 0


def test_regression_target_scale_invariant() -> None:
    """y -> 1000 y: every statistic is a ratio of gain to noise, so the model scales by 1000 (up to float32
    gradients)."""
    X, y = _data("reg")
    a = _fit("reg", "core", data=(X, y))
    b = _fit("reg", "core", data=(X, 1000.0 * y))
    np.testing.assert_allclose(
        b.predict(X) / 1000.0, a.predict(X), rtol=1e-4, atol=1e-4 * np.std(y)
    )


@pytest.mark.parametrize("scale", [8.0, 10.0])
def test_weight_scale_invariant(scale: float) -> None:
    """w -> c w for every row (with `units`, which puts lambda in one-row units; without it the
    switch-off engine itself moves by ~0.4): the same regression model. Short fit: over a long
    fit near-tied candidates flip on the last-bit differences of the float gradients and the
    paths drift apart (classification already in tree 0; open question in PORT_CORE.md)."""
    X, y = _data("reg")
    a = _fit(
        "reg", "units,core", data=(X, y), sample_weight=np.ones(len(y)), n_estimators=12
    )
    b = _fit(
        "reg",
        "units,core",
        data=(X, y),
        sample_weight=np.full(len(y), scale),
        n_estimators=12,
    )
    np.testing.assert_allclose(_pred(b, X), _pred(a, X), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["bin", "mc3", "mc5", "reg"])
def test_thread_count_independent(kind: str) -> None:
    """n = 3,000, p = 12 (n_root x m >= 32,768: the OpenMP candidate loops and the per-thread buffers run)."""
    data = _data(kind, n=3000, p=12, seed=8)
    a = _pred(
        _fit(kind, "units,phi,obl,core", data=data, n_jobs=1, n_estimators=12), data[0]
    )
    b = _pred(
        _fit(kind, "units,phi,obl,core", data=data, n_jobs=4, n_estimators=12), data[0]
    )
    np.testing.assert_array_equal(a, b)


def _cal_rounds(kind: str, path: Any, n_estimators: int) -> list[tuple[int, int]]:
    _fit(
        kind,
        "core",
        extra={"MITER_EXP_BRD_CAL_LOG": str(path)},
        n_estimators=n_estimators,
    )
    out = []
    for line in path.read_text().splitlines():
        f = dict(t.split("=", 1) for t in line.split()[1:3])
        out.append((int(f["stream"]), int(f["round"])))
    return out


def test_calibration_schedule(tmp_path: Any) -> None:
    """The bar is recalibrated at each stream's rounds 0, 16, 64, 256, ...; per-class trees: one stream per class."""
    assert _cal_rounds("bin", tmp_path / "b.log", 70) == [(0, 0), (0, 16), (0, 64)]
    mc = _cal_rounds("mc3", tmp_path / "m.log", 20)
    assert sorted(mc) == sorted([(k, r) for k in range(3) for r in (0, 16)])
    sh = _cal_rounds(
        "mc5", tmp_path / "s.log", 20
    )  # shared trees: one stream, on the round
    assert sh == [(0, 0), (0, 16)]


def test_stop_on_brd_evidence() -> None:
    """stop under core: a round's evidence is its trees' largest candidate net evidence U - null_bar (nats) over the
    levels grown (test_stop_f8.py); pure noise stops early, a signal later."""
    kw = dict(n_estimators=600, learning_rate=0.05)
    noise = _fit("noise", "core,stop", **kw)
    sig = _fit("bin", "core,stop", **kw)
    assert noise.best_iteration_ < 150
    assert sig.best_iteration_ > noise.best_iteration_


def _step_lrs(kind: str, brd: str, path: Any, **kw: Any) -> list[float]:
    _fit(kind, brd, extra={"MITER_EXP_BRD_LOG": str(path)}, **kw)
    return [float(t.split("=", 1)[1]) for line in path.read_text().splitlines() for t in line.split() if t.startswith("lr=")]


@pytest.mark.parametrize("kind", ["bin", "reg", "mc3"])
def test_incurr_step_bounded(kind: str, tmp_path: Any) -> None:
    """step (F8 incurr_step): the round's step stays in [lr, 2 lr]; it is lr for the first W rounds and rises on
    a strong signal."""
    lr = 0.1
    lrs = _step_lrs(kind, "core,step", tmp_path / "s.log", n_estimators=80, learning_rate=lr)
    assert len(lrs) == 80
    assert all(lr * (1 - 1e-12) <= v <= 2 * lr * (1 + 1e-12) for v in lrs)
    assert lrs[:10] == [lr] * 10
    assert max(lrs) > lr


def test_incurr_step_noise_stays_at_lr(tmp_path: Any) -> None:
    """Pure noise: no net evidence, so the step stays at lr (it never amplifies noise)."""
    lrs = _step_lrs("noise", "core,step", tmp_path / "s.log", n_estimators=60, learning_rate=0.1)
    assert max(lrs) <= 0.1 * 1.05


def test_incurr_step_changes_fit_and_is_thread_independent() -> None:
    data = _data("bin", n=3000, p=12, seed=8)
    a = _pred(_fit("bin", "core,step", data=data, n_jobs=1, n_estimators=30), data[0])
    b = _pred(_fit("bin", "core,step", data=data, n_jobs=4, n_estimators=30), data[0])
    c = _pred(_fit("bin", "core", data=data, n_jobs=1, n_estimators=30), data[0])
    np.testing.assert_array_equal(a, b)
    assert np.max(np.abs(a - c)) > 1e-6


def test_incurr_step_needs_wy() -> None:
    with pytest.raises(ValueError, match="step needs wy"):
        _fit("bin", "step", n_estimators=2)


@pytest.mark.parametrize("kind", ["noise", "regnoise", "reg"])
def test_ebdqw_khat(kind: str, tmp_path: Any) -> None:
    """ebdqw (EBDQ_WCNT_S): K_hat from the strict weighted count; pure noise keeps K_hat = 1 (fit-wide alpha 0.05)."""
    rows = _tree_log(kind, tmp_path / "t.log", brd="core,ebdqw", n_estimators=60)
    khat = np.array([r["khat"] for r in rows])
    if kind != "reg":
        assert khat.max() <= 1.0
    assert khat.min() >= 1.0


def test_ebdqw_needs_wy() -> None:
    with pytest.raises(ValueError, match="ebdqw needs wy"):
        _fit("bin", "ebdqw", n_estimators=2)


class _EmaRef:
    """EBDQ_EMA's rule in plain Python (notes/ebdq_ema/ema_rule.py; same float operations as exp_brd::EmaDepth)."""

    def __init__(self, depth: int, lr: float, rounds: int) -> None:
        w = max(1.0, float(rounds) * lr / (2.0 - lr))
        self.z = -NormalDist().inv_cdf(0.05 / (float(depth - 1) * w))
        self.D, self.beta, self.last = depth, 1.0 - lr, -1
        self.s = [[0.0] * depth for _ in range(5)]  # sw, sw2, sx, sxx, sv0

    def advance(self, r: int) -> None:
        if self.last < 0:
            self.last = r
            return
        b = self.beta
        while self.last < r:
            for d in range(self.D):
                for i, f in enumerate((b, b * b, b, b, b)):
                    self.s[i][d] *= f
            self.last += 1

    def observe(self, d: int, dev: float, c_null: float) -> None:
        for i, x in enumerate((1.0, 1.0, dev, dev * dev, math.pi * math.pi / 6.0 * c_null * c_null)):
            self.s[i][d] += x

    def khat(self) -> int:
        sw, sw2, sx, sxx, sv0 = self.s
        best, cum, k = 0.0, 0.0, 1
        for d in range(1, self.D):
            if not sw[d] > 0.0:
                break
            m = sx[d] / sw[d]
            n = sw[d] * sw[d] / sw2[d]
            s2 = (sxx[d] / sw[d] - m * m) * n / (n - 1.0) if n > 1.0 + 1e-12 else 0.0
            cum += m - self.z * math.sqrt(max(s2, sv0[d] / sw[d]) / n)
            if cum > best:
                best, k = cum, d + 1
        return k


def test_ebdqema_tokens() -> None:
    with pytest.raises(ValueError, match="ebdqema needs wy"):
        _fit("bin", "ebdqema", n_estimators=2)
    with pytest.raises(ValueError, match="exclude each other"):
        _fit("bin", "core,ebdqema,ebdqw", n_estimators=2)


@pytest.mark.parametrize("kind", ["noise", "regnoise", "reg", "mc3"])
def test_ebdqema_replay_matches_rule(kind: str, tmp_path: Any) -> None:
    """ebdqema (EBDQ_EMA): the engine's K_ema per tree equals the rule replayed on its logged level evidence (every
    class stream pooled, aged per round), every tree keeps max(its own keep, min(K_ema, grown)); pure noise keeps
    K_ema = 1."""
    rows = _tree_log(kind, tmp_path / "t.log", brd="core,ebdqema", n_estimators=60)
    ref = _EmaRef(6, 0.1, 60)
    assert rows
    for r in rows:
        ref.advance(int(r["round"]))
        assert ref.khat() == int(r["khat"])
        grown = int(r["grown"])
        assert int(r["kept"]) == max(int(r["keep21"]), min(int(r["khat"]), grown))
        for d in range(grown):
            ref.observe(d, r[f"dev{d}"], r[f"cn{d}"])
    if kind in ("noise", "regnoise"):
        assert max(r["khat"] for r in rows) <= 1.0
    else:  # the signal's deep levels lift some trees above their own keep
        assert any(r["kept"] > r["keep21"] for r in rows)


def test_ebdqema_without_lift_is_wy(tmp_path: Any) -> None:
    """While K_ema = 1 the rule changes nothing: on pure noise wy,bp,ebdqema = wy,bp bit for bit."""
    rows = _tree_log("noise", tmp_path / "t.log", brd="wy,bp,ebdqema", n_estimators=40)
    assert max(r["khat"] for r in rows) <= 1.0
    X, _ = _data("noise")
    a = _pred(_fit("noise", "wy,bp", n_estimators=40), X)
    b = _pred(_fit("noise", "wy,bp,ebdqema", n_estimators=40), X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["bin", "mc3", "reg"])
def test_ebdqema_thread_count_independent(kind: str) -> None:
    data = _data(kind, n=3000, p=12, seed=8)
    a = _pred(_fit(kind, "units,phi,obl,core,ebdqema", data=data, n_jobs=1, n_estimators=30), data[0])
    b = _pred(_fit(kind, "units,phi,obl,core,ebdqema", data=data, n_jobs=4, n_estimators=30), data[0])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["bin", "reg"])
def test_obl_nan_route_train_equals_predict(kind: str) -> None:
    """AUDIT_W23 P-3.6: with 20 % NaN cells under obl, the training scores (train_loss_, from the grower's own row
    routing) equal the loss of predict on the same rows (the model's routing): a NaN row of an oblique split goes to
    the same side in training and in prediction."""
    rng = np.random.default_rng(11)
    n, p = 1500, 6
    X = rng.normal(size=(n, p))
    s = X[:, 0] - X[:, 1] + 0.5 * X[:, 2] * X[:, 3]
    X[rng.uniform(size=X.shape) < 0.2] = np.nan
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    y = (s + 0.3 * rng.normal(size=n) > 0).astype(int) if kind == "bin" else s + 0.3 * rng.normal(size=n)
    m = _fit(kind, "units,obl", data=(df, y), n_estimators=15, record_train_loss=True)
    if kind == "bin":
        pr = np.clip(m.predict_proba(df)[:, 1], 1e-15, 1 - 1e-15)
        loss = float(np.mean(-(y * np.log(pr) + (1 - y) * np.log(1 - pr))))
    else:
        loss = float(np.mean((m.predict(df) - y) ** 2))
    assert m.train_loss_[-1] == pytest.approx(loss, rel=1e-6)


def test_catfix_needs_wy() -> None:
    with pytest.raises(ValueError, match="catfix needs wy"):
        _fit("bin", "catfix", n_estimators=2)


def _dead_binary_data(seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 2000
    x = rng.normal(size=(n, 2))
    c0 = rng.integers(0, 5, n)
    b = rng.integers(0, 2, (n, 4))
    f = 0.8 * x[:, 0] + 0.6 * np.isin(c0, [0, 1])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-f))).astype(int)
    df = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "c0": pd.Categorical(c0)})
    for j in range(4):
        df[f"b{j}"] = pd.Categorical(b[:, j])
    return df, y


def test_catfix_dead_binaries_lose_rank() -> None:
    """catfix (Gemini 2026-12-10 A1): wy ranks a one-hot categorical on its signal, not signal + noise, so pure-noise
    binary columns stop outranking live splits (seed 2 of notes/gemfix/a1_synth.py: 78 -> 15 splits at 300 rounds)."""
    dead = {}
    for brd in ("core", "core,catfix"):
        data = _dead_binary_data(2)
        m = _fit("bin", brd, data=data, n_estimators=150, learning_rate=0.05)
        imp = dict(zip(data[0].columns, m.feature_importances_, strict=True))
        dead[brd] = sum(int(imp[f"b{j}"]) for j in range(4))
        assert np.all(np.isfinite(m.predict_proba(data[0])))
    assert dead["core,catfix"] < dead["core"]


@pytest.mark.parametrize("kind", ["bin", "mc3", "reg"])
def test_catfix_thread_count_independent(kind: str) -> None:
    X, _ = _data(kind)
    a = _pred(_fit(kind, "core,catfix", n_jobs=1), X)
    b = _pred(_fit(kind, "core,catfix", n_jobs=4), X)
    np.testing.assert_array_equal(a, b)
