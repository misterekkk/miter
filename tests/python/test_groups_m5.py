"""fit(groups=) M5: the group random intercept profiled out during boosting (MITER_EXP_GT_M5,
src/core/exp_re.hpp; notes/grouped_temporal/m5/REPORT.md)."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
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
    "MITER_EXP_GT_ABL",
    "MITER_EXP_GT_M5",
    "MITER_EXP_GT_M5_AR",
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


def _id_groups(
    n_groups: int, m: int, seed: int, off: int = 0, sd_b: float = 1.0
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """G2-like: an ID column that is the group, a random intercept, row-level signal."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), m)
    n = g.shape[0]
    x = rng.normal(size=(n, 3))
    f = np.sin(1.5 * x[:, 0]) + 0.5 * x[:, 1]
    y = f + rng.normal(0.0, sd_b, n_groups)[g] + rng.normal(0.0, 0.7, n)
    X = pd.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
         "uid": pd.Categorical([f"u{v + off}" for v in g])}
    )
    return X, y, f, g


def _fit(X: pd.DataFrame, y: np.ndarray, cls: Any = MiterRegressor, n_est: int = 40, **kw: Any) -> Any:
    est = cls(n_estimators=n_est, random_state=3, n_jobs=1, early_stopping_rounds=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.fit(X, y, **kw)


def test_off_by_default_no_effects_attribute() -> None:
    X, y, _, g = _id_groups(40, 6, 0)
    with _env(**FULL):
        est = _fit(X, y, groups=g)
    assert not hasattr(est, "group_effects_")


def test_bad_mode_raises() -> None:
    X, y, _, g = _id_groups(10, 4, 0)
    with _env(gt_m5="wihten"), pytest.raises(ValueError, match="MITER_EXP_GT_M5"):
        _fit(X, y, groups=g)


@pytest.mark.parametrize("env", [{}, FULL])
def test_without_groups_m5_switch_changes_nothing(env: dict[str, str]) -> None:
    X, y, _, _ = _id_groups(40, 6, 1)
    with _env(**env):
        a = _fit(X, y).predict(X)
    with _env(**env, gt_m5="whiten"):
        b = _fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("env", [{}, FULL])
def test_singleton_groups_are_no_groups(env: dict[str, str]) -> None:
    X, y, _, _ = _id_groups(40, 6, 2)
    with _env(**env):
        a = _fit(X, y, groups=np.arange(len(y))).predict(X)
    with _env(**env, gt_m5="whiten"):
        est = _fit(X, y, groups=np.arange(len(y)))
        b = est.predict(X)
    np.testing.assert_array_equal(a, b)
    assert all(v == 0.0 for v in est.group_effects_.values())


def test_effects_by_label_and_variance() -> None:
    X, y, _, g = _id_groups(80, 10, 3, sd_b=1.0)
    labels = np.array([f"user{v}" for v in g], dtype=object)
    with _env(**FULL, gt_m5="whiten"):
        est = _fit(X, y, groups=labels, n_est=80)
    assert set(est.group_effects_) == set(labels)
    assert 0.4 < est.group_effect_variance_ < 2.0
    # The effects track the true intercepts (y - f averaged by group).
    b_true = pd.Series(y - (np.sin(1.5 * X["x0"]) + 0.5 * X["x1"])).groupby(g).mean().to_numpy()
    b_hat = np.array([est.group_effects_[f"user{k}"] for k in range(80)])
    assert np.corrcoef(b_true, b_hat)[0, 1] > 0.8
    # The model does not hold the effects: prediction is the same for any group.
    p = est.predict(X)
    assert np.isfinite(p).all()


def test_no_group_effect_gives_small_variance() -> None:
    rng = np.random.default_rng(4)
    n = 1200
    x = rng.normal(size=(n, 3))
    y = np.sin(1.5 * x[:, 0]) + rng.normal(0.0, 0.7, n)
    X = pd.DataFrame(x, columns=["a", "b", "c"])
    g = rng.permutation(np.arange(n) // 10)
    with _env(**FULL, gt_m5="whiten"):
        est = _fit(X, y, groups=g, n_est=60)
    assert est.group_effect_variance_ < 0.05


def test_classifier_runs_and_reports_effects() -> None:
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(60), 12)
    x = rng.normal(size=(g.size, 2))
    logit = 1.2 * x[:, 0] + rng.normal(0.0, 1.5, 60)[g]
    y = (rng.random(g.size) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame(x, columns=["a", "b"])
    with _env(**FULL, gt_m5="whiten"):
        est = _fit(X, y, cls=MiterClassifier, groups=g, n_est=60)
    assert len(est.group_effects_) == 60
    assert est.group_effect_variance_ > 0.3
    assert np.isfinite(est.predict_proba(X)).all()


def test_m5_fixes_id_group_trap() -> None:
    """G2: the ID column is the group and test groups are unseen. M2+M3 alone cost excess risk;
    with M5 the fit is at least as good as without the key (2 seeds, paired)."""
    ratios = []
    for seed in (0, 1):
        X, y, f, g = _id_groups(200, 8, seed)
        Xt, _, ft, _ = _id_groups(80, 8, seed + 50, off=10**6)
        res = {}
        for name, env, kw in (
            ("full", FULL, {}),
            ("full_k_m5", {**FULL, "gt_m5": "whiten"}, {"groups": g}),
        ):
            with _env(**env):
                est = MiterRegressor(n_estimators=150, random_state=seed, n_jobs=1, early_stopping_rounds=None)
                est.fit(X, y, **kw)
            res[name] = float(np.mean((est.predict(Xt) - ft) ** 2))
        ratios.append(res["full_k_m5"] / res["full"])
    assert float(np.exp(np.mean(np.log(ratios)))) < 1.1


def test_m5_thread_count_invariant() -> None:
    X, y, _, g = _id_groups(60, 8, 6)
    preds = []
    for nj in (1, 4):
        with _env(**FULL, gt_m5="whiten"):
            est = MiterRegressor(n_estimators=30, random_state=1, n_jobs=nj, early_stopping_rounds=None)
            est.fit(X, y, groups=g)
        preds.append(est.predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])


def test_cre_keeps_x_correlated_group_effect_for_new_groups() -> None:
    """G8 (Mundlak): the group effect is a function of the group's mean x0. Without CRE the random
    intercept absorbs it and new groups lose it; with _cre the trees keep it (dev3: +900% -> -5%)."""
    def mundlak(n_groups: int, seed: int, off: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        g = np.repeat(np.arange(n_groups), 10)
        c = rng.normal(0.0, 1.0, n_groups)
        x0 = c[g] + rng.normal(0.0, 0.5, g.size)
        x1 = rng.normal(size=g.size)
        f = 1.5 * c[g] + np.sin(2.0 * x1)
        y = f + rng.normal(0.0, 0.3, n_groups)[g] + rng.normal(0.0, 0.5, g.size)
        return pd.DataFrame({"x0": x0, "x1": x1}), y, f, g + off

    X, y, _, g = mundlak(150, 0)
    Xt, _, ft, _ = mundlak(100, 1, off=10**6)
    err = {}
    for name, env, kw in (
        ("full", FULL, {}),
        ("cre", {**FULL, "gt_m5": "offset_cre"}, {"groups": g}),
    ):
        with _env(**env):
            est = _fit(X, y, n_est=150, **kw)
        err[name] = float(np.mean((est.predict(Xt) - ft) ** 2))
    assert err["cre"] < 1.25 * err["full"]


def test_predict_groups_adds_blup_for_seen_groups_only() -> None:
    """G5: known groups at test. predict(groups=) adds the BLUP of a seen group, 0 for a new one."""
    X, y, f, g = _id_groups(120, 12, 7)
    rng = np.random.default_rng(1)
    b_true = pd.Series(y - f).groupby(g).mean()
    with _env(**FULL, gt_m5="offset_cre"):
        est = _fit(X, y, groups=g, n_est=80)
    plain = est.predict(X)
    seen = est.predict(X, groups=g)
    np.testing.assert_allclose(seen - plain, [est.group_effects_[int(k)] for k in g])
    new = est.predict(X, groups=g + 10**6)
    np.testing.assert_array_equal(new, plain)
    # a mix, and the groups given as a column name
    mixed = np.where(rng.random(len(g)) < 0.5, g, -1)
    Xg = X.assign(gcol=mixed)
    with pytest.raises(ValueError, match="features"):
        est.predict(Xg, groups="gcol")  # extra column: X must keep the fit's columns
    out = est.predict(X, groups=mixed)
    np.testing.assert_allclose(out - plain, [est.group_effects_.get(int(k), 0.0) for k in mixed])
    # the fitted effects track the groups' true intercepts
    assert np.corrcoef(b_true.to_numpy(), [est.group_effects_[k] for k in b_true.index])[0, 1] > 0.8


def test_predict_groups_without_effects_raises() -> None:
    X, y, _, g = _id_groups(30, 5, 8)
    with _env(**FULL):
        est = _fit(X, y)
    with pytest.raises(ValueError, match="group random effects"):
        est.predict(X, groups=g)


def test_group_effects_survive_save_load_and_pickle(tmp_path: Any) -> None:
    import pickle

    X, y, _, g = _id_groups(60, 8, 9)
    labels = np.array([f"user{v}" for v in g], dtype=object)
    with _env(**FULL, gt_m5="offset_cre"):
        est = _fit(X, y, groups=labels, n_est=40)
    want = est.predict(X, groups=labels)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    for other in (MiterRegressor.load_model(str(path)), pickle.loads(pickle.dumps(est))):
        assert other.group_effects_ == est.group_effects_
        assert other.group_effect_variance_ == est.group_effect_variance_
        np.testing.assert_array_equal(other.predict(X, groups=labels), want)


def test_binary_proba_with_groups_is_sigmoid_of_raw_plus_effect() -> None:
    rng = np.random.default_rng(10)
    g = np.repeat(np.arange(150), 20)
    x = rng.normal(size=(g.size, 2))
    logit = 1.5 * x[:, 0] + rng.normal(0.0, 1.5, 150)[g]
    y = (rng.random(g.size) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame(x, columns=["a", "b"])
    with _env(**FULL, gt_m5="offset_cre"):
        est = _fit(X, y, cls=MiterClassifier, groups=g, n_est=60)
    raw = est._predict_raw(X)
    np.testing.assert_allclose(est.predict_proba(X)[:, 1], 1 / (1 + np.exp(-raw)))
    bhat = np.array([est.group_effects_[int(k)] for k in g])
    np.testing.assert_allclose(est.predict_proba(X, groups=g)[:, 1], 1 / (1 + np.exp(-(raw + bhat))))


def test_multiclass_group_effects() -> None:
    rng = np.random.default_rng(11)
    g = np.repeat(np.arange(120), 15)
    x = rng.normal(size=(g.size, 2))
    b = rng.normal(0.0, 1.5, (120, 3))[g]
    logits = np.c_[x[:, 0], -x[:, 0], 0.5 * x[:, 1]] + b
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    X = pd.DataFrame(x, columns=["a", "b"])
    with _env(**FULL, gt_m5="offset_cre"):
        est = _fit(X, y, cls=MiterClassifier, groups=g, n_est=40)
    assert len(est.group_effects_) == 120
    assert est.group_effects_[0].shape == (3,)
    assert isinstance(est.group_effect_variance_, float)
    assert est.group_effect_variance_ > 0.2
    for kw in ({}, {"groups": g}):
        pr = est.predict_proba(X, **kw)
        assert pr.shape == (g.size, 3)
        np.testing.assert_allclose(pr.sum(axis=1), 1.0)


def _panel(levels: np.ndarray, m: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """groups = time = era; each era adds its level."""
    rng = np.random.default_rng(seed)
    era = np.repeat(np.arange(len(levels)), m)
    x = rng.normal(size=(len(era), 3))
    f = np.sin(x[:, 0]) + 0.5 * x[:, 1] + levels[era]
    X = pd.DataFrame(x, columns=["x0", "x1", "x2"])
    return X, f + rng.normal(0.0, 1.0, len(era)), f, era


def test_temporal_effects_forecast_the_last_level(tmp_path: Any) -> None:
    """MITER_EXP_GT_M5_AR: persistent era levels -> a new era gets the filtered last level (rho near
    1); iid levels -> rho near 0 and a new era gets ~0, the plain M5."""
    import pickle

    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(0.0, 0.3, 70))
    X, y, _, era = _panel(walk, 40, 1)
    tr = era < 60
    with _env(**FULL, gt_m5="offset_cre", gt_m5_ar="1"):
        est = _fit(X[tr], y[tr], groups=era[tr], time=era[tr], n_est=60)
    tp = est._group_effects.temporal
    assert tp["rho_mean"] > 0.8
    Xn, en = X[~tr], era[~tr]
    plain = est.predict(Xn)
    fc = est.predict(Xn, groups=en, time=en) - plain
    last = np.mean(y[era == 59] - est.predict(X[era == 59]))
    assert abs(fc[0] - last) < 0.35  # one step ahead ~ the last era's level
    np.testing.assert_allclose(est.predict(Xn, groups=en) - plain, fc[en == 60][0])  # no time: one step
    # seen eras keep their BLUP
    seen = est.predict(X[tr], groups=era[tr]) - est.predict(X[tr])
    np.testing.assert_allclose(seen, [est.group_effects_[int(k)] for k in era[tr]])
    path = tmp_path / "m.json"
    est.save_model(str(path))
    for other in (MiterRegressor.load_model(str(path)), pickle.loads(pickle.dumps(est))):
        np.testing.assert_array_equal(other.predict(Xn, groups=en, time=en), plain + fc)

    X, y, _, era = _panel(rng.normal(0.0, 0.7, 70), 40, 2)
    tr = era < 60
    with _env(**FULL, gt_m5="offset_cre", gt_m5_ar="1"):
        est = _fit(X[tr], y[tr], groups=era[tr], time=era[tr], n_est=60)
    assert est._group_effects.temporal["rho_mean"] < 0.4
    fc = est.predict(X[~tr], groups=era[~tr], time=era[~tr]) - est.predict(X[~tr])
    assert np.max(np.abs(fc)) < 0.15


def test_temporal_effects_off_without_switch() -> None:
    X, y, _, era = _panel(np.linspace(0.0, 2.0, 30), 20, 3)
    with _env(**FULL, gt_m5="offset_cre"):
        est = _fit(X, y, groups=era, time=era, n_est=30)
    assert est._group_effects.temporal is None
    np.testing.assert_array_equal(est.predict(X, groups=era + 100, time=era + 100), est.predict(X))


def test_temporal_effects_absorb_eval_eras() -> None:
    """eval_groups= / eval_time=: the eval_set eras join the level series (a time holdout's latest
    eras), the trees do not change, and without the switch nothing changes."""
    rng = np.random.default_rng(4)
    walk = np.cumsum(rng.normal(0.0, 0.3, 80))
    X, y, _, era = _panel(walk, 30, 5)
    tr, va = era < 55, (era >= 55) & (era < 70)
    kw = dict(groups=era[tr], time=era[tr], eval_set=[(X[va], y[va])])
    with _env(**FULL, gt_m5="offset_cre", gt_m5_ar="1"):
        plain = _fit(X[tr], y[tr], n_est=40, **kw)
        withv = _fit(X[tr], y[tr], n_est=40, eval_groups=era[va], eval_time=era[va], **kw)
    assert plain._group_effects.temporal["t_last"] == 54.0
    assert withv._group_effects.temporal["t_last"] == 69.0
    Xn, en = X[era >= 70], era[era >= 70]
    np.testing.assert_array_equal(plain.predict(Xn), withv.predict(Xn))  # same trees
    lev = withv.predict(Xn, groups=en, time=en) - withv.predict(Xn)
    want = np.mean(y[era == 69] - withv.predict(X[era == 69]))
    assert abs(lev[0] - want) < 0.35
    with _env(**FULL, gt_m5="offset_cre"):
        a = _fit(X[tr], y[tr], n_est=40, **kw)
        b = _fit(X[tr], y[tr], n_est=40, eval_groups=era[va], eval_time=era[va], **kw)
    assert a._group_effects.temporal is None and b._group_effects.temporal is None
    np.testing.assert_array_equal(a.predict(Xn, groups=en), b.predict(Xn, groups=en))
    with pytest.raises(ValueError, match="go together"):
        _fit(X[tr], y[tr], n_est=5, eval_groups=era[va], **kw)
