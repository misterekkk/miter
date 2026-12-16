"""Bug triage of the assembled V4 engine (notes/bug_triage_v4/REPORT.md): regression tests for the fixes made on
fix/v4-triage, run under the V4 research env (notes/bug_bp_bagging/v4env.sh)."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor

_V4 = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_EBCAT": "full,ctr=trend",
    "MITER_EXP_QB": "dual",
    "MITER_EXP_SMALLH": "1",
    "MITER_EXP_MC": "shex",
    "MITER_EXP_BRD": (
        "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,obledge,catfix,pairall,"
        "catanova,paircat,catpool,catbin,catcomb,raw,hub"
    ),
    "MITER_EXP_L10": "cf2,b1,b2,f1,f5",
    "MITER_EXP_MCR6": "all",
    "MITER_EXP_ESPICK": "mcs",
    "MITER_EXP_KEYED": "auto",
}


@contextmanager
def _env(**over: str) -> Iterator[None]:
    keys = {**_V4, **over}
    old = {k: os.environ.get(k) for k in [*keys, *(k for k in os.environ if k.startswith("MITER_EXP_"))]}
    for k in old:
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in keys.items() if v})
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


# A noise-free regression target (every leaf exact after the split): ksmyth / Smyth gave phi = 0 in every leaf,
# BRD=bp's tree_posterior dropped leaves with phi <= 0, so every leaf was 0 and the model stayed constant
# (RMSE 12.4 on the NaN-group case, 0.48 on a step; notes/bug_triage_v4/nan_signal_v4.py).
@pytest.mark.parametrize("case", ["nan_group", "step"])
def test_v4_learns_a_noise_free_regression_target(case: str) -> None:
    col = np.concatenate([np.zeros(500), np.repeat(np.arange(1, 255, dtype=np.float64), 3), np.full(20, np.nan)])
    if case == "nan_group":
        y = np.where(np.isnan(col), 100.0, 0.0)
    else:
        col = np.nan_to_num(col, nan=7.0)
        y = np.where(col >= 100, 1.0, 0.0)
    with _env():
        m = MiterRegressor(n_estimators=50, learning_rate=0.3, max_depth=2, m_mult=0, n_jobs=1, random_state=0,
                           early_stopping_rounds=None)
        p = m.fit(col.reshape(-1, 1), y).predict(col.reshape(-1, 1))
    assert np.sqrt(np.mean((p - y) ** 2)) < 1e-3 * (y.max() - y.min())


# BRD=hub's Huber step mixed the weighted gradient w (F - y) with the residual-scale leaf value and counted rows:
# uniform sample_weight 10 blew a V4 regression fit up (train RMSE 1.8e9 vs 41; notes/bug_triage_v4/weights_blowup.py).
@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_v4_hub_step_with_sample_weights(lam: float) -> None:
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    rmse = []
    with _env():
        for c in (1.0, 10.0):
            m = MiterRegressor(n_estimators=100, lambda_l2=lam, n_jobs=1, random_state=0, early_stopping_rounds=None)
            p = m.fit(X, y, sample_weight=np.full(len(y), c)).predict(X)
            rmse.append(float(np.sqrt(np.mean((p - y) ** 2))))
    assert rmse[1] < 1.1 * rmse[0], rmse


# audit7-split-weights: the V4 noise statistics assume Var(g) = h at unit weights, so the weights' overall scale moved
# the model (x10: ~5 % of the prediction sd). MITER_EXP_WNORM=1 scales them to mean 1: the model is scale-free.
def test_v4_wnorm_makes_the_weight_scale_irrelevant() -> None:
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    w = np.random.default_rng(0).uniform(0.5, 2.0, len(y))
    preds = {}
    for tok in ("", "1"):
        with _env(MITER_EXP_WNORM=tok):
            for c in (1.0, 10.0):
                m = MiterRegressor(n_estimators=60, n_jobs=1, random_state=0, early_stopping_rounds=None)
                preds[tok, c] = m.fit(X, y, sample_weight=c * w).predict(X)
    assert np.array_equal(preds["1", 1.0], preds["1", 10.0])
    assert not np.array_equal(preds["", 1.0], preds["", 10.0])  # today: the scale matters
    with _env(MITER_EXP_WNORM="2"), pytest.raises(ValueError, match="MITER_EXP_WNORM"):
        MiterRegressor(n_estimators=2).fit(X, y, sample_weight=w)


# #57: absolute floors on y-unit quantities (tree_posterior, catanova, lv_stat / risk, the pair screen, MCS ties,
# the L10 blend) and the float32 g^2 channel made the V4 model depend on the target's unit: y * 2^-30 lost its
# leaves, y * 2^60 was refused, y + 1e6 merged the float32 regression CTR levels. Powers of two keep every float
# operation exact up to the scale, so y * 2^k must give 2^k times the predictions up to float noise.
@pytest.mark.parametrize("case", ["smooth", "weighted"])
@pytest.mark.parametrize("k", [-60, -30, 30, 60])
def test_v4_predictions_scale_with_the_target(case: str, k: int) -> None:
    r = np.random.default_rng(0)
    n = 300
    X = r.normal(size=(n, 5))
    y = X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.3 * r.normal(size=n)
    fk = {"sample_weight": r.uniform(0.5, 2.0, n)} if case == "weighted" else {}
    s = 2.0**k
    with _env():
        p0, p1 = (
            MiterRegressor(n_estimators=60, n_jobs=1, random_state=0, early_stopping_rounds=None)
            .fit(X, t, **fk)
            .predict(X)
            for t in (y, y * s)
        )
    assert np.max(np.abs(p1 / s - p0)) <= 1e-9 * np.std(p0)


def test_v4_regression_ctr_keeps_its_resolution_far_from_zero() -> None:
    import pandas as pd

    r = np.random.default_rng(0)
    n = 400
    x = r.normal(size=n)
    c = r.integers(0, 12, n)
    X = pd.DataFrame({"c": pd.Categorical(c.astype(str)), "x": x})
    y = r.normal(size=12)[c] + x + 0.5 * r.normal(size=n)
    with _env():
        p0, p1 = (
            MiterRegressor(lambda_l2=3.0, n_estimators=60, n_jobs=1, random_state=0, early_stopping_rounds=None)
            .fit(X, t)
            .predict(X)
            for t in (y, y + 1e6)
        )
    # lambda_l2 = 3 pinned: at the V4 default 1 this data hits an exact tie (an L10 inner fit's tree 13 picks a
    # mirrored categorical split, gains equal to 1e-10 relative), which the 1e6 shift's last-bit drift breaks the
    # other way (0.008 in the blend, notes/bug_triage_v4/REPORT_2.md). That is tie-breaking, not a floor.
    assert np.max(np.abs(p1 - 1e6 - p0)) <= 1e-6 * np.std(p0)


# #58: MITER_EXP_MCR6 refused sample weights. Weights are frequency weights in every MC_R6 statistic (prior, sketch,
# basis, depth probe, class statistics, leaf MAP, damping): unit weights give the unweighted fit bit for bit, and
# integer weights land near the fit on the rows repeated w times (the binner and the grower's noise model still see
# distinct rows), far from the unweighted fit.
def test_v4_mcr6_takes_sample_weights() -> None:
    from sklearn.datasets import load_wine

    X, y = load_wine(return_X_y=True)
    n = len(y)
    w = np.random.default_rng(0).integers(1, 4, n).astype(float)
    idx = np.repeat(np.arange(n), w.astype(int))

    def wll(p: np.ndarray) -> float:
        return float(np.sum(w * -np.log(np.clip(p[np.arange(n), y], 1e-15, 1.0))) / w.sum())

    with _env():
        fit = lambda XX, yy, **f: (  # noqa: E731
            MiterClassifier(n_estimators=60, n_jobs=1, random_state=0, early_stopping_rounds=None)
            .fit(XX, yy, **f)
            .predict_proba(X)
        )
        p0 = fit(X, y)
        assert np.array_equal(fit(X, y, sample_weight=np.ones(n)), p0)
        pw = fit(X, y, sample_weight=w)
        pd_ = fit(X[idx], y[idx])
    assert np.mean(np.abs(pw - pd_)) < 0.5 * np.mean(np.abs(p0 - pd_))
    assert abs(wll(pw) - wll(pd_)) < 0.5 * abs(wll(p0) - wll(pd_))


def _l10_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    logit = 1.5 * np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2]
    return X, (rng.random(300) < 1 / (1 + np.exp(-logit))).astype(int)


# V4 audit item B: validation_fraction subset X and the encoded labels but not the original labels MITER_EXP_L10's
# inner fits read (they saw other rows' labels). The blend must be the one of the same split done by hand.
def test_v4_l10_follows_the_validation_split() -> None:
    from miter.booster import _validation_split

    X, y = _l10_data()
    with _env():
        a = MiterClassifier(n_jobs=1, random_state=0, validation_fraction=0.2).fit(X, y).l10_info_
        tr, va = _validation_split(len(y), 0.2, 0, y.astype(float))
        b = MiterClassifier(n_jobs=1, random_state=0).fit(X[tr], y[tr], eval_set=[(X[va], y[va])]).l10_info_
    assert a == b


# V4 audit item B: Arrow input and pandas boolean-with-NA columns crashed the blend's feature reader; inner fits
# ignored categorical_feature.
def test_v4_l10_reads_arrow_and_nullable_columns() -> None:
    import pandas as pd
    import pyarrow as pa

    X, y = _l10_data()
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(5)])
    df["b"] = pd.array(np.arange(300) % 3 == 0, dtype="boolean")
    df.loc[::9, "b"] = pd.NA
    with _env():
        p_np = MiterClassifier(n_jobs=1, random_state=0).fit(X, y).predict_proba(X)
        t = pa.table({f"x{j}": X[:, j] for j in range(5)})
        p_pa = MiterClassifier(n_jobs=1, random_state=0).fit(t, y).predict_proba(t)
        MiterClassifier(n_jobs=1, random_state=0).fit(df, y).predict_proba(df)
    np.testing.assert_allclose(p_pa, p_np, rtol=0, atol=1e-12)


def test_v4_l10_inner_fits_keep_categorical_feature(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _l10_data()
    X[:, 0] = np.random.default_rng(1).integers(0, 6, len(y))
    seen = []
    orig = MiterClassifier.fit

    def spy(self: MiterClassifier, X_: object, y_: object, **kw: object) -> MiterClassifier:
        r = orig(self, X_, y_, **kw)
        seen.append(bool(self._model.is_categorical[0]))
        return r

    monkeypatch.setattr(MiterClassifier, "fit", spy)
    with _env():
        MiterClassifier(n_jobs=1, random_state=0).fit(X, y, categorical_feature=[0])
    assert len(seen) >= 3 and all(seen)


# V4 audit item B: the blend weight is cross-fitted for the full model; a truncated prediction leaves it out (with a
# warning) instead of applying it to raw scores it was not calibrated for.
def test_v4_l10_blend_is_not_applied_to_a_truncated_model() -> None:
    X, y = _l10_data()
    with _env():
        m = MiterClassifier(n_jobs=1, random_state=0, n_estimators=60, early_stopping_rounds=None).fit(X, y)
        assert m.l10_info_["accepted"]
        with pytest.warns(UserWarning, match="truncates the model"):
            p = m.predict_proba(X, num_iteration=10)
        np.testing.assert_allclose(p[:, 1], 1 / (1 + np.exp(-m._predict_raw_trees(X, num_iteration=10))), atol=1e-15)
        full = m.predict_proba(X, num_iteration=60)[:, 1]  # the full model keeps the blend
        assert np.max(np.abs(full - 1 / (1 + np.exp(-m._predict_raw_trees(X))))) > 1e-6


# V4 audit item C: MCR6's fisher depth ignored an explicit max_depth; MC=shex warned "no effect" at K = 3 where
# MC_R6 always grows the stacked tree.
def test_v4_mcr6_honours_max_depth_and_does_not_warn_at_three_classes() -> None:
    from sklearn.datasets import load_wine

    X, y = load_wine(return_X_y=True)
    with _env(), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = MiterClassifier(n_estimators=10, max_depth=2, n_jobs=1, random_state=0, early_stopping_rounds=None)
        m.fit(X, y)
    assert not [w for w in rec if "MITER_EXP_MC=shex" in str(w.message)]
    assert m.raw_depth_ == 2


# BOOST B5: eval_set rows can carry weights (LightGBM's eval_sample_weight); the validation loss, early stopping and
# MITER_EXP_ESPICK=mcs's round pick use them. Unit weights are the unweighted fit; their scale does not matter;
# weights that favour part of the validation rows move the kept round.
@pytest.mark.parametrize("task", ["reg", "bin"])
def test_v4_eval_sample_weight_reaches_the_round_pick(task: str) -> None:
    r = np.random.default_rng(0)
    X = r.normal(size=(600, 6))
    f = X[:, 0] + np.sin(2 * X[:, 1])
    y = f + r.normal(size=600) if task == "reg" else (f + r.normal(size=600) > 0).astype(int)
    est = MiterRegressor if task == "reg" else MiterClassifier
    Xv, yv, Xt, yt = X[:200], y[:200], X[200:], y[200:]
    wv = np.where(Xv[:, 0] > 0, 1.0, 1e-3)

    def fit(w: np.ndarray | None) -> tuple[int, np.ndarray, np.ndarray]:
        kw = {} if w is None else {"eval_sample_weight": [w]}
        m = est(n_estimators=400, learning_rate=0.1, n_jobs=1, random_state=0, early_stopping_rounds=30)
        m.fit(Xt, yt, eval_set=[(Xv, yv)], **kw)
        return m.best_iteration_, (m.predict(Xv) if task == "reg" else m.predict_proba(Xv)), np.asarray(m.val_loss_)

    with _env():
        b0, p0, v0 = fit(None)
        b1, p1, _ = fit(np.ones(200))
        b4, _, v4 = fit(np.full(200, 4.0))
        bw, _, vw = fit(wv)
    assert b1 == b0 and np.array_equal(p1, p0)
    assert b4 == b0 and np.allclose(v4, v0, rtol=1e-12)
    assert bw != b0 or not np.allclose(vw[: len(v0)], v0[: len(vw)])
    with pytest.raises(ValueError, match="eval_sample_weight needs eval_set"):
        est(n_estimators=2).fit(Xt, yt, eval_sample_weight=[np.ones(200)])


# Owner 2026-12-16: V4 is defined at lambda_l2 = 1. Under MITER_EXP_BRD=units an unset lambda_l2 of symmetric trees is
# 1 (it was 3, the estimator's default, while every V4 runner set 1); an explicit value is kept; without the switch the
# default stays 3; lambda_l2_ reports the value the fit used.
def test_v4_unset_lambda_is_one() -> None:
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    with _env():
        assert MiterRegressor()._build_params().lambda_l2 == 1.0
        assert MiterRegressor(lambda_l2=3.0)._build_params().lambda_l2 == 3.0
        assert MiterRegressor(grow_policy="leafwise")._build_params().lambda_l2 == 1.0
        kw = dict(n_estimators=30, n_jobs=1, random_state=0, early_stopping_rounds=None)
        a = MiterRegressor(**kw).fit(X, y)
        b = MiterRegressor(lambda_l2=1.0, **kw).fit(X, y)
        assert a.lambda_l2_ == 1.0 and np.array_equal(a.predict(X), b.predict(X))
    with _env(MITER_EXP_BRD=""):
        assert MiterRegressor()._build_params().lambda_l2 == 3.0


# MITER_EXP_BRD=nolam (owner 2026-12-16, a prereg arm): the V4 statistics read no lambda_l2; a set value
# other than 1 is ignored with a warning and the fit is the lambda_l2 = 1 fit.
def test_v4_nolam_ignores_lambda() -> None:
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    kw = dict(n_estimators=30, n_jobs=1, random_state=0, early_stopping_rounds=None)
    with _env(MITER_EXP_BRD=_V4["MITER_EXP_BRD"] + ",nolam"):
        with pytest.warns(UserWarning, match="nolam"):
            a = MiterRegressor(lambda_l2=5.0, **kw).fit(X, y)
        b = MiterRegressor(**kw).fit(X, y)
    assert a.lambda_l2_ == 1.0 and np.array_equal(a.predict(X), b.predict(X))


# RAW depth variants (V4 audit #5, owner 2026-12-16; prereg arms): today one passed level gives k = chain = 1 and none
# gives the reserve min(2, cap) = 2. E1 (rawmono): k >= min(2, cap) always. E2 (rawnores): no reserve, k = chain. E3
# (rawmono2): E2 without a pass, E1 with one. A one-step target passes the root only; pure noise passes nothing.
@pytest.mark.parametrize(
    ("tok", "k_step", "k_noise"), [("", 1, 2), ("rawmono", 2, 2), ("rawnores", 1, 1), ("rawmono2", 2, 1)]
)
def test_v4_raw_depth_variants(tok: str, k_step: int, k_noise: int) -> None:
    import re

    r = np.random.default_rng(0)
    X = r.normal(size=(300, 4))
    y_step = 1.5 * (X[:, 0] > 0) + r.normal(size=300)
    r = np.random.default_rng(1000)
    Xn, y_noise = r.normal(size=(300, 8)), r.normal(size=300)
    brd = _V4["MITER_EXP_BRD"] + ("," + tok if tok else "")
    with _env(MITER_EXP_BRD=brd, MITER_EXP_L10=""):
        ks = [
            int(
                re.search(
                    r"m=\d+ chain=\d+ k=(\d+)",
                    MiterRegressor(n_estimators=1, n_jobs=1, random_state=0, early_stopping_rounds=None)
                    .fit(XX, yy)
                    .raw_info_,
                ).group(1)
            )
            for XX, yy in ((X, y_step), (Xn, y_noise))
        ]
    assert ks == [k_step, k_noise]


def test_v4_raw_depth_variants_exclude_each_other() -> None:
    with _env(MITER_EXP_BRD=_V4["MITER_EXP_BRD"] + ",rawmono,rawmono2"), pytest.raises(Exception, match="exclude"):
        MiterRegressor(n_estimators=1, n_jobs=1).fit(np.random.default_rng(0).normal(size=(50, 2)), np.arange(50.0))
