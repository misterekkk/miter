"""Regression tests for the 2026-12-07 audits (ours: notes/audit_2026-12-07; outside: Gemini, Bugs 1-8).

Each test reproduces a confirmed finding on exp/r3-dual 3e8c487 and fails there."""

from __future__ import annotations

import json

import numpy as np
import pytest
from miter import MiterRegressor
from miter import _core as mc

EXP = ("MITER_EXP_UGAIN", "MITER_EXP_A2", "MITER_EXP_MAXT", "MITER_EXP_B2", "MITER_EXP_EBCAT", "MITER_EXP_QB",
       "MITER_EXP_OBL_QBINS", "MITER_EXP_ES", "MITER_EXP_STEP", "MITER_EXP_PSEL")
FULL = {"MITER_EXP_UGAIN": "pq", "MITER_EXP_A2": "1", "MITER_EXP_MAXT": "kappa=1,h3=replace", "MITER_EXP_B2": "sf",
        "MITER_EXP_EBCAT": "full", "MITER_EXP_QB": "dual", "MITER_EXP_OBL_QBINS": "1", "MITER_EXP_ES": "pz0",
        "MITER_EXP_STEP": "refit", "MITER_EXP_PSEL": "1"}


def _env(monkeypatch, env):
    for k in EXP:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def _json(m):
    return json.loads(mc.model_to_json(m._model, 0))


def _reg_data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 4))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.1 * rng.standard_normal(n)
    return X, y


# Outside audit Bug 2: float32 g^2 (UGAIN) and float32 squared errors (ES=pz0) overflowed for |y| > ~1.8e19.
@pytest.mark.parametrize("ug", ["1", "pq"])
def test_ugain_fits_gradients_past_float32_g2(monkeypatch, ug):
    # Was: UGAIN=1 depth 0 trees, pq silently without debiasing; then a refusal past 2^60. Now the g^2 channel is
    # kept as (g 2^-k)^2 per tree (V4 triage): y * 2^70 gives the fit on y times 2^70.
    _env(monkeypatch, {"MITER_EXP_UGAIN": ug})
    X, y = _reg_data()
    kw = dict(n_estimators=3, max_depth=4, m_mult=0, n_jobs=1, random_state=0, early_stopping_rounds=None)
    p1 = MiterRegressor(**kw).fit(X, y).predict(X)
    p70 = MiterRegressor(**kw).fit(X, y * 2.0**70).predict(X) / 2.0**70
    np.testing.assert_allclose(p70, p1, rtol=0, atol=1e-9 * np.std(p1))


def test_pz0_is_scale_free_for_huge_targets(monkeypatch):
    _env(monkeypatch, {"MITER_EXP_ES": "pz0"})
    X, y = _reg_data()
    kw = dict(n_estimators=40, max_depth=3, m_mult=0, early_stopping_rounds=10, n_jobs=1, random_state=0)
    rounds = []
    for c in (1.0, 1e20):
        m = MiterRegressor(**kw).fit(X[:80], y[:80] * c, eval_set=[(X[80:], y[80:] * c)])
        rounds.append(len(m.val_loss_))
    assert rounds[0] == rounds[1], rounds  # was 40 vs 20: inf - inf = NaN, z = 0 stopped at the first checkpoint


# Outside audit Bug 3: under B2=sf the MAXT shadows stopped at min_gain 0 (the fit's trees use -inf), so tau_d
# averaged only the surviving shadows and fell to 0 where none reached depth d (no bar at all there).
def test_maxt_shadows_reach_every_depth_under_b2_sf(monkeypatch, tmp_path):
    log = tmp_path / "maxt.log"
    _env(monkeypatch, dict(FULL, MITER_EXP_MAXT_LOG=str(log)))
    rng = np.random.default_rng(42)
    n = 60
    X = rng.standard_normal((n, 4))
    X[:50, 0] = rng.standard_normal(50) * 0.1
    X[50:, 0] = 5.0
    y = (X[:, 0] > 2.0) * 5.0 + rng.standard_normal(n) * 0.2
    MiterRegressor(n_estimators=5, max_depth=8, min_data_in_leaf=8, lambda_l2=1.0, m_mult=0, n_jobs=1,
                   random_state=0, early_stopping_rounds=None).fit(X, y)
    line = log.read_text().strip().splitlines()[0]
    lv = {}
    for tok in line.split():
        if tok.startswith("d") and ":tau=" in tok:
            d, rest = tok.split(":", 1)
            kv = dict(x.split("=") for x in rest.split(","))
            lv[int(d[1:])] = (float(kv["tau"]), int(kv["cnt"]))
    assert len(lv) == 8
    assert lv[1][1] == 16, lv  # every shadow grows past a level of non-positive debiased gain (was 15)
    # No depth without a bar: a depth no shadow reaches takes the bar above it (was tau 0 at d6, d7).
    for d in range(1, 8):
        assert lv[d][1] > 0 or lv[d][0] == lv[d - 1][0], lv
    assert all(lv[d][0] != 0.0 for d in range(8)), lv


def _ctr_tables_used(j):
    used = set()
    for t in j["trees"]:
        for nd in t.get("levels", t.get("nodes", [])):
            if nd.get("kind") == "ctr":
                used.add(nd.get("ctr_id", nd.get("feature")))
    return len(j.get("ctr_tables", [])), len(used)


# Outside audit Bug 4: B2=sf registered CTR tables for the levels it then pruned; without early stopping they
# stayed in the model (and their gain fed the CTR partners' ranking of later trees).
def test_b2_pruned_levels_leave_no_ctr_tables(monkeypatch):
    import pandas as pd

    _env(monkeypatch, FULL)
    rng = np.random.default_rng(7)
    n = 200
    df = pd.DataFrame({"x0": rng.standard_normal(n), "c0": pd.Categorical([f"a{i % 20}" for i in range(n)]),
                       "c1": pd.Categorical([f"b{(i * 7) % 25}" for i in range(n)])})
    y = rng.standard_normal(n)
    m = MiterRegressor(n_estimators=20, max_depth=8, lambda_l2=1.0, early_stopping_rounds=None, n_jobs=1,
                       random_state=0).fit(df, y)
    n_tables, n_used = _ctr_tables_used(_json(m))
    assert n_tables == n_used, (n_tables, n_used)  # was 2 stored, 1 used


# Outside audit Bug 5 (and audit 2026-12-05 SPLIT#1): the UGAIN scorers lacked the empty-side guard of the plain
# scorers, so at lambda_l2 = 0 and min_sum_hessian_in_leaf = 0 a side of honest half-B rows (h = 0) gave 0/0 = NaN
# and dropped a valid candidate. lambda 0 must then pick the splits lambda 1e-12 picks.
@pytest.mark.parametrize("ug", ["1", "pq"])
def test_ugain_lambda0_matches_tiny_lambda_with_honest_rows(monkeypatch, ug):
    _env(monkeypatch, {"MITER_EXP_UGAIN": ug})
    for seed in (21, 23, 36, 56):  # UGAIN=1 differed on each (one level more or less)
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 6, (30, 2)).astype(float)
        y = rng.standard_normal(30) + 3 * (X[:, 0] > 2)
        res = []
        for lam in (0.0, 1e-12):
            m = MiterRegressor(n_estimators=1, max_depth=3, lambda_l2=lam, min_sum_hessian_in_leaf=0.0,
                               min_data_in_leaf=1, honest_min_depth=0, m_mult=0, early_stopping_rounds=None,
                               n_jobs=1, random_state=seed).fit(X, y)
            res.append([(lv["kind"], lv.get("feature"), lv.get("threshold_u16"))
                        for lv in _json(m)["trees"][0]["levels"]])
        assert res[0] == res[1], (seed, res)


# Outside audit Bug 6: ES=pz0 stopped a 1-row validation set at its first checkpoint (z = 0) even while the
# validation loss fell every round.
def test_pz0_does_not_stop_on_a_one_row_validation_set(monkeypatch):
    _env(monkeypatch, {"MITER_EXP_ES": "pz0"})
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    y = X[:, 0] + 0.1 * rng.standard_normal(40)
    m = MiterRegressor(n_estimators=30, max_depth=3, lambda_l2=1.0, early_stopping_rounds=5, early_stopping_rate=0.0,
                       early_stopping_offset=0, n_jobs=1, random_state=0).fit(X[:39], y[:39], eval_set=[(X[39:], y[39:])])
    rounds, best = len(m.val_loss_), m.best_iteration_
    # Only the plain patience rule may stop it now (was: rounds 20 with best_iteration 20).
    assert rounds == 30 or rounds - best >= 5, (rounds, best)


def _groups(j, feats):
    n_in = j["n_features"] - len(j.get("dual_source", [])) if "n_features" in j else None
    src = j.get("dual_source", [])
    return [src[f - n_in] if (n_in is not None and f >= n_in) else f for f in feats]


# Outside audit Bug 7: under QB=dual an oblique projection could combine a feature with its own copy
# (w0 * linear(x) + w1 * quantile(x)), and feature_fraction gave a flagged feature two tickets.
def test_dual_no_self_pairs_in_oblique_projections(monkeypatch):
    _env(monkeypatch, {"MITER_EXP_QB": "dual"})
    rng = np.random.default_rng(0)
    X = np.exp(rng.standard_normal((1000, 10)) * 2.5)
    y = np.log(X[:, 0]) - 0.5 * np.log(X[:, 1]) + 0.5 * rng.standard_normal(1000)
    m = MiterRegressor(n_estimators=20, max_depth=6, m_mult=4, early_stopping_rounds=None, n_jobs=1,
                       random_state=0).fit(X, y)
    j = _json(m)
    assert j.get("dual_source"), "no dual copies: the test lost its subject"
    n_obl, bad = 0, 0
    for t in j["trees"]:
        for lv in t.get("levels", []):
            if lv.get("kind") == "oblique":
                n_obl += 1
                g = _groups(j, lv["features"])
                bad += len(set(g)) < len(g)
    assert n_obl > 0
    assert bad == 0, (bad, n_obl)  # was 2 of 16


def test_dual_feature_fraction_draws_input_features(monkeypatch):
    _env(monkeypatch, {"MITER_EXP_QB": "dual"})
    rng = np.random.default_rng(1)
    X = np.exp(rng.standard_normal((600, 4)) * 2.5)
    y = np.log(X).sum(axis=1) + 0.3 * rng.standard_normal(600)
    m = MiterRegressor(n_estimators=40, max_depth=3, m_mult=0, feature_fraction=0.25, early_stopping_rounds=None,
                       n_jobs=1, random_state=0).fit(X, y)
    j = _json(m)
    assert len(j.get("dual_source", [])) == 4
    # feature_fraction 0.25 of 4 inputs = 1 input feature per tree (with its copy); it drew 2 of the 8 codings.
    for t in j["trees"]:
        g = {gg for lv in t.get("levels", []) for gg in _groups(j, [lv["feature"]])}
        assert len(g) <= 1, g


# Outside audit Bug 8: on leaf-wise trees the warning said MITER_EXP_STEP is ignored (twice) while STEP=refit ran,
# EBCAT's smooth token was silently ignored, and a STEP=refit fit could take 2 x time_limit.
def _leafwise_cat_data(seed=0, n=400):
    import pandas as pd

    rng = np.random.default_rng(seed)
    c = rng.integers(0, 30, n)
    eff = rng.standard_normal(30)
    X = pd.DataFrame({"x": rng.standard_normal(n), "c": pd.Categorical(c.astype(str))})
    y = eff[c] + 0.5 * X["x"].to_numpy() + rng.standard_normal(n)
    return X, y


def test_leafwise_step_refit_warning_tells_the_truth(monkeypatch):
    import warnings

    _env(monkeypatch, {"MITER_EXP_STEP": "refit"})
    X, y = _reg_data()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = MiterRegressor(grow_policy="leafwise", n_estimators=20, learning_rate=0.01, early_stopping_rounds=5,
                           early_stopping_rate=0.0, early_stopping_offset=0, n_jobs=1,
                           random_state=0).fit(X[:80], y[:80], eval_set=[(X[80:], y[80:])])
    msgs = [str(x.message) for x in w if "leafwise" in str(x.message)]
    assert msgs == [], msgs  # was: "MITER_EXP_STEP set ... ignored" twice, while the refit ran
    assert m.step_refit_


def test_leafwise_ebcat_smooth_token_acts(monkeypatch):
    X, y = _leafwise_cat_data()
    kw = dict(grow_policy="leafwise", n_estimators=30, cat_smooth=50.0, cat_l2=50.0, max_cat_to_onehot=1,
              early_stopping_rounds=None, n_jobs=1, random_state=0)
    _env(monkeypatch, {"MITER_EXP_EBCAT": "1"})
    p1 = MiterRegressor(**kw).fit(X, y).predict(X)
    _env(monkeypatch, {"MITER_EXP_EBCAT": "1,smooth"})
    p2 = MiterRegressor(**kw).fit(X, y).predict(X)
    assert not np.array_equal(p1, p2)  # was identical: leaf-wise read only on/off



# Our audit LEAF #1: PSEL and EBCAT=pen counted a categorical's encoder codes (C levels + OTHER + MISSING), not its
# C levels. A 3-level and a 2-level column offering the same root cut with the same gain tied (column order won);
# with C = the levels that hold rows the 2-level column (fewer candidates) must win.
@pytest.mark.parametrize("env", [{"MITER_EXP_PSEL": "1"}, {"MITER_EXP_PSEL": "1", "MITER_EXP_EBCAT": "pen"}])
def test_psel_counts_categorical_levels_not_encoder_codes(monkeypatch, env):
    import pandas as pd
    from miter import MiterClassifier

    _env(monkeypatch, env)
    wins = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n = 400
        lo = rng.random(n) < 0.5
        y = (rng.random(n) < np.where(lo, 0.3, 0.7)).astype(int)
        b = np.where(lo, "lo", np.where(rng.random(n) < 0.5, "hi1", "hi2"))
        a = np.where(lo, "lo", "hi")
        X = pd.DataFrame({"B3": pd.Series(b).astype("category"), "A2": pd.Series(a).astype("category")})
        m = MiterClassifier(n_estimators=1, max_depth=1, random_state=seed, n_jobs=1, early_stopping_rounds=None)
        lv = _json(m.fit(X, y))["trees"][0]["levels"][0]
        wins += lv["feature"] == 1
    assert wins == 10, wins  # EBCAT=pen: was 0 of 10 (B3 won every tie)


# Our audit LEAF #2: PSEL's axis count k was the binner's bins - 1, and on low-cardinality numerics the quantile
# interpolation leaves empty bins: a 3-valued numeric (2 real cuts) was charged like a 4-5-way family and lost to a
# 2-level categorical offering the same cut.
def test_psel_axis_count_ignores_empty_bins(monkeypatch):
    import pandas as pd
    from miter import MiterClassifier

    _env(monkeypatch, {"MITER_EXP_PSEL": "1"})
    kinds = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n = 400
        xn = rng.integers(0, 3, n)
        hi = xn >= 1
        y = (rng.random(n) < np.where(hi, 0.7, 0.3)).astype(int)
        X = pd.DataFrame({"x_num": xn.astype(float), "x_cat": pd.Series(np.where(hi, "hi", "lo")).astype("category")})
        m = MiterClassifier(n_estimators=1, max_depth=1, random_state=seed, n_jobs=1, early_stopping_rounds=None)
        kinds.append(_json(m.fit(X, y))["trees"][0]["levels"][0]["kind"])
    # Same cut, same gain; k = 2 cuts vs C = 2 one-hot levels: equal penalty, the first column (axis) keeps the tie.
    assert kinds.count("axis") == 10, kinds  # was 4 of 10
