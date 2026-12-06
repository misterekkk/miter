"""fit(groups=, time=): API, identities, the mechanisms M2 / M3 / M4, fit_report_ and
structured_holdout (notes/grouped_temporal/IMPL_REPORT.md)."""

from __future__ import annotations

import os
import pickle
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import miter
import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier, MiterRegressor, _core
from miter.booster import _extract_mixed_predict_inputs

KEYS = (
    "MITER_EXP_UGAIN",
    "MITER_EXP_A2",
    "MITER_EXP_PSEL",
    "MITER_EXP_EBCAT",
    "MITER_EXP_MAXT",
    "MITER_EXP_B2",
    "MITER_EXP_LOO_F",
    "MITER_EXP_A1",
    "MITER_EXP_GT_ABL",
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


def _grouped(n_groups: int = 60, m: int = 20, seed: int = 0, icc: float = 0.6) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), m)
    rng.shuffle(g)
    n = g.shape[0]
    x = rng.normal(size=(n, 3))
    spec = rng.normal(size=(n_groups, 3))[g]  # group-level attributes
    site = np.array([f"s{v}" for v in rng.integers(0, 25, n_groups)])[g]
    b = rng.normal(0.0, np.sqrt(icc), n_groups)[g]
    y = np.sin(1.5 * x[:, 0]) + 0.5 * spec[:, 0] + b + rng.normal(0.0, np.sqrt(1 - icc), n)
    X = pd.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "spec0": spec[:, 0], "spec1": spec[:, 1],
         "spec2": spec[:, 2], "site": pd.Categorical(site)}
    )
    return X, y, g


def _fit(X: pd.DataFrame, y: np.ndarray, cls: Any = MiterRegressor, **fit_kw: Any) -> Any:
    est = cls(n_estimators=40, random_state=3, n_jobs=1, early_stopping_rounds=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.fit(X, y, **fit_kw)


ENVS = [pytest.param({}, id="default"), pytest.param(FULL, id="full")]


# --------------------------------------------------------------------------------------------
# identities: a structure that carries no information changes nothing, bit for bit
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("env", ENVS)
def test_singleton_groups_are_no_groups(env: dict[str, str]) -> None:
    X, y, _ = _grouped()
    with _env(**env):
        a = _fit(X, y).predict(X)
        b = _fit(X, y, groups=np.arange(len(y))).predict(X)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("env", ENVS)
def test_all_equal_time_is_no_time(env: dict[str, str]) -> None:
    X, y, _ = _grouped()
    with _env(**env):
        a = _fit(X, y).predict(X)
        b = _fit(X, y, time=np.full(len(y), 7.0)).predict(X)
    np.testing.assert_array_equal(a, b)


def test_classifier_identities() -> None:
    X, y, g = _grouped()
    yb = (y > np.median(y)).astype(int)
    with _env(**FULL):
        a = _fit(X, yb, MiterClassifier).predict_proba(X)
        b = _fit(X, yb, MiterClassifier, groups=np.arange(len(y))).predict_proba(X)
        c = _fit(X, yb, MiterClassifier, groups=g).predict_proba(X)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("env", ENVS)
def test_groups_change_the_model_and_one_group_runs(env: dict[str, str]) -> None:
    X, y, g = _grouped()
    with _env(**env):
        a = _fit(X, y).predict(X)
        b = _fit(X, y, groups=g).predict(X)
        c = _fit(X, y, groups=np.zeros(len(y), dtype=int)).predict(X)
    assert not np.array_equal(a, b)
    assert np.all(np.isfinite(c))


def test_noise_term_zero_without_correlation_is_close_to_no_groups() -> None:
    # Groups unrelated to y (ICC 0): M3's tau2 is estimated near 0, so the model stays close to the
    # one without groups (not bit-identical: the estimate is not exactly 0 and the CTRs change).
    X, y, g = _grouped(icc=0.0, seed=1)
    X = X.drop(columns=["site"])
    with _env(**FULL, gt_abl="noctr"):
        a = _fit(X, y).predict(X)
        b = _fit(X, y, groups=g).predict(X)
    assert np.corrcoef(a, b)[0, 1] > 0.98


def test_ablations_isolate_mechanisms() -> None:
    X, y, g = _grouped()
    with _env(**FULL, gt_abl="noctr,nonoise,noflip"):
        a = _fit(X, y).predict(X)
        b = _fit(X, y, groups=g).predict(X)
    np.testing.assert_array_equal(a, b)  # every mechanism off: no change
    with _env(**FULL, gt_abl="noctr,noflip"):
        c = _fit(X, y, groups=g).predict(X)
    assert not np.array_equal(a, c)  # M3 alone acts


def test_bad_ablation_token_raises() -> None:
    X, y, g = _grouped()
    with _env(gt_abl="nope"), pytest.raises(Exception, match="MITER_EXP_GT_ABL"):
        _fit(X, y, groups=g)


# --------------------------------------------------------------------------------------------
# what the mechanisms do
# --------------------------------------------------------------------------------------------


def _trap(seed: int, k: int = 80, m: int = 25) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Per-group label + noise group-level specs (pseudo-replication)."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(k), m)
    spec = rng.normal(size=(k, 8))
    fg = np.tanh(spec[:, 0]) * 1.2
    y = (fg + rng.normal(0.0, 0.8, k))[g]
    X = pd.DataFrame({f"spec{j}": spec[g, j] for j in range(8)})
    X["noise"] = rng.normal(size=g.shape[0])
    return X, y, g, fg[g]


def test_m3_removes_pseudo_replication() -> None:
    # On a per-group label, the noise group-level specs look like signal to row-level statistics
    # (each group's label repeated m times). With groups (M3) the trees use them less and recover
    # f better, on average over seeds.
    gains_base, gains_grp, err_base, err_grp = [], [], [], []
    for seed in range(4):
        X, y, g, _ = _trap(seed)
        Xt, _, _, ft = _trap(100 + seed)
        with _env(**FULL):
            a = _fit(X, y)
            b = _fit(X, y, groups=g)
        imp_a = a.feature_importances_gain_
        imp_b = b.feature_importances_gain_
        gains_base.append(imp_a[1:8].sum() / max(imp_a.sum(), 1e-12))
        gains_grp.append(imp_b[1:8].sum() / max(imp_b.sum(), 1e-12))
        err_base.append(np.mean((a.predict(Xt) - ft) ** 2))
        err_grp.append(np.mean((b.predict(Xt) - ft) ** 2))
    assert np.mean(gains_grp) < np.mean(gains_base)
    assert np.mean(err_grp) < np.mean(err_base)


def test_m2_group_column_ctr_is_the_prior() -> None:
    # The group id as a high-cardinality categorical feature: with groups (M2) its ordered CTR is
    # the prior on every training row (no other group shares the level), so no CTR split on it.
    rng = np.random.default_rng(0)
    k, m = 150, 6
    g = np.repeat(np.arange(k), m)
    b = rng.normal(0.0, 1.0, k)[g]
    x = rng.normal(size=g.shape[0])
    y = x + b + rng.normal(0.0, 0.5, g.shape[0])
    X = pd.DataFrame({"x": x, "uid": pd.Categorical([f"u{v}" for v in g])})
    est = MiterRegressor(n_estimators=30, random_state=0, n_jobs=1, early_stopping_rounds=None,
                         max_cat_to_onehot=4, ctr_min_cardinality=4, max_cat_threshold=1)
    with _env():
        a = est.fit(X, y)
        n_ctr_a = a._model.n_ctr_tables
        b = MiterRegressor(**a.get_params()).fit(X, y, groups=g)
        n_ctr_b = b._model.n_ctr_tables
    assert n_ctr_a > 0
    assert n_ctr_b == 0


def test_m4_time_ordered_ctr_changes_ctr_only_when_order_differs() -> None:
    X, y, _ = _grouped()
    t = np.arange(len(y))
    with _env():
        a = _fit(X, y, time=t).predict(X)
        b = _fit(X, y, time=t[::-1].copy()).predict(X)
        c = _fit(X, y, time=t * 2.0 + 5.0).predict(X)  # same order, other values
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a, c)


# --------------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------------


def test_column_names_and_arrays_are_equivalent() -> None:
    X, y, g = _grouped()
    X2 = X.copy()
    X2["gid"] = g
    X2["when"] = pd.to_datetime("2020-01-01") + pd.to_timedelta(np.arange(len(y)) % 50, unit="D")
    with _env():
        a = _fit(X2, y, groups="gid", time="when").predict(X2)
        b = _fit(X2, y, groups=g, time=X2["when"].to_numpy()).predict(X2)
    np.testing.assert_array_equal(a, b)


def test_bad_inputs_raise() -> None:
    X, y, g = _grouped()
    with pytest.raises(ValueError, match="groups has"):
        _fit(X, y, groups=g[:-1])
    gn = g.astype(float)
    gn[3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        _fit(X, y, groups=gn)
    tn = np.arange(len(y), dtype=float)
    tn[0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        _fit(X, y, time=tn)
    with pytest.raises(ValueError, match="no such column"):
        _fit(X, y, groups="nope")
    with pytest.raises(ValueError, match="DataFrame"):
        _fit(X.to_numpy()[:, :6].astype(float), y, groups="x0")
    with pytest.raises(ValueError, match="numeric or datetime"):
        _fit(X, y, time=np.array(["a"] * len(y), dtype=object))


def test_zero_weight_rows_drop_their_structure() -> None:
    X, y, g = _grouped()
    w = np.ones(len(y))
    w[:50] = 0.0
    with _env(**FULL):
        a = _fit(X, y, sample_weight=w, groups=g).predict(X)
        b = _fit(X.iloc[50:], y[50:], groups=g[50:]).predict(X)
    np.testing.assert_array_equal(a, b)


def test_fit_report() -> None:
    X, y, g = _grouped()
    with _env():
        plain = _fit(X, y)
        est = _fit(X, y, groups=g, time=np.arange(len(y)))
    assert plain.fit_report_ == {"groups": None, "time": None}
    rep = est.fit_report_
    assert rep["groups"]["n_groups"] == 60
    assert 0.3 < rep["groups"]["icc_first_gradients"] < 0.9
    assert rep["groups"]["design_effect"] > 5
    assert {"spec0", "spec1", "spec2", "site"} <= set(rep["groups"]["group_level_features"])
    assert rep["mechanisms"]["M2_group_blocked_ctr"] and rep["mechanisms"]["M4_time_ordered_ctr"]
    assert not rep["mechanisms"]["M3_cluster_noise"]  # needs MITER_EXP_UGAIN=pq
    assert rep["validation"] == {"eval_set": False, "internal_holdout": False}
    assert "site" in rep["time"]["categorical"]
    with _env(**FULL):
        est = _fit(X, y, groups=g)
    assert est.fit_report_["mechanisms"]["M3_cluster_noise"]


def test_fit_report_time_warnings() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    t = np.arange(n)
    level = np.array([f"l{v}" for v in rng.integers(0, 30, n)], dtype=object)
    late = t > 1700
    level[late] = [f"new{v}" for v in rng.integers(0, 400, late.sum())]  # new levels arrive
    X = pd.DataFrame({"trend": t * 0.1 + rng.normal(size=n), "flat": rng.normal(size=n),
                      "lev": pd.Categorical(level)})
    y = rng.normal(size=n)
    with _env():
        est = _fit(X, y, time=t)
    rep = est.fit_report_["time"]
    text = " ".join(rep["warnings"])
    assert "trend" in text and "lev" in text and "flat" not in text
    assert rep["categorical"]["lev"]["new_level_rate_last_decile"] > 0.5


def test_no_hidden_holdout_and_warning_without_eval_set() -> None:
    X, y, g = _grouped()
    est = MiterRegressor(n_estimators=20, random_state=0, n_jobs=1)
    with _env(), pytest.warns(UserWarning, match="eval_set"):
        est.fit(X, y, groups=g)
    assert len(est.train_loss_) == 0 or len(est.val_loss_) == 0
    assert est.fit_report_["validation"]["internal_holdout"] is False
    assert any("structured_holdout" in s for s in est.fit_report_["notes"])


# --------------------------------------------------------------------------------------------
# structured_holdout
# --------------------------------------------------------------------------------------------


def test_structured_holdout_groups() -> None:
    _, _, g = _grouped()
    tr, va = miter.structured_holdout(groups=g, frac=0.25, random_state=1)
    assert set(g[tr]).isdisjoint(set(g[va]))
    assert len(tr) + len(va) == len(g)
    assert 0.2 < len(va) / len(g) < 0.4


def test_structured_holdout_time_gap_and_both() -> None:
    t = np.repeat(np.arange(50), 10)
    tr, va = miter.structured_holdout(time=t, frac=0.2, gap=3)
    assert t[tr].max() < t[va].min() - 3
    assert len(va) == 100
    g = np.tile(np.arange(10), 50)
    g[t >= 40] += 100  # later rows: mostly new groups, one old group continues
    g[(t >= 40) & (g == 100)] = 0
    tr, va = miter.structured_holdout(time=t, groups=g, frac=0.2)
    assert set(g[tr]).isdisjoint(set(g[va]))
    assert t[tr].max() < t[va].min()
    with pytest.raises(ValueError):
        miter.structured_holdout(frac=0.2)


def test_structured_holdout_with_eval_set_end_to_end() -> None:
    X, y, g = _grouped()
    tr, va = miter.structured_holdout(X, groups=g, frac=0.2)
    est = MiterRegressor(n_estimators=200, random_state=0, n_jobs=1)
    with _env():
        est.fit(X.iloc[tr], y[tr], groups=g[tr], eval_set=[(X.iloc[va], y[va])])
    assert est.fit_report_["validation"]["eval_set"] is True
    assert 0 < est.best_iteration_ <= 200


# --------------------------------------------------------------------------------------------
# persistence, threads, lignum
# --------------------------------------------------------------------------------------------


def test_save_load_pickle(tmp_path: Path) -> None:
    X, y, g = _grouped()
    with _env(**FULL):
        est = _fit(X, y, groups=g, time=np.arange(len(y)))
    p = est.predict(X)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    np.testing.assert_array_equal(MiterRegressor.load_model(str(path)).predict(X), p)
    est2 = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(est2.predict(X), p)
    assert est2.fit_report_["groups"]["n_groups"] == 60


@pytest.mark.parametrize("env", ENVS)
def test_thread_count_independent(env: dict[str, str]) -> None:
    X, y, g = _grouped(n_groups=200, m=15)
    preds = []
    for nj in (1, 4):
        est = MiterRegressor(n_estimators=25, random_state=1, n_jobs=nj, early_stopping_rounds=None)
        with _env(**env):
            est.fit(X, y, groups=g, time=np.arange(len(y)) % 37)
        preds.append(est.predict(X))
    np.testing.assert_array_equal(preds[0], preds[1])


@pytest.mark.parametrize("cls", [MiterRegressor, MiterClassifier])
def test_lignum_parity(cls: Any) -> None:
    X, y, g = _grouped()
    yy = y if cls is MiterRegressor else (y > 0).astype(int)
    with _env(**FULL):
        est = _fit(X, yy, cls, groups=g, time=np.arange(len(y)))
    model = est._model
    n, num, vocab, idx = _extract_mixed_predict_inputs(X, model, fitted_on_dataframe=True)
    ref = np.asarray(_core.predict_raw_mixed(model, n, num, vocab, idx, 0))
    np.testing.assert_array_equal(est._predict_raw(X), ref)
