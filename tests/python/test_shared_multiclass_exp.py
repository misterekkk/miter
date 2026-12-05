"""Experimental shared-tree variants (exp/mc-algo2, MITER_EXP_SH_*): read per fit, off = today's fit,
thread-count invariant, saved and loaded like any shared fit; full-Hessian leaves match numpy."""
from __future__ import annotations

import pickle
from pathlib import Path

import miter
import numpy as np
import pandas as pd
import pytest

SWITCHES = ("MITER_EXP_SH_HW", "MITER_EXP_SH_ORTHO", "MITER_EXP_SH_FH", "MITER_EXP_SH_TB")


def _data(n: int = 600, k: int = 4, seed: int = 3) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    cats = np.array(list("abcde"))[rng.integers(0, 5, size=n)]
    z = x[:, 0] + 0.6 * x[:, 1] - 0.4 * x[:, 2] * x[:, 3] + 0.5 * (cats == "b") + 0.4 * rng.normal(size=n)
    y = np.searchsorted(np.quantile(z, np.linspace(0, 1, k + 1)[1:-1]), z)
    df = pd.DataFrame({f"x{j}": x[:, j] for j in range(4)})
    df["c"] = pd.Categorical(cats)
    df.loc[::19, "x0"] = np.nan
    return df, y


def _fit(df: pd.DataFrame, y: np.ndarray, **kw: object) -> miter.MiterClassifier:
    args: dict[str, object] = dict(n_estimators=40, learning_rate=0.1, early_stopping_rounds=None,
                                   random_state=5, multiclass_trees="shared", n_jobs=1)
    args.update(kw)
    return miter.MiterClassifier(**args).fit(df, y)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for s in SWITCHES:
        monkeypatch.delenv(s, raising=False)


@pytest.mark.parametrize("switch,value", [("MITER_EXP_SH_HW", "1"), ("MITER_EXP_SH_ORTHO", "1"),
                                          ("MITER_EXP_SH_FH", "1"), ("MITER_EXP_SH_TB", "3")])
@pytest.mark.parametrize("k", [3, 5])
def test_switch_changes_fit_threads_save_load(switch: str, value: str, k: int, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    df, y = _data(k=k)
    base = _fit(df, y)
    monkeypatch.setenv(switch, "0")
    off = _fit(df, y)
    np.testing.assert_array_equal(base.predict_proba(df), off.predict_proba(df))
    monkeypatch.setenv(switch, value)
    m1 = _fit(df, y, n_jobs=1)
    m4 = _fit(df, y, n_jobs=4)
    p1 = m1.predict_proba(df)
    np.testing.assert_array_equal(p1, m4.predict_proba(df))
    assert not np.array_equal(p1, base.predict_proba(df))  # SH_TB: a 3x round cap here
    for fmt in ("m.json", "m.bin"):
        path = tmp_path / fmt
        m1.save_model(str(path))
        np.testing.assert_array_equal(miter.MiterClassifier.load_model(str(path)).predict_proba(df), p1)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(m1)).predict_proba(df), p1)


def test_switches_leave_per_class_fits_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    df, y = _data(k=3)
    ref = _fit(df, y, multiclass_trees="per_class").predict_proba(df)
    for s in SWITCHES:
        monkeypatch.setenv(s, "3")
    np.testing.assert_array_equal(_fit(df, y, multiclass_trees="per_class").predict_proba(df), ref)


def test_tree_budget_cap_and_patience(monkeypatch: pytest.MonkeyPatch) -> None:
    df, y = _data(k=4)
    monkeypatch.setenv("MITER_EXP_SH_TB", "3")
    m = _fit(df, y, n_estimators=20)
    assert m.best_iteration_ == 60  # cap x min(K = 4, 3)
    monkeypatch.setenv("MITER_EXP_SH_TB", "9")
    assert _fit(df, y, n_estimators=20).best_iteration_ == 80  # cap x min(K, 9) = x 4
    # patience in trees: K x the rounds, so a shared fit with validation data runs longer
    tr, va = slice(0, 450), slice(450, None)
    kw = dict(n_estimators=3000, early_stopping_rounds=10, learning_rate=0.3)
    monkeypatch.setenv("MITER_EXP_SH_TB", "1")
    tb = miter.MiterClassifier(random_state=5, multiclass_trees="shared", **kw).fit(
        df.iloc[tr], y[tr], eval_set=[(df.iloc[va], y[va])])
    monkeypatch.delenv("MITER_EXP_SH_TB")
    off = miter.MiterClassifier(random_state=5, multiclass_trees="shared", **kw).fit(
        df.iloc[tr], y[tr], eval_set=[(df.iloc[va], y[va])])
    # both stop by patience (10 rounds vs 40 = 4 x 10) well before the cap
    assert len(off.val_loss_) - off.best_iteration_ == 10
    assert len(tb.val_loss_) < 3000 and len(tb.val_loss_) - tb.best_iteration_ == 40


@pytest.mark.parametrize("k,weighted", [(3, False), (4, True), (6, False)])
def test_full_hessian_leaves_match_numpy(k: int, weighted: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 2 of a depth-2 shared fit: per leaf, the step equals -lr (sum_i w_i (diag p_i - p_i p_i^T)
    + lambda I)^-1 sum_i w_i (p_i - e_{y_i}), with p_i the softmax after round 1 (varies by row)."""
    df, y = _data(n=500, k=k, seed=k)
    w = np.random.default_rng(1).uniform(0.5, 2.0, size=len(y)) if weighted else None
    monkeypatch.setenv("MITER_EXP_SH_FH", "1")
    lam, lr = 3.0, 0.3
    m = miter.MiterClassifier(n_estimators=2, learning_rate=lr, early_stopping_rounds=None, random_state=2,
                              multiclass_trees="shared", max_depth=2, lambda_l2=lam).fit(df, y, sample_weight=w)
    s1 = m._predict_raw(df, num_iteration=1)
    s2 = m._predict_raw(df, num_iteration=2)
    step = s2 - s1
    p = np.exp(s1 - s1.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    ww = np.ones(len(y)) if w is None else w
    onehot = np.eye(k)[y]
    leaves = np.unique(np.round(step, 9), axis=0, return_inverse=True)[1].ravel()
    assert 2 <= leaves.max() + 1 <= 4
    for leaf in np.unique(leaves):
        r = leaves == leaf
        pr, wr = p[r], ww[r]
        H = np.einsum("i,ij,jk->jk", wr, pr, np.eye(k)) - np.einsum("i,ij,ik->jk", wr, pr, pr)
        G = (wr[:, None] * (pr - onehot[r])).sum(axis=0)
        ref = -lr * np.linalg.solve(H + lam * np.eye(k), G)
        np.testing.assert_allclose(step[r][0], ref, rtol=1e-5, atol=1e-6)
        assert abs(ref.sum()) < 1e-6  # zero-sum: H 1 = 0, sum_k G_k = 0


def test_full_hessian_falls_back_above_16_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    df, y = _data(n=900, k=18)
    ref = _fit(df, y, n_estimators=10).predict_proba(df)
    monkeypatch.setenv("MITER_EXP_SH_FH", "1")
    np.testing.assert_array_equal(_fit(df, y, n_estimators=10).predict_proba(df), ref)
