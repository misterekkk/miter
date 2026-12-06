"""Bagging with CTR splits: out-of-bag rows follow the ordered (online) CTR, not the full-data
table that holds their own label (audit 2026-12-05 CTR#4)."""

from __future__ import annotations

import os
import tempfile

import miter
import numpy as np
import pandas as pd


def test_bagging_oob_rows_do_not_see_their_own_label_through_ctr() -> None:
    # Pure noise, every category level held by 2 rows, one CTR tree grown on a 10% bag with
    # learning_rate 1. With the full-data tables each out-of-bag row's side of the CTR split was
    # decided by its own label, so the training loss moved far from log 2 (up to 0.05 over these
    # seeds); with the ordered CTR it stays at the noise level.
    ln2 = float(np.log(2.0))
    losses = []
    for seed in range(8):
        n = 4000
        rng = np.random.default_rng(seed)
        lev = np.repeat(np.arange(n // 2), 2)
        rng.shuffle(lev)
        y = rng.integers(0, 2, n)
        X = pd.DataFrame({"c": pd.Categorical(lev.astype(str))})
        m = miter.MiterClassifier(
            n_estimators=1,
            early_stopping_rounds=None,
            record_train_loss=True,
            n_jobs=1,
            random_state=seed,
            max_categories=1,
            max_depth=2,
            bagging_fraction=0.1,
            learning_rate=1.0,
        ).fit(X, y)
        losses.append(m.train_loss_[-1])
    assert max(abs(v - ln2) for v in losses) < 0.01, losses


def _cat_data(n: int = 6000) -> tuple[pd.DataFrame, np.ndarray]:
    r = np.random.default_rng(3)
    X = pd.DataFrame(r.normal(size=(n, 4)), columns=[f"x{i}" for i in range(4)])
    X.loc[r.random(n) < 0.05, "x1"] = np.nan
    for j in range(3):
        X[f"c{j}"] = pd.Categorical(r.integers(0, 60, n).astype(str))
    z = (
        X.x0
        + 0.5 * X.x1.fillna(0)
        + (X.c0.cat.codes % 5) * 0.4
        + (X.c1.cat.codes % 3) * 0.3
    )
    return X, z.to_numpy() + r.normal(size=n)


def test_bagging_ctr_thread_independent_and_save_load() -> None:
    X, z = _cat_data()
    cases = [
        (miter.MiterRegressor, z, {}),
        (miter.MiterClassifier, (z > np.median(z)).astype(int), {}),
        (
            miter.MiterClassifier,
            np.digitize(z, [-1, 1]),
            {"multiclass_trees": "per_class"},
        ),
    ]
    for Est, y, kw in cases:
        fits = []
        for nj in (1, 4):
            m = Est(
                n_jobs=nj,
                n_estimators=30,
                random_state=1,
                early_stopping_rounds=None,
                bagging_fraction=0.5,
                record_train_loss=True,
                **kw,
            ).fit(X, y)
            p = m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X)
            fits.append((m, p))
        (m1, p1), (m4, p4) = fits
        assert np.array_equal(p1, p4)
        assert np.array_equal(np.asarray(m1.train_loss_), np.asarray(m4.train_loss_))
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "m.json")
            m4.save_model(f)
            m2 = type(m4).load_model(f)
        p2 = m2.predict_proba(X) if hasattr(m2, "predict_proba") else m2.predict(X)
        assert np.array_equal(p4, p2)
