"""Inputs of the legacy category-text fixture (tests/python/fixtures/legacy_cat_text_model.json).

The fixture model was fitted with miter 0c0bab6 (before the canonical category text of audit
2026-12-05 B3 / DATA#5 / DATA#6) on legacy_cat_X(); regenerate only with an old build:
    python tests/python/_legacy_cat_data.py  (writes the fixture and the expected predictions)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "legacy_cat_text_model.json"
FIXTURE_DF = (
    Path(__file__).resolve().parent / "fixtures" / "legacy_cat_text_f32_df.json"
)


def legacy_cat_X(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Object matrix: numeric x, float32 categories, strings with NaN-like objects, dates."""
    rng = np.random.default_rng(seed)
    f32 = np.array([0.1, 0.2, 0.3, 0.7], dtype=np.float32)
    nanlike = ["a", "b", np.float32("nan"), pd.NA, pd.NaT]
    dates = [
        np.datetime64("2020-01-01"),
        np.datetime64("2021-06-15"),
        np.datetime64("2022-12-31"),
    ]
    i_f = rng.integers(0, 4, n)
    i_s = rng.integers(0, 5, n)
    i_d = rng.integers(0, 3, n)
    x = rng.normal(size=n)
    X = np.empty((n, 4), dtype=object)
    X[:, 0] = x
    X[:, 1] = [f32[k] for k in i_f]
    X[:, 2] = [nanlike[k] for k in i_s]
    X[:, 3] = [dates[k] for k in i_d]
    y = (
        (i_f >= 2).astype(int) ^ (i_s >= 2).astype(int) ^ (i_d == 1).astype(int)
    ).astype(int)
    flip = rng.random(n) < 0.1
    return X, np.where(flip, 1 - y, y)


def legacy_f32_df(n: int = 400, seed: int = 14) -> tuple[pd.DataFrame, np.ndarray]:
    """DataFrame with a Categorical of float32 values (old text "0.10000000149011612")."""
    rng = np.random.default_rng(seed)
    c = rng.choice(np.array([0.1, 0.2, 0.3, 0.7]), n)
    y = c * 10 + 0.1 * rng.normal(size=n)
    df = pd.DataFrame(
        {"c": pd.Categorical(c.astype(np.float32)), "x": rng.normal(size=n)}
    )
    return df, y


if __name__ == "__main__":
    from miter import MiterClassifier, MiterRegressor

    X, y = legacy_cat_X()
    m = MiterClassifier(
        n_estimators=30,
        max_depth=3,
        early_stopping_rounds=None,
        n_jobs=1,
        random_state=1,
    )
    m.fit(X, y, categorical_feature=[1, 2, 3])
    FIXTURE.parent.mkdir(exist_ok=True)
    m.save_model(str(FIXTURE))
    exp = m.predict_proba(X)[:, 1]
    FIXTURE.with_suffix(".expected.json").write_text(
        json.dumps([float(v) for v in exp])
    )
    df, yr = legacy_f32_df()
    r = MiterRegressor(
        n_estimators=30,
        max_depth=3,
        early_stopping_rounds=None,
        n_jobs=1,
        random_state=1,
    ).fit(df, yr)
    r.save_model(str(FIXTURE_DF))
    FIXTURE_DF.with_suffix(".expected.json").write_text(
        json.dumps([float(v) for v in r.predict(df)])
    )
    print("wrote", FIXTURE, file=sys.stderr)
