"""Outlier fences of the linear quantizer (audit 2026-12-05, DATA#1 / OBLIQUE#1).

The 0.01% / 99.99% clip quantiles exclude nothing below 10,000 rows, so one extreme value set the
scale and every other row shared one or two codes (the feature vanished). Now lo / hi move in to
32 bulk widths beyond the bulk (values between the k-th smallest and k-th largest, k = max(1, 1% of
n)). Columns whose clip range is inside the fences keep exactly the old lo and scale.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from miter import MiterRegressor
from miter.data import Dataset


def _type7(sorted_v, q):
    pos = q * (len(sorted_v) - 1)
    i = math.floor(pos)
    j = min(i + 1, len(sorted_v) - 1)
    frac = pos - i
    a, b = float(sorted_v[i]), float(sorted_v[j])
    return a if (a == b or frac == 0.0) else a + frac * (b - a)


def _old_lo_scale(x):
    v = np.sort(x[np.isfinite(x)])
    lo, hi = _type7(v, 0.0001), _type7(v, 0.9999)
    if hi == lo:
        lo, hi = float(v[0]), float(v[-1])
    return lo, 65534.0 / (hi - lo)


def _params(x):
    lo, scale, const = Dataset(np.asarray(x, dtype=np.float64).reshape(-1, 1)).quantizer_params()
    return float(lo[0]), float(scale[0]), int(const[0])


def _clean_columns():
    rng = np.random.default_rng(0)
    yield rng.normal(size=1000)
    yield rng.uniform(size=300)
    yield rng.lognormal(0.0, 1.0, size=5000)
    yield rng.integers(0, 50, size=2000).astype(float)
    yield (rng.random(800) < 0.1).astype(float)
    yield rng.exponential(size=20000)
    x = rng.normal(size=500)
    x[:3] = np.nan
    yield x


@pytest.mark.parametrize("i", range(7))
def test_clean_columns_keep_their_codes(i):
    x = list(_clean_columns())[i]
    lo, scale, const = _params(x)
    lo0, scale0 = _old_lo_scale(x)
    assert const == 0 and lo == lo0 and scale == scale0  # bit-identical, not approximately


@pytest.mark.parametrize("n", [300, 1000, 5000])
@pytest.mark.parametrize("outlier", [1e6, -1e6, 999999.0])
def test_one_outlier_no_longer_erases_the_column(n, outlier):
    rng = np.random.default_rng(1)
    x = rng.uniform(size=n)
    x[0] = outlier
    ds = Dataset(x.reshape(-1, 1))
    codes = ds.codes[:, 0]
    assert len(np.unique(codes[1:])) > 0.9 * (n - 1)  # before: 1 or 2 distinct codes
    assert codes[0] == (32766 if outlier > 0 else -32768)  # the outlier saturates, apart from the bulk


def test_outlier_regression_matches_the_clean_fit():
    rng = np.random.default_rng(2)
    x = rng.uniform(size=(1000, 1))
    y = 10.0 * x[:, 0]
    x_bad = x.copy()
    x_bad[0, 0] = 1e6
    grid = np.linspace(0.05, 0.95, 10).reshape(-1, 1)
    kw = dict(n_estimators=200, n_jobs=1, early_stopping_rounds=None)
    clean = MiterRegressor(**kw).fit(x, y).predict(grid)
    bad = MiterRegressor(**kw).fit(x_bad, y).predict(grid)
    assert np.max(np.abs(clean - bad)) < 0.5  # before: a flat 5.17 for every grid point
    assert np.all(np.diff(bad) > 0)


def test_zero_width_bulk_is_left_alone():
    x = np.zeros(1000)
    x[:5] = 1.0
    x[5] = 1e6
    lo, scale, const = _params(x)
    lo0, scale0 = _old_lo_scale(x)
    assert (lo, scale) == (lo0, scale0)
