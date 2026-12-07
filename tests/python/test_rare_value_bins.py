"""Rare distinct values get their own bin (audit 2026-12-05, DATA#2; LightGBM's rule).

Bin borders sit at quantiles of the codes, so a value held by fewer than about 1/255 of the rows had
no border: a 0/1 flag on 0.3% of the rows got one bin and no axis split could use it. Columns with at
most max_bin distinct codes now get a border at each distinct code that has none, when both sides of
the cut keep at least 3 rows (LightGBM's min_data_in_bin).
"""

from __future__ import annotations

import numpy as np
import pytest
from miter import MiterRegressor
from miter.data import Dataset


def _edges(x, **kw):
    return Dataset(np.asarray(x, dtype=np.float64).reshape(-1, 1), **kw).bin_edges(0).tolist()


def _numpy_rule(codes, max_bin=255):
    """The quantile edges alone (prototype rule, numpy)."""
    q = np.quantile(codes.astype(np.float64), np.linspace(0, 1, max_bin + 1)[1:-1])
    return sorted(set(np.ceil(q).astype(int).tolist()))


@pytest.mark.parametrize(("ones", "n"), [(3, 1000), (300, 100_000)])
def test_rare_flag_gets_its_own_bin(ones, n):
    x = np.zeros(n)
    x[:ones] = 1.0
    ds = Dataset(x.reshape(-1, 1))
    assert len(ds.bin_edges(0)) >= 1
    b = ds.bins[:, 0]
    assert len(set(b[:ones].tolist())) == 1 and b[0] != b[-1]  # flag rows apart from the rest


def test_two_rows_stay_merged_min_rows_per_bin():
    x = np.zeros(1000)
    x[:2] = 1.0
    ds = Dataset(x.reshape(-1, 1))
    assert len(set(ds.bins[:, 0].tolist())) == 1


def test_rare_top_levels_of_an_integer_column():
    x = np.concatenate([np.repeat([0, 1, 2], 330), [3, 3, 3, 4, 4, 4]]).astype(float)
    ds = Dataset(x.reshape(-1, 1))
    b = ds.bins[:, 0]
    assert len({int(b[x == v][0]) for v in range(5)}) == 5


def test_existing_edges_unchanged_when_values_already_apart():
    rng = np.random.default_rng(0)
    for x in (rng.integers(0, 10, 5000).astype(float), (rng.random(3000) < 0.3).astype(float)):
        ds = Dataset(x.reshape(-1, 1))
        codes = ds.codes[:, 0].astype(np.int64) + 32768
        assert ds.bin_edges(0).tolist() == _numpy_rule(codes)


def test_many_distinct_values_unchanged():
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    x[:5] = 50.0  # rare repeated value, but > max_bin distinct codes: quantile edges only
    ds = Dataset(x.reshape(-1, 1))
    codes = ds.codes[:, 0].astype(np.int64) + 32768
    assert ds.bin_edges(0).tolist() == _numpy_rule(codes)


def test_model_uses_a_rare_flag():
    rng = np.random.default_rng(2)
    n = 2000
    flag = np.zeros(n)
    flag[rng.choice(n, 6, replace=False)] = 1.0
    y = 5.0 * flag
    m = MiterRegressor(n_estimators=50, n_jobs=1, early_stopping_rounds=None).fit(flag.reshape(-1, 1), y)
    p = m.predict(np.array([[0.0], [1.0]]))
    assert p[1] - p[0] > 3.0  # before: one bin, the same prediction for both values


def test_never_more_than_max_bin_bins_and_nan_keeps_its_bin():
    # Outside audit 2026-12-07, Bug 1: value 0 on 500 rows puts a quantile edge at the minimum (an
    # empty bin 0); 254 more values on 3 rows each (255 distinct = max_bin) got a rare-value border
    # each, so 256 bins, the NaN bin wrapped to 0 (NaN rows trained as value 0's bin while predict
    # sends them by nan_go_left) and the histograms ran one bin past their 256-bin buffers.
    col = np.concatenate([np.zeros(500), np.repeat(np.arange(1, 255, dtype=np.float64), 3), np.full(20, np.nan)])
    ds = Dataset(col.reshape(-1, 1), max_bin=255, n_jobs=1)
    assert len(ds.bin_edges(0)) <= 254
    assert ds.num_bins_for_feature(0) <= 256  # regular bins + the NaN bin
    bins = ds.bins[:, 0]
    assert bins[-1] != bins[0]  # a NaN row is not in value 0's bin
    assert len(set(bins[:500 + 3 * 254].tolist())) == 255  # every value keeps its own bin
    # Training and prediction agree on the NaN rows (they hold the signal).
    y = np.where(np.isnan(col), 100.0, 0.0)
    m = MiterRegressor(n_estimators=20, learning_rate=0.5, max_depth=2, m_mult=0, n_jobs=1, random_state=0,
                       early_stopping_rounds=None)
    m.fit(col.reshape(-1, 1), y)
    p = m.predict(col.reshape(-1, 1))
    assert np.all(p[-20:] > 90.0), p[-20:]
    assert np.all(np.abs(p[:-20]) < 10.0)
