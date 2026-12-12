"""MITER_EXP_BRD=catcomb (research switch, off by default; notes/catcomb): catanova's main and joint (leaf x category)
tests are combined by the exact null of their minimum p-value under the nested model (the joint statistic is the main
one plus an independent increment) instead of Bonferroni's min + ln 2. Checked here: the token needs catanova, it
changes regression, binary and multiclass fits (with catpool / catbin as in the CATBINP arm), and fits are the same on
1 and 4 threads. Parity with the numpy reference is a gtest (ExpCat.CombineMatchesReference,
ExpCat.CombAnovaMatchesReference; notes/catcomb/cat_comb_ref.py)."""

from __future__ import annotations

import numpy as np
import pytest
from test_exp_catbin import _BASE, _binary, _lisbon, _multi, _pred

ON = _BASE + ",catanova,paircat,catpool,catbin"


def test_catcomb_needs_catanova() -> None:
    X, y = _binary(300, 1)
    with pytest.raises(ValueError, match="catcomb needs catanova"):
        _pred(_BASE + ",catcomb", X, y, reg=False)


@pytest.mark.parametrize("kind", ["reg", "bin", "mc"])
def test_catcomb_acts_and_is_thread_count_independent(kind: str) -> None:
    reg = kind == "reg"
    X, y = _lisbon(400, 2) if reg else (_binary(1500, 2) if kind == "bin" else _multi(1200, 4))
    a = _pred(ON + ",catcomb", X, y, reg=reg, n_jobs=1)
    np.testing.assert_array_equal(a, _pred(ON + ",catcomb", X, y, reg=reg, n_jobs=4))
    assert not np.array_equal(a, _pred(ON, X, y, reg=reg))
