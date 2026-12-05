"""Bug classes from other GBDT libraries (2026-12-05 audit), as a regression suite.

Every case in _bug_classes.py must not FAIL; INFO cases (ok None) only record behaviour. c06 is a
known divergence whose fix changes models (B2: the linear quantizer's span on extreme
magnitudes), so it is an expected failure until that change lands.
"""

from __future__ import annotations

import warnings

import pytest
from _bug_classes import CASES

KNOWN_FAILURES = {
    "c06_extreme_magnitudes": "B2: linear quantizer span on extreme magnitudes (model-changing fix)",
}


def _params():
    for fn in CASES:
        marks = []
        if fn.__name__ in KNOWN_FAILURES:
            marks.append(
                pytest.mark.xfail(reason=KNOWN_FAILURES[fn.__name__], strict=True)
            )
        yield pytest.param(fn, id=fn.__name__, marks=marks)


@pytest.mark.parametrize("case", list(_params()))
def test_bug_class(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ok, detail = case()
    assert ok is not False, detail
