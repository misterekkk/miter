"""MITER_EXP_EBLEAF (empirical-Bayes leaf prior estimated from the tree) and MITER_EXP_EBCAT's `pool`
token (two-level shared + leaf-specific category prior). Research switches, notes/full/shrink."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from miter import MiterRegressor

FULL = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_PSEL": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=replace",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
}


@contextmanager
def env(**kv: str) -> Iterator[None]:
    old = {k: v for k, v in os.environ.items() if k.startswith("MITER_EXP_")}
    for k in list(old):
        del os.environ[k]
    os.environ.update(kv)
    try:
        yield
    finally:
        for k in [k for k in os.environ if k.startswith("MITER_EXP_")]:
            del os.environ[k]
        os.environ.update(old)


def data(n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    eff = rng.normal(0, 1, 30)
    c = rng.integers(0, 30, n)
    x = rng.normal(size=(n, 2))
    y = eff[c] + 0.6 * x[:, 0] + np.sin(1.5 * x[:, 1]) + rng.normal(0, 0.7, n)
    X = pd.DataFrame(
        {"c": pd.Categorical([f"c{k}" for k in c]), "x0": x[:, 0], "x1": x[:, 1]}
    )
    return X, y


def fit(n_jobs: int = 1, **kv: str) -> np.ndarray:
    X, y = data()
    with env(**kv):
        m = MiterRegressor(n_estimators=60, random_state=0, n_jobs=n_jobs).fit(X, y)
    return m.predict(X)


def test_off_values_are_unchanged() -> None:
    base = fit()
    assert np.array_equal(base, fit(MITER_EXP_EBLEAF="0"))
    assert np.array_equal(fit(**FULL), fit(**FULL, MITER_EXP_EBLEAF="0"))


@pytest.mark.parametrize("mode", ["flat0", "flat", "hier", "hier0"])
def test_ebleaf_changes_model_and_is_thread_independent(mode: str) -> None:
    a = fit(**FULL, MITER_EXP_EBLEAF=mode)
    assert not np.array_equal(a, fit(**FULL))
    assert np.array_equal(a, fit(n_jobs=4, **FULL, MITER_EXP_EBLEAF=mode))
    assert np.all(np.isfinite(a))


def test_ebleaf_without_other_switches() -> None:
    a = fit(MITER_EXP_EBLEAF="hier0")
    assert np.all(np.isfinite(a)) and not np.array_equal(a, fit())


@pytest.mark.parametrize("ebcat", ["full,pool,unb", "full,unb"])
def test_unb_changes_model_and_is_thread_independent(ebcat: str) -> None:
    kv = dict(FULL, MITER_EXP_EBCAT=ebcat)
    a = fit(**kv)
    assert not np.array_equal(
        a, fit(**dict(FULL, MITER_EXP_EBCAT=ebcat.replace(",unb", "")))
    )
    assert np.array_equal(a, fit(n_jobs=4, **kv))


@pytest.mark.parametrize("ebcat", ["full,pool,tot", "full,pool,tot,unb"])
def test_tot_changes_model_and_is_thread_independent(ebcat: str) -> None:
    kv = dict(FULL, MITER_EXP_EBCAT=ebcat)
    a = fit(**kv)
    assert not np.array_equal(
        a,
        fit(**dict(FULL, MITER_EXP_EBCAT=ebcat.replace(",tot", ""))),
    )
    assert np.array_equal(a, fit(n_jobs=4, **kv))


def test_totg_is_thread_independent() -> None:
    # On this small fit totg may equal pool (tau_g^2 = 0 either way); the C++ test checks its maths.
    kv = dict(FULL, MITER_EXP_EBCAT="full,pool,totg")
    assert np.array_equal(fit(**kv), fit(n_jobs=4, **kv))


@pytest.mark.parametrize("ebcat", ["full,pool,share", "1,pool,share"])
def test_share_is_thread_independent(ebcat: str) -> None:
    kv = dict(FULL, MITER_EXP_EBCAT=ebcat)
    a = fit(**kv)
    assert np.all(np.isfinite(a))
    assert np.array_equal(a, fit(n_jobs=4, **kv))


def test_tot_without_pool_is_a_no_op() -> None:
    assert np.array_equal(fit(**dict(FULL, MITER_EXP_EBCAT="full,tot")), fit(**FULL))


def test_pool_changes_model_and_is_thread_independent() -> None:
    kv = dict(FULL, MITER_EXP_EBCAT="full,pool")
    a = fit(**kv)
    assert not np.array_equal(a, fit(**FULL))
    assert np.array_equal(a, fit(n_jobs=4, **kv))
    kv1 = dict(FULL, MITER_EXP_EBCAT="1,pool")
    assert np.array_equal(fit(**kv1), fit(n_jobs=4, **kv1))


@pytest.mark.parametrize(
    ("key", "val"),
    [
        ("MITER_EXP_EBLEAF", "yes"),
        ("MITER_EXP_EBCAT", "full,poll"),
        ("MITER_EXP_EBCAT", "full,unbiased"),
        ("MITER_EXP_EBCAT", "full,total"),
        ("MITER_EXP_EBCAT", "full,shared"),
    ],
)
def test_bad_values_raise(key: str, val: str) -> None:
    X, y = data(300)
    with env(**{key: val}), pytest.raises(ValueError):
        MiterRegressor(n_estimators=3).fit(X, y)
