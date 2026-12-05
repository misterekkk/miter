"""CTR permutations in multiclass fits (audit 2026-12-05, CTR#2).

The permutation used to be tree_index % ctr_n_permutations with tree_index = t*K (+k): shared rounds
with K a multiple of 4 always used permutation 0 (ctr_n_permutations=4 acted as 1), and per-class
trees used permutation k for class k for the whole fit. Now the permutation follows the round:
per-class trees of round t use t % P, shared rounds (t // K) % P (the CTR target cycles over the
classes every round, so each class meets every permutation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from miter import MiterClassifier


def _data(K: int, n: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 60, n)
    eff = rng.normal(size=60)
    X = pd.DataFrame({"c": pd.Categorical(c.astype(str)), "x": rng.normal(size=n)})
    z = eff[c] + 0.5 * X["x"].to_numpy() + rng.normal(size=n)
    y = np.digitize(z, np.quantile(z, np.linspace(0, 1, K + 1)[1:-1]))
    return X, y


def _proba(X, y, mode, perms, rounds):
    m = MiterClassifier(n_estimators=rounds, early_stopping_rounds=None, n_jobs=1, multiclass_trees=mode,
                        ctr_n_permutations=perms, random_state=0).fit(X, y)
    return m.predict_proba(X)


@pytest.mark.parametrize("K", [4, 8])
def test_shared_rounds_use_every_permutation(K):
    X, y = _data(K)
    # rounds 0..K-1 use permutation 0, so K rounds equal the one-permutation model ...
    np.testing.assert_array_equal(_proba(X, y, "shared", 4, K), _proba(X, y, "shared", 1, K))
    # ... and later rounds use the others (before the fix: identical at any length when K % 4 == 0)
    assert not np.array_equal(_proba(X, y, "shared", 4, 3 * K), _proba(X, y, "shared", 1, 3 * K))


@pytest.mark.parametrize("K", [3, 4])
def test_per_class_trees_of_one_round_share_its_permutation(K):
    X, y = _data(K)
    # one round: every class uses permutation 0 (before the fix class k used permutation k)
    np.testing.assert_array_equal(_proba(X, y, "per_class", 4, 1), _proba(X, y, "per_class", 1, 1))
    assert not np.array_equal(_proba(X, y, "per_class", 4, 6), _proba(X, y, "per_class", 1, 6))
