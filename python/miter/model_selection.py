"""Validation splits that respect grouped / temporal structure (for ``eval_set``)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from miter import _structure

__all__ = ["structured_holdout"]


def structured_holdout(
    X: Any = None,
    *,
    groups: Any = None,
    time: Any = None,
    frac: float = 0.2,
    gap: int = 0,
    random_state: int = 0,
    n_rows: int | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Split rows into training and validation indices that mimic the prediction situation.

    miter never creates a validation split by itself: ``fit(groups=..., time=...)`` uses only the
    ``eval_set`` you pass. This helper makes one.

    - ``groups`` only: whole groups go to validation (a random set of groups holding about
      ``frac`` of the rows), so validation rows come from groups the model has not seen.
    - ``time`` only: the latest time stamps holding at least ``frac`` of the rows (a time stamp is
      never split); ``gap`` more time stamps right before them are left out of both sides
      (an embargo against overlap of labels, as in walk-forward evaluation).
    - both: the time split, and training rows of any group present in validation are left out
      (validation = later rows of new groups).

    Parameters
    ----------
    X : DataFrame, array-like, or None
        Only needed when ``groups`` / ``time`` are column names; otherwise ``n_rows`` or the length
        of ``groups`` / ``time`` gives the number of rows.
    groups, time : array-like or column name, optional
        The same values you pass to ``fit``. At least one is required.
    frac : float in (0, 1)
        Target share of rows in validation.
    gap : int
        ``time`` only: number of distinct time stamps between training and validation left out.
    random_state : int
        Seed of the group draw.

    Returns
    -------
    (train_idx, val_idx) : two sorted int64 arrays of row positions.

    Examples
    --------
    >>> tr, va = structured_holdout(groups=g, frac=0.2)  # doctest: +SKIP
    >>> est.fit(X.iloc[tr], y[tr], groups=g[tr], eval_set=[(X.iloc[va], y[va])])  # doctest: +SKIP
    """
    if groups is None and time is None:
        raise ValueError("structured_holdout needs groups= and/or time=")
    if not (0.0 < float(frac) < 1.0):
        raise ValueError("frac must be in (0, 1)")
    if int(gap) < 0:
        raise ValueError("gap must be >= 0")
    if n_rows is None:
        if X is not None:
            n_rows = int(np.shape(X)[0])
        else:
            ref = groups if groups is not None else time
            n_rows = int(np.shape(np.asarray(ref))[0])
    struct = _structure.resolve(X, groups, time, n_rows)
    n = n_rows
    target = float(frac) * n
    val = np.zeros(n, dtype=bool)
    drop = np.zeros(n, dtype=bool)
    if struct["time_rank"] is not None:
        rank = struct["time_rank"].astype(np.int64)
        n_t = int(rank.max()) + 1
        per_t = np.bincount(rank, minlength=n_t)
        cum = np.cumsum(per_t[::-1])
        k = int(np.searchsorted(cum, target) + 1)  # latest k time stamps hold >= frac of rows
        k = min(max(k, 1), n_t - 1) if n_t >= 2 else 1
        first_val = n_t - k
        val = rank >= first_val
        if gap > 0:
            drop = (rank >= first_val - int(gap)) & ~val
        if struct["group_ids"] is not None:
            ids = struct["group_ids"]
            in_val = np.zeros(struct["n_groups"], dtype=bool)
            in_val[ids[val]] = True
            drop |= (~val) & in_val[ids]
    else:
        ids = struct["group_ids"]
        k = struct["n_groups"]
        if k < 2:
            raise ValueError("groups: at least two groups are needed for a group holdout")
        cnt = np.bincount(ids, minlength=k)
        rng = np.random.default_rng(random_state)
        order = rng.permutation(k)
        cum = np.cumsum(cnt[order])
        n_val_groups = int(np.searchsorted(cum, target) + 1)
        n_val_groups = min(max(n_val_groups, 1), k - 1)
        chosen = np.zeros(k, dtype=bool)
        chosen[order[:n_val_groups]] = True
        val = chosen[ids]
    train = ~val & ~drop
    if not train.any() or not val.any():
        raise ValueError("structured_holdout: the split leaves no training or no validation rows")
    return np.flatnonzero(train).astype(np.int64), np.flatnonzero(val).astype(np.int64)
