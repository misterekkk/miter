"""Metamorphic relations that hold exactly (2026-12-05 audit, notes/audit_2026-12-05/META.md).

Same seed, thread count, an added constant or all-NaN column, unit weights, string labels, y
scaled by 2, f32 / f64 / DataFrame / row-by-row prediction, and an affine map of a feature must
give bitwise-identical predictions, for binary, 3- and 5-class and regression, with and without
oblique splits, on numeric, NaN and categorical data. Seed 0 runs in CI (about 15 s); seed 1 is
marked slow. Relations that do not hold exactly (row order with honest splits or CTRs, monotone
non-affine maps, weight scaling) are printed by ``python _metamorphic.py``, not asserted.
"""

from __future__ import annotations

import warnings

import _metamorphic as M
import numpy as np
import pytest

EXACT = [
    "same_seed",
    "threads_1_4_8",
    "const_col_last",
    "const_col_first",
    "nan_col",
    "weights_ones",
    "str_labels",
    "y_scale_2",
    "predict_dtype_layout",
    "fit_df_vs_np",
    "fit_f32_vs_f64",
    "rowwise_vs_batch",
    "mono_affine",
]


def _cases():
    for seed in (0, 1):
        marks = [pytest.mark.slow] if seed else []
        for rel in EXACT:
            yield pytest.param(rel, seed, id=f"{rel}-s{seed}", marks=marks)


@pytest.mark.parametrize(("relation", "seed"), list(_cases()))
def test_relation_holds_exactly(relation: str, seed: int) -> None:
    fn = M.RELATIONS[relation]
    failures = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for task in M.TASKS:
            for cname, cfg in M.CONFIGS.items():
                for kind in ("num", "nan", "cat"):
                    X, y = M.make_data(task, 1000 * seed + 17, kind=kind)
                    d = fn(task, X, y, cfg, np.random.default_rng(seed + 99))
                    if d is not None and d != 0.0:
                        failures.append(f"{task} {cname} {kind}: max diff {d:.3g}")
    assert not failures, "; ".join(failures)
