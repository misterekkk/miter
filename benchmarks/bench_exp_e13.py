"""E13 development run: every candidate configuration on every OpenML dataset seen so far outside
TabArena, plus each dataset's meta-features, for learning a small data-dependent rule
(notes/E13_PLAN.md). Exploratory: the rule learnt from this run is pre-registered and confirmed on
fresh data afterwards.

Protocol of E8 (5 folds, early stopping 50 on a validation split, one thread, at most 25,000 rows).
A candidate that does not apply to a dataset (multiclass options on regression, CTR options without
categorical features) is not run; the analysis treats it as the default there.

Usage (from the repo root, build of branch exp/e13):
    .venv/bin/python benchmarks/bench_exp_e13.py run --shard 0 --nshards 6
    .venv/bin/python benchmarks/bench_exp_e13.py status
"""

from __future__ import annotations

import argparse
import os
import csv
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_exp_e7 as e7  # noqa: E402
import bench_exp_e8 as e8  # noqa: E402
import bench_exp_e9 as e9  # noqa: E402
import bench_exp_external_holdout as ext  # noqa: E402
from bench_exp_e8 import FIELDS  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402
from bench_exp_speedups import _fit  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E13_RAW", HERE / "results" / "raw" / "exp_e13"))


def _pool() -> list[tuple[str, str, int]]:
    seen: dict[int, tuple[str, str, int]] = {}
    sources = [*e8.SETS.values(), e9.CONF, e7.DEV, e7.CONTROL, ext.SUITE_A_DATASETS, ext.SUITE_B_DATASETS]
    for src in sources:
        for kind, name, did in (tuple(d[:3]) for d in src):
            seen.setdefault(int(did), (kind, name, int(did)))
    return sorted(seen.values(), key=lambda d: d[2])


POOL = _pool()

CTR_ALL = {"ctr_min_cardinality": 0, "max_cat_to_onehot": 2}
CPLX2_ALL = {"max_ctr_complexity": 2, **CTR_ALL}

# Candidate -> (kind, training rows, number of categorical features) -> params, or None if the
# candidate does not apply. Frozen before the run.
Arm = Callable[[str, int, int], "dict[str, Any] | None"]
ARMS: dict[str, Arm] = {
    "D0": lambda kind, n, pc: {},
    "D4": lambda kind, n, pc: {"max_depth": 4},  # E8 H1 (the rule learns the row threshold)
    "MSH01": lambda kind, n, pc: {"min_sum_hessian_in_leaf": 0.1} if kind != "reg" else None,  # E8 H3
    "NEWTON3": lambda kind, n, pc: {"leaf_newton_steps": 3} if kind == "clf" else None,  # E9
    "CTR_ALL": lambda kind, n, pc: dict(CTR_ALL) if pc else None,  # diagnosis
    "CPLX2": lambda kind, n, pc: {"max_ctr_complexity": 2} if pc else None,
    "CPLX2_ALL": lambda kind, n, pc: dict(CPLX2_ALL) if pc else None,
    "D4_CPLX2_ALL": lambda kind, n, pc: {"max_depth": 4, **CPLX2_ALL} if pc else None,
    # E14 (build exp/e14): CatBoost-style numeric x categorical combinations, added after the
    # diagnosis (in_vehicle_coupon -4.2%, anneal -33%, Amazon -18% vs default).
    "CPLX3_ALL_TREE": lambda kind, n, pc: (
        {"max_ctr_complexity": 3, "ctr_num_tree_base": True, **CTR_ALL} if pc else None
    ),
    "SH": lambda kind, n, pc: {"multiclass_shared_tree": 1} if kind == "mc" else None,  # E12
    "RESID": lambda kind, n, pc: {"multiclass_residual_hessian": True} if kind == "mc" else None,  # E11
    "SH_RESID": lambda kind, n, pc: (
        {"multiclass_shared_tree": 1, "multiclass_residual_hessian": True} if kind == "mc" else None
    ),
    "SH_RESID_CPLX2_ALL": lambda kind, n, pc: (
        {"multiclass_shared_tree": 1, "multiclass_residual_hessian": True, **CPLX2_ALL}
        if kind == "mc" and pc
        else None
    ),
}

META_FIELDS = [
    "dataset", "kind", "did", "n_rows", "n_train", "p_num", "p_cat", "max_card", "median_card",
    "n_cat_le16", "n_classes", "minority", "missing",
]


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def _write_meta(kind: str, name: str, did: int, X: Any, y: np.ndarray, cat_cols: list, n_train: int) -> None:
    path = RAW_DIR / "meta" / f"{name}.csv"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = [int(X[c].nunique(dropna=True)) for c in cat_cols]
    if kind == "reg":
        n_classes, minority = 0, float("nan")
    else:
        _, counts = np.unique(y, return_counts=True)
        n_classes, minority = len(counts), float(counts.min() / counts.sum())
    row = {
        "dataset": name, "kind": kind, "did": did, "n_rows": len(X), "n_train": n_train,
        "p_num": X.shape[1] - len(cat_cols), "p_cat": len(cat_cols),
        "max_card": max(cards, default=0), "median_card": float(np.median(cards)) if cards else 0.0,
        "n_cat_le16": sum(k <= 16 for k in cards), "n_classes": n_classes, "minority": minority,
        "missing": float(X.isna().to_numpy().mean()),
    }
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerow(row)


def cmd_run(shard: int, nshards: int, arms: list[str]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(kind, name, did, fold) for (kind, name, did) in POOL for fold in range(5)]
    for i, (kind, name, did, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        todo = sorted((a for a in arms if not _csv(a, name, fold).exists()), key=lambda a: a != "D0")
        if not todo:
            continue
        try:
            X, y, cat_cols, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:  # reported and left out
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        if fold == 0:
            _write_meta(kind, name, did, X, y, cat_cols, len(a))
        ran = []
        for arm in todo:
            params = ARMS[arm](kind, len(a), len(cat_cols))
            if params is None:
                continue
            try:
                pred, trees, secs = _fit(kind, params, X.iloc[a], y[a], X.iloc[b], y[b], X.iloc[te], fold)
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(f"FAIL fit {name} f{fold} {arm}: {type(e).__name__}: {e}", flush=True)
                continue
            with _csv(arm, name, fold).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerow({"kind": kind, "dataset": name, "n_eval": len(X), "n_train": len(a),
                            "p_num": X.shape[1] - len(cat_cols), "p_cat": len(cat_cols), "fold": fold,
                            "arm": arm, "metric": f"{met:.12g}", "auc": f"{auc:.12g}", "trees": trees,
                            "secs": f"{secs:.6f}"})
            ran.append(arm)
        print(f"DONE {name} f{fold} {ran}", flush=True)


def cmd_status() -> None:
    files = list(RAW_DIR.glob("*.csv"))
    print(f"{len(POOL)} datasets; {len(files)} result files; "
          f"{len(list((RAW_DIR / 'meta').glob('*.csv')))} with meta-features")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--arms", nargs="+", default=list(ARMS))
    sp.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.shard, a.nshards, a.arms)
    else:
        cmd_status()
