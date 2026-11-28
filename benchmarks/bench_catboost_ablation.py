"""Which of CatBoost's defaults matter? Each arm switches one of them off, on the E8 sets and folds.

Before porting a CatBoost technique to miter, measure what it is worth inside CatBoost: if CatBoost
without it is as good, porting it is not worth the work. Same protocol as bench_exp_e8.py (5 folds,
early stopping 50 on the validation split, one thread, at most 25,000 rows); learning rate 0.05 as
miter's (CatBoost's automatic rate assumes a fixed 1000 trees, notes/LIBRARY_REVIEW.md), at most
5000 trees. Errors use the same metric, so they compare with miter's D0 on the same folds.

Usage:
    python benchmarks/bench_catboost_ablation.py run --set dev --arms CB CB_ORDERED --shard 0 --nshards 3
    python benchmarks/bench_catboost_ablation.py summarize --set dev
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_e8 import RAW_DIR as E8_RAW  # noqa: E402
from bench_exp_e8 import SETS, _rule_metric  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

RAW_DIR = HERE / "results" / "raw" / "catboost_ablation"
FIELDS = [
    "kind",
    "dataset",
    "n_eval",
    "n_train",
    "p_num",
    "p_cat",
    "fold",
    "arm",
    "metric",
    "auc",
    "trees",
    "secs",
    "boosting_type",
]

# One default switched off per arm (CB_ORDERED switches one on); "CB" keeps the defaults.
ARMS: dict[str, dict[str, Any]] = {
    "CB": {},
    "CB_ORDERED": {
        "boosting_type": "Ordered"
    },  # not the default in 1.2.10 even on small data (checked)
    "CB_NORS": {"random_strength": 0.0},  # no noise in split scores
    "CB_NOBOOT": {
        "bootstrap_type": "No"
    },  # no MVS (binary, regression) / Bayesian (multiclass)
    "CB_NEWTON1": {
        "leaf_estimation_iterations": 1
    },  # 10 Newton steps per leaf for Logloss
    "CB_BFA": {"boost_from_average": True},  # Logloss starts at 0 by default
    "CB_NOCTR": {"one_hot_max_size": 255},  # categoricals one-hot instead of CTRs
}


def _csv(set_name: str, arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / set_name / f"{arm}_{name}_f{fold}.csv"


def _cats(X: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    return X


def _fit(
    kind: str, arm: dict[str, Any], X_tr, y_tr, X_val, y_val, X_te, cat_cols, seed: int
):
    from catboost import CatBoostClassifier, CatBoostRegressor

    params = {
        "iterations": 5000,
        "learning_rate": 0.05,
        "od_type": "Iter",
        "od_wait": 50,
        "use_best_model": True,
        "thread_count": 1,
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
        **arm,
    }
    if kind == "mc":
        params["loss_function"] = "MultiClass"
    cls = CatBoostRegressor if kind == "reg" else CatBoostClassifier
    t0 = time.perf_counter()
    m = cls(**params, cat_features=cat_cols or None)
    m.fit(X_tr, y_tr, eval_set=(X_val, y_val))
    if kind == "reg":
        pred = m.predict(X_te)
    elif kind == "clf":
        pred = m.predict_proba(X_te)[:, 1]
    else:
        pred = m.predict_proba(X_te)
    return (
        pred,
        int(m.get_best_iteration() or 0) + 1,
        time.perf_counter() - t0,
        m.get_all_params()["boosting_type"],
    )


def cmd_run(set_name: str, arms: list[str], shard: int, nshards: int) -> None:
    (RAW_DIR / set_name).mkdir(parents=True, exist_ok=True)
    jobs = [
        (kind, name, did, fold)
        for (kind, name, did) in SETS[set_name]
        for fold in range(5)
    ]
    for i, (kind, name, did, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        todo = [a for a in arms if not _csv(set_name, a, name, fold).exists()]
        if not todo:
            continue
        try:
            X, y, cat_cols, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:  # the same datasets fail as in E8
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        Xc = _cats(X, list(cat_cols))
        for arm in todo:
            try:
                pred, trees, secs, bt = _fit(
                    kind,
                    ARMS[arm],
                    Xc.iloc[a],
                    y[a],
                    Xc.iloc[b],
                    y[b],
                    Xc.iloc[te],
                    list(cat_cols),
                    fold,
                )
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(
                    f"FAIL fit {name} f{fold} {arm}: {type(e).__name__}: {e}",
                    flush=True,
                )
                continue
            with _csv(set_name, arm, name, fold).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerow(
                    {
                        "kind": kind,
                        "dataset": name,
                        "n_eval": len(X),
                        "n_train": len(a),
                        "p_num": X.shape[1] - len(cat_cols),
                        "p_cat": len(cat_cols),
                        "fold": fold,
                        "arm": arm,
                        "metric": f"{met:.12g}",
                        "auc": f"{auc:.12g}",
                        "trees": trees,
                        "secs": f"{secs:.6f}",
                        "boosting_type": bt,
                    }
                )
        print(f"DONE {name} f{fold} {todo}", flush=True)


def _errors(root: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in root.glob("*.csv")], ignore_index=True)
    df["err"] = _rule_metric(df)
    return df


def cmd_summarize(set_name: str) -> None:
    cb = _errors(RAW_DIR / set_name)
    mi = _errors(E8_RAW / set_name)
    mi = mi[mi.arm == "D0"].assign(arm="MITER")
    df = pd.concat([cb, mi], ignore_index=True)
    print(
        f"{set_name}: error as TabArena (1 - AUC binary, log-loss multiclass, RMSE / std regression); "
        "relative to the arm in brackets, negative = better"
    )

    def compare(arm: str, base: str) -> None:
        sub = df[df.arm.isin([arm, base])]
        ok = sub.groupby(["dataset", "fold"]).arm.nunique() == 2
        sub = sub.set_index(["dataset", "fold"]).loc[ok[ok].index].reset_index()
        g = sub.groupby(["dataset", "arm"]).agg(
            err=("err", "mean"), secs=("secs", "sum"), n=("n_train", "first")
        )
        m = g.err.unstack("arm")
        s = g.secs.unstack("arm")
        rel = (
            (100.0 * (m[arm] - m[base]) / m[base])
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        nz = rel[rel != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) > 1 else float("nan")
        small = rel[g.n.groupby("dataset").first().reindex(rel.index) < 4000]
        print(
            f"  {arm:11s} [{base}] n={len(rel)} wins {int((rel < 0).sum())}, losses {int((rel > 0).sum())}; "
            f"median {rel.median():+.2f}%, mean {rel.mean():+.2f}%, worst {rel.max():+.2f}%, best {rel.min():+.2f}%; "
            f"two-sided p {p:.3f}; n<4000: median {small.median():+.2f}% ({len(small)}); "
            f"time {s[arm].sum() / s[base].sum():.2f}x"
        )

    compare("CB", "MITER")
    for arm in ARMS:
        if arm != "CB" and (df.arm == arm).any():
            compare(arm, "CB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--set", choices=list(SETS), required=True)
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    sm = sp.add_parser("summarize")
    sm.add_argument("--set", choices=list(SETS), required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.set, a.arms, a.shard, a.nshards)
    else:
        cmd_summarize(a.set)
