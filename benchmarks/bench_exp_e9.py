"""E9: native CTR above a cardinality threshold by default (results/exp_e9_ctr_prereg.md).

Same protocol as bench_exp_e8.py (5 folds, early stopping 50 on a validation split, one thread, at
most 25,000 rows), on the 15 datasets chosen by select_e9_set.py. The summary applies the rules of
the pre-registration: decisions over the datasets the candidate changes, without those whose error
is near zero in both arms; per-fold sign consistency and absolute differences reported; time per
tree and in total.

Usage:
    .venv/bin/python benchmarks/bench_exp_e9.py run --arms D0 CTR_K16 --shard 0 --nshards 3
    .venv/bin/python benchmarks/bench_exp_e9.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_e8 import FIELDS, _rule_metric  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402
from bench_exp_speedups import _fit  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E9_RAW", HERE / "results" / "raw" / "exp_e9"))

# Chosen by select_e9_set.py (rules in the pre-registration), sorted by did.
CONF: list[tuple[str, str, int]] = [
    ("mc", "ipums_la_99-small", 378),
    ("clf", "profb", 470),
    ("reg", "arsenic-male-bladder", 482),
    ("reg", "kdd_el_nino-small", 563),
    ("reg", "water-treatment", 565),
    ("reg", "meta", 566),
    ("clf", "ada_prior", 1037),
    ("clf", "KDDCup09_upselling", 1114),
    ("clf", "airlines", 1169),
    ("clf", "Agrawal1", 1235),
    ("reg", "Kaggle_bike_sharing_demand_challange", 1414),
    ("reg", "LoanDefaultPrediction", 6331),
    ("mc", "Traffic_violations", 42132),
    ("reg", "la_crimes", 42160),
    ("clf", "porto-seguro", 42206),
]

ARMS: dict[str, dict[str, Any]] = {
    "D0": {},
    "CTR_K16": {
        "max_ctr_complexity": 1,
        "ctr_n_permutations": 4,
        "ctr_min_cardinality": 16,
    },  # E8's arm
}

# Error below which a dataset is "near zero" (relative changes there are a few rows).
NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def cmd_run(arms: list[str], shard: int, nshards: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(kind, name, did, fold) for (kind, name, did) in CONF for fold in range(5)]
    for i, (kind, name, did, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        todo = [a for a in arms if not _csv(a, name, fold).exists()]
        if not todo:
            continue
        try:
            X, y, cat_cols, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:  # reported and left out (pre-registration)
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        for arm in todo:
            try:
                pred, trees, secs = _fit(
                    kind, ARMS[arm], X.iloc[a], y[a], X.iloc[b], y[b], X.iloc[te], fold
                )
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(
                    f"FAIL fit {name} f{fold} {arm}: {type(e).__name__}: {e}",
                    flush=True,
                )
                continue
            with _csv(arm, name, fold).open("w", newline="") as f:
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
                    }
                )
        print(f"DONE {name} f{fold} {todo}", flush=True)


def cmd_summarize(arm: str = "CTR_K16", base: str = "D0", raw_dir: Path = RAW_DIR, label: str = "E9") -> None:
    df = pd.concat([pd.read_csv(p) for p in raw_dir.glob("*.csv")], ignore_index=True)
    df["err"] = _rule_metric(df)
    sub = df[df.arm.isin([arm, base])]
    ok = sub.groupby(["dataset", "fold"]).arm.nunique() == 2
    sub = sub.set_index(["dataset", "fold"]).loc[ok[ok].index].reset_index()
    per_fold = sub.pivot_table(index=["dataset", "fold"], columns="arm", values="err")
    kinds = sub.groupby("dataset").kind.first()
    g = sub.groupby(["dataset", "arm"]).agg(
        err=("err", "mean"), secs=("secs", "sum"), trees=("trees", "sum")
    )
    m, s, t = g.err.unstack("arm"), g.secs.unstack("arm"), g.trees.unstack("arm")
    rel = 100.0 * (m[arm] - m[base]) / m[base]
    changed = rel[(m[arm] != m[base])].index
    near = [
        d for d in changed if max(m.loc[d, arm], m.loc[d, base]) < NEAR_ZERO[kinds[d]]
    ]
    decide = [d for d in changed if d not in near]
    r = rel[decide]
    p = float(wilcoxon(r, alternative="less").pvalue) if len(r) > 1 else float("nan")
    per_tree = (s[arm].sum() / t[arm].sum()) / (s[base].sum() / t[base].sum())
    total = s[arm].sum() / s[base].sum()
    print(
        f"E9 {arm} vs {base}: {len(rel)} datasets, {len(changed)} changed, {len(near)} near zero {near}"
    )
    print(
        f"  decision set ({len(r)}): wins {int((r < 0).sum())}, losses {int((r > 0).sum())}; "
        f"median {r.median():+.3f}%, worst {r.max():+.2f}%; one-sided Wilcoxon p {p:.4f}"
    )
    print(f"  time per tree {per_tree:.2f}x, total {total:.2f}x")
    print(
        f"  {'dataset':38s} {'kind':4s} {'base':>9s} {'arm':>9s} {'rel':>8s} {'abs':>10s} folds-better"
    )
    for d in rel.sort_values().index:
        fb = int((per_fold.loc[d][arm] < per_fold.loc[d][base]).sum())
        nf = len(per_fold.loc[d])
        tag = " (near zero)" if d in near else ("" if d in changed else " (unchanged)")
        print(
            f"  {d:38s} {kinds[d]:4s} {m.loc[d, base]:9.5f} {m.loc[d, arm]:9.5f} {rel[d]:+7.2f}% "
            f"{m.loc[d, arm] - m.loc[d, base]:+10.5f} {fb}/{nf}{tag}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    sp.add_parser("summarize")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.arms, a.shard, a.nshards)
    else:
        cmd_summarize()
