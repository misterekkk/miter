"""E24 development benchmark on E12's 24 non-near-zero multiclass datasets (seen data).

Protocol: E9/E12/E20 (5 folds, early stopping patience 50 on validation split, n_jobs=1).
Each fit runs in its own subprocess with MITER_EXP_E24 set for its arm and enforced on entry.

    python benchmarks/bench_exp_e24_dev.py run --arms BASE SH_EX SH_EXU SH_RP --shard 0 --nshards 4
    python benchmarks/bench_exp_e24_dev.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E24_DEV_RAW", HERE / "results" / "raw" / "exp_e24_dev"))

ARMS: dict[str, str] = {"BASE": "", "SH_EX": "SH_EX", "SH_EXU": "SH_EXU", "SH_RP": "SH_RP"}
NEAR_ZERO = 0.01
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
]

# All 24 non-near-zero multiclass datasets from E12 (dev + conf + heldout, omitting shuttle).
E12_DATASETS: list[tuple[str, int]] = [
    ("balance-scale", 11),
    ("mfeat-factors", 12),
    ("pendigits", 32),
    ("satimage", 182),
    ("steel-plates-fault", 40982),
    ("wall-robot-navigation", 1497),
    ("letter", 6),
    ("optdigits", 28),
    ("vehicle", 54),
    ("yeast", 181),
    ("analcatdata_authorship", 458),
    ("semeion", 1501),
    ("wine-quality-white", 40498),
    ("texture", 40499),
    ("volkert", 41166),
    ("jannis", 41168),
    ("analcatdata_dmft", 469),
    ("vowel", 307),
    ("eucalyptus", 188),
    ("car", 40975),
    ("dna", 40670),
    ("segment", 40984),
    ("first-order-theorem-proving", 1475),
    ("GesturePhaseSegmentationProcessed", 4538),
]


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def cmd_fit(name: str, did: int, fold: int, arm: str) -> None:
    expected = ARMS[arm]
    actual = os.environ.get("MITER_EXP_E24", "")
    if actual != expected:
        raise RuntimeError(f"Expected MITER_EXP_E24={expected!r}, got {actual!r}")

    import miter

    X, y, cat_cols, _, _ = load_dataset("mc", did)
    a, b, te = _split_cv("mc", X, y)[fold]
    t0 = time.perf_counter()
    m = miter.MiterClassifier(n_jobs=1, random_state=fold).fit(
        X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])]
    )
    pred = m.predict_proba(X.iloc[te])
    secs = time.perf_counter() - t0
    met, auc = eval_metrics("mc", y[te], pred)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with _csv(arm, name, fold).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerow(
            {
                "kind": "mc",
                "dataset": name,
                "n_eval": len(X),
                "n_train": len(a),
                "p_num": X.shape[1] - len(cat_cols),
                "p_cat": len(cat_cols),
                "fold": fold,
                "arm": arm,
                "metric": f"{met:.12g}",
                "auc": f"{auc:.12g}",
                "trees": int(m.best_iteration_),
                "secs": f"{secs:.6f}",
            }
        )


def cmd_run(arms: list[str], shard: int, nshards: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(name, did, fold) for (name, did) in E12_DATASETS for fold in range(5)]
    for i, (name, did, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        for arm in arms:
            if _csv(arm, name, fold).exists():
                continue
            env = {k: v for k, v in os.environ.items() if k != "MITER_EXP_E24"}
            if ARMS[arm]:
                env["MITER_EXP_E24"] = ARMS[arm]
            r = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "fit",
                    "--name",
                    name,
                    "--did",
                    str(did),
                    "--fold",
                    str(fold),
                    "--arm",
                    arm,
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                print(f"FAIL {name} f{fold} {arm}: {r.stderr.strip().splitlines()[-1:]}", flush=True)
        print(f"DONE {name} f{fold}", flush=True)


def _compare(df: pd.DataFrame, arm: str, base: str = "BASE") -> None:
    sub = df[df.arm.isin([arm, base])]
    ok = sub.groupby(["dataset", "fold"]).arm.nunique() == 2
    sub = sub.set_index(["dataset", "fold"]).loc[ok[ok].index].reset_index()
    if sub.empty:
        print(f"{arm} vs {base}: no paired results")
        return
    per_fold = sub.pivot_table(index=["dataset", "fold"], columns="arm", values="metric")
    g = sub.groupby(["dataset", "arm"]).agg(err=("metric", "mean"), secs=("secs", "sum"))
    m, s = g.err.unstack("arm"), g.secs.unstack("arm")
    rel = 100.0 * (m[arm] - m[base]) / m[base]
    changed = [
        d for d in rel.index if not np.allclose(per_fold.loc[d][arm], per_fold.loc[d][base], rtol=0, atol=0)
    ]
    near = [d for d in changed if max(m.loc[d, arm], m.loc[d, base]) < NEAR_ZERO]
    decide = [d for d in changed if d not in near]
    r = rel[decide]
    pb = float(wilcoxon(r, alternative="less").pvalue) if len(r) > 1 and (r != 0).any() else float("nan")
    pw = float(wilcoxon(r, alternative="greater").pvalue) if len(r) > 1 and (r != 0).any() else float("nan")
    tr = s[arm] / s[base]
    t_tot = float(s[arm].sum() / s[base].sum())
    print(f"\n{arm} vs {base}: {len(rel)} datasets, {len(changed)} changed, near zero {near}")
    if len(r):
        print(
            f"  set ({len(r)}): wins {int((r < 0).sum())}, losses {int((r > 0).sum())}; "
            f"median {float(r.median()):+.3f}%, mean {float(r.mean()):+.3f}%, worst {float(r.max()):+.2f}%; "
            f"p_better {pb:.4f}, p_worse {pw:.4f}; total time {t_tot:.3f}x"
        )
    print(f"  {'dataset':36s} {base:>10s} {arm:>10s} {'rel':>8s} folds time")
    for d in rel.sort_values().index:
        fb = int((per_fold.loc[d][arm] < per_fold.loc[d][base]).sum())
        tag = " (near zero)" if d in near else ("" if d in changed else " (unchanged)")
        print(
            f"  {d[:36]:36s} {m.loc[d, base]:10.5f} {m.loc[d, arm]:10.5f} {rel[d]:+7.2f}% "
            f"{fb}/{len(per_fold.loc[d])} {tr[d]:.2f}x{tag}"
        )


def cmd_summarize() -> None:
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    print("E24 dev (24 E12 multiclass datasets, seen); log-loss (negative = better)")
    for arm in ("SH_EX", "SH_EXU", "SH_RP"):
        if (df.arm == arm).any():
            _compare(df, arm, "BASE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--arms", nargs="+", required=True, choices=list(ARMS))
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    f = sp.add_parser("fit")
    f.add_argument("--name", required=True)
    f.add_argument("--did", type=int, required=True)
    f.add_argument("--fold", type=int, required=True)
    f.add_argument("--arm", required=True, choices=list(ARMS))
    sp.add_parser("summarize")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.arms, a.shard, a.nshards)
    elif a.cmd == "fit":
        cmd_fit(a.name, a.did, a.fold, a.arm)
    else:
        cmd_summarize()
