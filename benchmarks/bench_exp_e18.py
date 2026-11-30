"""E18: CTR feature combinations by default (results/exp_e18_ctr_combos_prereg.md).

E9's protocol (5 folds, early stopping on a validation split, one thread, at most 25,000 rows) on
the 6 datasets chosen by select_e18_set.py. Arm BAG_FIX needs MITER_EXP_CTR_BAG_PERM=1 in the
environment and every other arm needs it unset: the runner refuses a mismatch.

    python benchmarks/bench_exp_e18.py run --arms K1 K2P4 K2P4G BAG --shard 0 --nshards 3
    MITER_EXP_CTR_BAG_PERM=1 python benchmarks/bench_exp_e18.py run --arms BAG_FIX
    python benchmarks/bench_exp_e18.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E18_RAW", HERE / "results" / "raw" / "exp_e18"))

# Chosen by select_e18_set.py (rules in the pre-registration), in its order.
CONF: list[tuple[str, str, int]] = [
    ("clf", "Dota2-Games-Results-Data-Set", 45563),
    ("reg", "fliarbi-layoffs-2019-2026", 47345),
    ("reg", "pbcseq", 516),
    ("reg", "hcdr", 45071),
    ("reg", "delays_zurich_transport", 42495),
    ("reg", "essex-house-prices-2025", 47248),
]

GATE_ROWS = 1000  # K2P4G: below this many training rows, the current default (K1)
K2P4 = {"max_ctr_complexity": 2, "ctr_max_combo_partners": 4}

Arm = Callable[[int], dict[str, Any]]
ARMS: dict[str, Arm] = {
    "K1": lambda n: {},  # current default
    "K2P4": lambda n: dict(K2P4),
    "K2P4G": lambda n: dict(K2P4) if n >= GATE_ROWS else {},
    "BAG": lambda n: {**(K2P4 if n >= GATE_ROWS else {}), "bagging_fraction": 0.7},
    "BAG_FIX": lambda n: {**(K2P4 if n >= GATE_ROWS else {}), "bagging_fraction": 0.7},
}
NEEDS_SWITCH = {"BAG_FIX"}
NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}
FIELDS = ["kind", "dataset", "n_eval", "n_train", "p_num", "p_cat", "fold", "arm", "metric", "auc",
          "err", "trees", "secs", "n_proj2"]


def _err(kind: str, met: float, auc: float) -> float:
    """TabArena's error: 1 - AUC for binary tasks, otherwise log-loss / RMSE over std."""
    return 1.0 - auc if kind == "clf" else met


def _fit(kind: str, cfg: dict[str, Any], Xa, ya, Xb, yb, Xt, seed: int):
    import json

    import miter
    from miter import _core

    t0 = time.perf_counter()
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    m = cls(n_jobs=1, random_state=seed, **cfg).fit(Xa, ya, eval_set=[(Xb, yb)])
    if kind == "reg":
        pred = m.predict(Xt)
    elif kind == "clf":
        pred = m.predict_proba(Xt)[:, 1]
    else:
        pred = m.predict_proba(Xt)
    secs = time.perf_counter() - t0
    projs = json.loads(_core.model_to_json(m._model)).get("ctr_projections", [])
    return pred, int(m.best_iteration_), secs, sum(len(p) == 2 for p in projs)


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def cmd_run(arms: list[str], shard: int, nshards: int) -> None:
    switch = os.environ.get("MITER_EXP_CTR_BAG_PERM", "") == "1"
    for a in arms:
        if (a in NEEDS_SWITCH) != switch:
            raise SystemExit(f"arm {a} needs MITER_EXP_CTR_BAG_PERM={'1' if a in NEEDS_SWITCH else 'unset'}")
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
                cfg = ARMS[arm](len(a))
                pred, trees, secs, n2 = _fit(kind, cfg, X.iloc[a], y[a], X.iloc[b], y[b], X.iloc[te], fold)
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(f"FAIL fit {name} f{fold} {arm}: {type(e).__name__}: {e}", flush=True)
                continue
            with _csv(arm, name, fold).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerow({"kind": kind, "dataset": name, "n_eval": len(X), "n_train": len(a),
                            "p_num": X.shape[1] - len(cat_cols), "p_cat": len(cat_cols), "fold": fold,
                            "arm": arm, "metric": f"{met:.12g}", "auc": f"{auc:.12g}",
                            "err": f"{_err(kind, met, auc):.12g}", "trees": trees, "secs": f"{secs:.6f}",
                            "n_proj2": n2})
        print(f"DONE {name} f{fold} {todo}", flush=True)


def _compare(df: pd.DataFrame, arm: str, base: str) -> None:
    from scipy.stats import wilcoxon

    sub = df[df.arm.isin([arm, base])]
    ok = sub.groupby(["dataset", "fold"]).arm.nunique() == 2
    sub = sub.set_index(["dataset", "fold"]).loc[ok[ok].index].reset_index()
    if sub.empty:
        print(f"{arm} vs {base}: no paired results")
        return
    per_fold = sub.pivot_table(index=["dataset", "fold"], columns="arm", values="err")
    kinds = sub.groupby("dataset").kind.first()
    g = sub.groupby(["dataset", "arm"]).agg(err=("err", "mean"), secs=("secs", "sum"))
    m, s = g.err.unstack("arm"), g.secs.unstack("arm")
    rel = 100.0 * (m[arm] - m[base]) / m[base]
    changed = [d for d in rel.index if not np.allclose(per_fold.loc[d][arm], per_fold.loc[d][base], rtol=0, atol=0)]
    near = [d for d in changed if max(m.loc[d, arm], m.loc[d, base]) < NEAR_ZERO[kinds[d]]]
    decide = [d for d in changed if d not in near]
    r = rel[decide]
    p = float(wilcoxon(r, alternative="less").pvalue) if len(r) > 1 and (r != 0).any() else float("nan")
    tr = s[arm] / s[base]
    print(f"\n{arm} vs {base}: {len(rel)} datasets, {len(changed)} changed, near zero {near}")
    if len(r):
        print(f"  decision set ({len(r)}): wins {int((r < 0).sum())}, losses {int((r > 0).sum())}; "
              f"median {r.median():+.3f}%, worst {r.max():+.2f}%; one-sided Wilcoxon (better) p {p:.4f}")
    print(f"  time: total {s[arm].sum() / s[base].sum():.2f}x, largest per dataset {tr.max():.2f}x")
    print(f"  {'dataset':32s} {'kind':4s} {base:>9s} {arm:>9s} {'rel':>8s} {'abs':>10s} folds-better time")
    for d in rel.sort_values().index:
        fb = int((per_fold.loc[d][arm] < per_fold.loc[d][base]).sum())
        tag = " (near zero)" if d in near else ("" if d in changed else " (unchanged)")
        print(f"  {d:32s} {kinds[d]:4s} {m.loc[d, base]:9.5f} {m.loc[d, arm]:9.5f} {rel[d]:+7.2f}% "
              f"{m.loc[d, arm] - m.loc[d, base]:+10.5f} {fb}/{len(per_fold.loc[d])} {tr[d]:.2f}x{tag}")


def cmd_summarize() -> None:
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    print("E18; error = 1 - AUC (binary), log-loss (multiclass), RMSE / std (regression); negative = better")
    _compare(df, "K2P4G", "K1")  # H1 (decision)
    _compare(df, "BAG_FIX", "BAG")  # H3 (decision)
    _compare(df, "K2P4", "K2P4G")  # H2 (reported)
    _compare(df, "K2P4", "K1")  # reported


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
