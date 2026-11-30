"""E19: the audit's model-changing fixes, one arm each (results/exp_e19_audit_prereg.md).

E9's protocol (5 folds, early stopping on a validation split, one thread, at most 25,000 rows) on
the 16 datasets chosen by select_e19_set.py. Each arm needs exactly its MITER_EXP_E19_* switches
set to 1 in the environment (they are read once per process); the runner refuses a mismatch, so
arms with different switches run in different processes:

    python benchmarks/bench_exp_e19.py run --arms BASE LW --shard 0 --nshards 4
    MITER_EXP_E19_EXACT_BINS=1 python benchmarks/bench_exp_e19.py run --arms EXACT_BINS
    MITER_EXP_E19_CAT_FALLBACK=1 python benchmarks/bench_exp_e19.py run --arms CAT_FB
    MITER_EXP_E19_CAT_FALLBACK=1 MITER_EXP_E19_ENC_MIN_GRP=1 python benchmarks/bench_exp_e19.py run --arms CAT_FB_ENC
    MITER_EXP_E19_LW_L2=1 python benchmarks/bench_exp_e19.py run --arms LW_L2
    python benchmarks/bench_exp_e19.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E19_RAW", HERE / "results" / "raw" / "exp_e19"))

# Chosen by select_e19_set.py (rules in the pre-registration), in its order: small, then large.
CONF: list[tuple[str, str, int]] = [
    ("mc", "dgf_96f4164d-956d-4c1c-b161-68724eb0ccdc", 43028),
    ("clf", "Accidents_Prediction_Dataset", 47044),
    ("mc", "soybean", 42),
    ("clf", "Mammographic-Mass-Data-Set", 45557),
    ("mc", "Midwest_Survey", 42530),
    ("reg", "pak_cities", 48266),
    ("clf", "parity5_plus_5", 40706),
    ("clf", "threeOf9", 40690),
    ("reg", "nwtco", 46165),
    ("clf", "20_newsgroups.drift", 274),
    ("clf", "mushroom", 24),
    ("clf", "Stagger1", 1236),
    ("reg", "shrutime", 45062),
    ("reg", "beijing_pm", 46285),
    ("clf", "national-longitudinal-survey-binary", 43892),
    ("reg", "compass", 44053),
]

SWITCHES = ("EXACT_BINS", "CAT_FALLBACK", "ENC_MIN_GRP", "LW_L2")
LEAFWISE = {"grow_policy": "leafwise"}
# arm -> (estimator options, switches it needs)
ARMS: dict[str, tuple[dict[str, Any], frozenset[str]]] = {
    "BASE": ({}, frozenset()),  # current default
    "EXACT_BINS": ({}, frozenset({"EXACT_BINS"})),
    "CAT_FB": ({}, frozenset({"CAT_FALLBACK"})),
    "CAT_FB_ENC": ({}, frozenset({"CAT_FALLBACK", "ENC_MIN_GRP"})),
    "LW": (LEAFWISE, frozenset()),
    "LW_L2": (LEAFWISE, frozenset({"LW_L2"})),
    # After the decision (switches removed): the library build must reproduce EXACT_BINS / LW_L2.
    "LIB": ({}, frozenset()),
    "LIB_LW": (LEAFWISE, frozenset()),
}
# decision: arm, its base, kind of rule
DECISIONS = [("EXACT_BINS", "BASE", "improve"), ("CAT_FB", "BASE", "improve"),
             ("CAT_FB_ENC", "CAT_FB", "improve"), ("LW_L2", "LW", "noninf")]
NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}
FIELDS = ["kind", "dataset", "n_eval", "n_train", "p_num", "p_cat", "fold", "arm", "metric", "auc",
          "err", "trees", "secs"]


def _active_switches() -> frozenset[str]:
    return frozenset(s for s in SWITCHES if os.environ.get(f"MITER_EXP_E19_{s}", "") == "1")


def _err(kind: str, met: float, auc: float) -> float:
    """TabArena's error: 1 - AUC for binary tasks, otherwise log-loss / RMSE over std."""
    return 1.0 - auc if kind == "clf" else met


def _fit(kind: str, cfg: dict[str, Any], Xa, ya, Xb, yb, Xt, seed: int):
    import miter

    t0 = time.perf_counter()
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    m = cls(n_jobs=1, random_state=seed, **cfg).fit(Xa, ya, eval_set=[(Xb, yb)])
    if kind == "reg":
        pred = m.predict(Xt)
    elif kind == "clf":
        pred = m.predict_proba(Xt)[:, 1]
    else:
        pred = m.predict_proba(Xt)
    return pred, int(m.best_iteration_), time.perf_counter() - t0


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def cmd_run(arms: list[str], shard: int, nshards: int) -> None:
    active = _active_switches()
    for a in arms:
        if ARMS[a][1] != active:
            raise SystemExit(f"arm {a} needs exactly the switches {sorted(ARMS[a][1])}, set: {sorted(active)}")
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
                pred, trees, secs = _fit(kind, ARMS[arm][0], X.iloc[a], y[a], X.iloc[b], y[b], X.iloc[te], fold)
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
                            "err": f"{_err(kind, met, auc):.12g}", "trees": trees, "secs": f"{secs:.6f}"})
        print(f"DONE {name} f{fold} {todo}", flush=True)


def _compare(df: pd.DataFrame, arm: str, base: str, rule: str) -> None:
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
    t_tot = s[arm].sum() / s[base].sum()
    print(f"\n{arm} vs {base} ({rule}): {len(rel)} datasets, {len(changed)} changed, near zero {near}")
    if len(r):
        print(f"  decision set ({len(r)}): wins {int((r < 0).sum())}, losses {int((r > 0).sum())}; "
              f"median {r.median():+.3f}%, worst {r.max():+.2f}%; one-sided Wilcoxon (better) p {p:.4f}")
        if rule == "improve":
            ok_rule = (len(r) >= 4 and r.median() < 0 and (r < 0).sum() >= len(r) / 2 and r.max() <= 2.0
                       and t_tot <= 1.2)
        else:
            ok_rule = len(r) >= 4 and r.median() <= 0.1 and r.max() <= 2.0 and t_tot <= 1.2
        if rule != "reported":
            print(f"  rule ({rule}): {'PASS' if ok_rule else 'FAIL'}")
    print(f"  time: total {t_tot:.2f}x, largest per dataset {tr.max():.2f}x")
    print(f"  {'dataset':40s} {'kind':4s} {base:>10s} {arm:>10s} {'rel':>8s} {'abs':>10s} folds-better time")
    for d in rel.sort_values().index:
        fb = int((per_fold.loc[d][arm] < per_fold.loc[d][base]).sum())
        tag = " (near zero)" if d in near else ("" if d in changed else " (unchanged)")
        print(f"  {d[:40]:40s} {kinds[d]:4s} {m.loc[d, base]:10.5f} {m.loc[d, arm]:10.5f} {rel[d]:+7.2f}% "
              f"{m.loc[d, arm] - m.loc[d, base]:+10.5f} {fb}/{len(per_fold.loc[d])} {tr[d]:.2f}x{tag}")


def cmd_summarize() -> None:
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    print("E19; error = 1 - AUC (binary), log-loss (multiclass), RMSE / std (regression); negative = better")
    for arm, base, rule in DECISIONS:
        _compare(df, arm, base, rule)
    _compare(df, "CAT_FB_ENC", "BASE", "reported")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--arms", nargs="+", required=True, choices=list(ARMS))
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    sp.add_parser("summarize")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.arms, a.shard, a.nshards)
    else:
        cmd_summarize()
