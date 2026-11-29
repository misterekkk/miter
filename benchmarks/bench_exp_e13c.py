"""E13 confirmation: two frozen data-dependent rules against the default (results/exp_e13_rules_prereg.md).

Protocol of E8/E9 (5 folds, early stopping 50 on a validation split, one thread, at most 25,000
rows) on the 48 datasets chosen by select_e13_set.py. Each rule maps a fold's training data
(task kind, training rows, numeric and categorical feature counts, classes) to one configuration
of the development run; each configuration a rule picks is fitted once per fold, and the rules'
errors are read from those fits.

Usage (from the repo root, build of branch exp/e13):
    .venv/bin/python benchmarks/bench_exp_e13c.py run --shard 0 --nshards 7
    .venv/bin/python benchmarks/bench_exp_e13c.py summarize
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_e8 import FIELDS, _rule_metric  # noqa: E402
from bench_exp_e13 import ARMS  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402
from bench_exp_speedups import _fit  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E13C_RAW", HERE / "results" / "raw" / "exp_e13c"))
NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}

# Chosen by select_e13_set.py (rules in the pre-registration): (kind, name, did, stratum).
CONF: list[tuple[str, str, int, str]] = [
    ("mc", "mfeat-fourier", 14, "A"),
    ("mc", "LED(50000)", 154, "A"),
    ("mc", "kropt", 184, "A"),
    ("mc", "meta_stream_intervals.arff", 279, "A"),
    ("mc", "artificial-characters", 1459, "A"),
    ("mc", "ldpa", 1483, "A"),
    ("mc", "micro-mass", 1515, "A"),
    ("mc", "Devnagari-Script", 40923, "A"),
    ("mc", "aloi", 42396, "A"),
    ("mc", "King-rook-vs-King", 46173, "A"),
    ("mc", "Multiclass_Classification_for_Corporate_Credit_Ratings", 46372, "A"),
    ("mc", "Afro_Mnist_Dataset", 47158, "A"),
    ("mc", "pokerhand", 155, "B"),
    ("mc", "rmftsa_sleepdata", 679, "B"),
    ("mc", "autoUniv-au4-2500", 1548, "B"),
    ("mc", "thyroid-allbp", 40474, "B"),
    ("mc", "allrep", 40708, "B"),
    ("mc", "jungle_chess_2pcs_endgame_panther_lion", 40997, "B"),
    ("mc", "fabert", 41164, "B"),
    ("mc", "Indian_pines", 41972, "B"),
    ("mc", "dilbert_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44513, "B"),
    ("mc", "Microsoft", 45579, "B"),
    ("mc", "company_quality_and_valuation_finance", 46382, "B"),
    ("mc", "Financial-Risk-Assessment", 46481, "B"),
    ("reg", "cps_85_wages", 534, "C"),
    ("clf", "collins", 987, "C"),
    ("clf", "Titanic", 40945, "C"),
    ("reg", "mauna-loa-atmospheric-co2", 41187, "C"),
    ("reg", "CPMP-2015-regression", 41700, "C"),
    ("clf", "rl_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44448, "C"),
    ("clf", "kick_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44758, "C"),
    ("clf", "German-Credit-Risk-with-Target", 46116, "C"),
    ("reg", "uis", 46153, "C"),
    ("reg", "medical_cost", 46289, "C"),
    ("reg", "NHANES_age", 46946, "C"),
    ("reg", "cat_adoption", 47176, "C"),
    ("reg", "mv", 344, "D"),
    ("clf", "SpeedDating", 40536, "D"),
    ("reg", "stock_fardamento02", 42545, "D"),
    ("reg", "30mlday", 43090, "D"),
    ("reg", "autos", 45080, "D"),
    ("reg", "child", 46147, "D"),
    ("reg", "flchain", 46161, "D"),
    ("clf", "insurance_company", 46281, "D"),
    ("reg", "seoul_bike_sharing_demand", 46297, "D"),
    ("reg", "reddit_opinion_climate_change", 46730, "D"),
    ("reg", "EpistasisBench", 47245, "D"),
    ("reg", "medicaid-dental-paid-by-state-2018-2024", 47287, "D"),
]


def rule_hand(kind: str, n_train: int, p_num: int, p_cat: int, k: int) -> str:
    """Rule H: written by hand from the development run's stable segments."""
    if kind == "mc":
        return "SH_RESID" if k >= 10 else "RESID"
    if p_cat > 0 and p_num > 0 and n_train < 1600:
        return "D4_CPLX2_ALL"
    return "D0"


def rule_tree(kind: str, n_train: int, p_num: int, p_cat: int, k: int) -> str:
    """Rule T: the depth-3 tree fitted on the whole development run (rule_e13.py, defaults)."""
    kk = k if kind != "reg" else 0
    log_n = math.log10(n_train)
    if kk <= 9.0:
        if kk <= 3.5:
            arm = "D4_CPLX2_ALL" if log_n <= 3.199496269226074 else "CPLX2"
        else:
            arm = "RESID" if log_n <= 3.3328866958618164 else "MSH01"
    else:
        arm = "SH"
    if ARMS[arm](kind, n_train, p_cat) is None:  # the candidate does not apply: the default
        return "D0"
    return arm


RULES = {"H": rule_hand, "T": rule_tree}


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def _choice_csv(name: str, fold: int) -> Path:
    return RAW_DIR / "choices" / f"{name}_f{fold}.csv"


def cmd_run(shard: int, nshards: int, reverse: bool = False) -> None:
    (RAW_DIR / "choices").mkdir(parents=True, exist_ok=True)
    jobs = [(kind, name, did, fold) for (kind, name, did, _) in CONF for fold in range(5)]
    for i, (kind, name, did, fold) in enumerate(jobs[::-1] if reverse else jobs):
        if i % nshards != shard:
            continue
        if _choice_csv(name, fold).exists() and reverse:
            continue  # taken by a forward worker (execution order only; the protocol is unchanged)
        try:
            X, y, cat_cols, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:  # reported and left out
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        p_cat = len(cat_cols)
        p_num = X.shape[1] - p_cat
        k = int(len(np.unique(y[a]))) if kind != "reg" else 0
        picks = {r: f(kind, len(a), p_num, p_cat, k) for r, f in RULES.items()}
        with _choice_csv(name, fold).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "fold", "n_train", "p_num", "p_cat", "k", *picks])
            w.writerow([name, fold, len(a), p_num, p_cat, k, *picks.values()])
        todo = sorted({"D0", *picks.values()} - {a_ for a_ in ARMS if _csv(a_, name, fold).exists()},
                      key=lambda a_: a_ != "D0")
        for arm in todo:
            params = ARMS[arm](kind, len(a), p_cat)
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
                            "p_num": p_num, "p_cat": p_cat, "fold": fold, "arm": arm,
                            "metric": f"{met:.12g}", "auc": f"{auc:.12g}", "trees": trees,
                            "secs": f"{secs:.6f}"})
        print(f"DONE {name} f{fold} {picks} ran {todo}", flush=True)


def _rule_frame() -> pd.DataFrame:
    """Per dataset and fold: D0's error, trees and time, and each rule's."""
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    df["err"] = _rule_metric(df)
    ch = pd.concat([pd.read_csv(p) for p in (RAW_DIR / "choices").glob("*.csv")], ignore_index=True)
    res = df.set_index(["dataset", "fold", "arm"])
    rows = []
    stratum = {name: s for _, name, _, s in CONF}
    kinds = {name: kind for kind, name, _, _ in CONF}
    for _, c in ch.iterrows():
        key = (c.dataset, c.fold)
        if (*key, "D0") not in res.index:
            continue
        row = {"dataset": c.dataset, "fold": c.fold, "kind": kinds[c.dataset], "stratum": stratum[c.dataset]}
        for r in ["D0", *RULES]:
            arm = "D0" if r == "D0" else c[r]
            if (*key, arm) not in res.index:
                row = None
                break
            x = res.loc[(*key, arm)]
            row.update({f"{r}_arm": arm, f"{r}_err": x.err, f"{r}_trees": x.trees, f"{r}_secs": x.secs})
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def _decide(per: pd.DataFrame, r: str, alpha: float) -> dict:
    changed = per[per[f"{r}_changed"]]
    near = changed[(changed.D0_err < changed.kind.map(NEAR_ZERO)) & (changed[f"{r}_err"] < changed.kind.map(NEAR_ZERO))]
    dec = changed.drop(index=near.index)
    rel = dec[f"{r}_rel"]
    out = {"changed": len(changed), "near_zero": len(near), "n": len(rel)}
    if len(rel) < 6:
        out.update({"pass_1": False, "why": "fewer than 6 datasets"})
        return out
    p = wilcoxon(rel, alternative="less").pvalue
    out.update({"median": rel.median(), "mean": rel.mean(), "wins": int((rel < 0).sum()),
                "losses": int((rel > 0).sum()), "worst": rel.max(), "p": p})
    out["pass_1"] = bool(rel.median() < 0 and p < alpha and rel.max() <= 5.0)
    t = changed
    per_tree = (t[f"{r}_secs"].sum() / t[f"{r}_trees"].clip(lower=1).sum()) / (t.D0_secs.sum() / t.D0_trees.clip(lower=1).sum())
    total = t[f"{r}_secs"].sum() / t.D0_secs.sum()
    out.update({"time_per_tree": per_tree, "time_total": total, "pass_2": bool(per_tree <= 1.5 and total <= 3.0)})
    return out


def cmd_summarize() -> None:
    f = _rule_frame()
    folds = f.groupby("dataset").fold.nunique()
    f = f[f.dataset.isin(folds[folds == 5].index)]
    agg = {c: "mean" for c in f.columns if c.endswith("_err")}
    agg.update({c: "sum" for c in f.columns if c.endswith(("_trees", "_secs"))})
    agg.update({"kind": "first", "stratum": "first"})
    per = f.groupby("dataset").agg(agg)
    for r in RULES:
        per[f"{r}_arms"] = f.groupby("dataset")[f"{r}_arm"].agg(lambda s: "/".join(sorted(set(s))))
        per[f"{r}_rel"] = 100.0 * (per[f"{r}_err"] - per.D0_err) / per.D0_err
        diff = f.groupby("dataset").apply(lambda g, r=r: bool((g[f"{r}_err"] != g.D0_err).any()), include_groups=False)
        per[f"{r}_changed"] = diff
        per[f"{r}_fold_wins"] = f.assign(w=f[f"{r}_err"] < f.D0_err).groupby("dataset").w.sum()
    print(f"{len(per)} complete datasets of {len(CONF)}\n")
    cols = ["stratum", "kind", "D0_err", "H_arms", "H_rel", "H_fold_wins", "T_arms", "T_rel", "T_fold_wins"]
    print(per.sort_values(["stratum", "H_rel"])[cols].round(4).to_string())
    print("\nDecision (Bonferroni over the two rules: alpha 0.025):")
    for r in RULES:
        print(f"  {r}:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in _decide(per, r, 0.025).items()})
    print("\nBy stratum (median relative error over the datasets the rule changes):")
    for s, g in per.groupby("stratum"):
        print(f"  {s}: " + "  ".join(
            f"{r} {g.loc[g[f'{r}_changed'], f'{r}_rel'].median():+.2f}% ({int(g[f'{r}_changed'].sum())} changed)"
            for r in RULES))
    nz = per[~((per.D0_err < per.kind.map(NEAR_ZERO)) & (per.H_err < per.kind.map(NEAR_ZERO))
               & (per.T_err < per.kind.map(NEAR_ZERO)))]
    both = nz[nz.H_changed | nz.T_changed]
    d = 100.0 * (both.H_err - both.T_err) / both.D0_err
    if len(d) >= 6 and (d != 0).any():
        print(f"\nH vs T over {len(d)} datasets either rule changes (not near zero): median {d.median():+.2f}%, "
              f"H better on {(d < 0).sum()}, T better on {(d > 0).sum()}, two-sided Wilcoxon p "
              f"{wilcoxon(d[d != 0]).pvalue:.3f}; mean H {both.H_rel.mean():+.2f}%, T {both.T_rel.mean():+.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r_ = sp.add_parser("run")
    r_.add_argument("--shard", type=int, default=0)
    r_.add_argument("--nshards", type=int, default=1)
    r_.add_argument("--reverse", action="store_true", help="walk the jobs from the end (extra workers)")
    sp.add_parser("summarize")
    a_ = ap.parse_args()
    if a_.cmd == "run":
        cmd_run(a_.shard, a_.nshards, a_.reverse)
    else:
        cmd_summarize()
