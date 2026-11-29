"""E15: AutoGluon's early-stopping patience and the adaptive quantizer as defaults
(results/exp_e15_es_quantizer_prereg.md).

Protocol of E8/E9 (5 folds, early stopping on a 20% validation split of the training part, one
thread, at most 25,000 rows) on the 40 datasets chosen by select_e15_set.py. Multiclass
probabilities are mapped to all classes of the task (a class can be missing from a training fold).

Usage (from the repo root, build of branch feat/adaptive-es):
    .venv/bin/python benchmarks/bench_exp_e15.py run --shard 0 --nshards 7
    .venv/bin/python benchmarks/bench_exp_e15.py summarize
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
from scipy.stats import wilcoxon  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E15_RAW", HERE / "results" / "raw" / "exp_e15"))
NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}
FIELDS = ["kind", "dataset", "stratum", "n_train", "fold", "arm", "metric", "auc", "trees", "secs"]

# Chosen by select_e15_set.py (rules in the pre-registration): (kind, name, did, stratum).
CONF: list[tuple[str, str, int, str]] = [
    ("reg", "cpu_small", 227, "T"),
    ("clf", "oil_spill", 311, "T"),
    ("clf", "scene", 312, "T"),
    ("reg", "mtp", 405, "T"),
    ("clf", "pc3", 1050, "T"),
    ("clf", "PizzaCutter3", 1444, "T"),
    ("clf", "CreditCardSubset", 4154, "T"),
    ("reg", "ASP-POTASSCO-regression", 41704, "T"),
    ("reg", "IEEE80211aa-GATS", 43180, "T"),
    ("clf", "BitcoinHeist_Ransomware", 45037, "T"),
    ("reg", "Tallo", 45081, "T"),
    ("reg", "DutchTwitterDataset", 45108, "T"),
    ("clf", "doa_bwin", 45711, "T"),
    ("reg", "CookbookReviews", 45744, "T"),
    ("reg", "kegg_metabolic_directed", 46288, "T"),
    ("mc", "Success-Rates-2", 46442, "T"),
    ("reg", "bookprice_prediction", 46663, "T"),
    ("reg", "physionet_sepsis", 46677, "T"),
    ("reg", "Sberbank_Russian_Housing_Market", 46787, "T"),
    ("clf", "aztrees4", 47152, "T"),
    ("mc", "Hyperplane_10_1E-3", 152, "G"),
    ("reg", "puma8NH", 225, "G"),
    ("reg", "puma32H", 308, "G"),
    ("reg", "pollen", 529, "G"),
    ("reg", "rmftsa_ladata", 666, "G"),
    ("reg", "chscase_foot", 703, "G"),
    ("clf", "MagicTelescope", 1120, "G"),
    ("reg", "a9a", 1430, "G"),
    ("mc", "cardiotocography", 1466, "G"),
    ("clf", "ringnorm", 1496, "G"),
    ("clf", "twonorm", 1507, "G"),
    ("reg", "w5a", 1585, "G"),
    ("clf", "Run_or_walk_information", 40922, "G"),
    ("clf", "sf-police-incidents", 42344, "G"),
    ("reg", "turing_binary", 44269, "G"),
    ("reg", "ECG5000", 44793, "G"),
    ("reg", "hdfail", 46167, "G"),
    ("clf", "blastchar", 46280, "G"),
    ("reg", "climate_change_impact_on_agriculture_2024", 46726, "G"),
    ("reg", "bkd1kmc1", 47107, "G"),
]

ARMS: dict[str, dict[str, Any]] = {
    "D0": {},
    "AGES": {"early_stopping_rounds": "adaptive"},
    "QAUTO": {"quantizer": "auto"},
    "BOTH": {"early_stopping_rounds": "adaptive", "quantizer": "auto"},
}


def _fit(kind: str, cfg: dict[str, Any], X_tr: Any, y_tr: Any, X_val: Any, y_val: Any, X_te: Any,
         seed: int, n_classes: int) -> tuple[np.ndarray, int, float]:
    import miter

    t0 = time.perf_counter()
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    m = cls(n_jobs=1, random_state=seed, **cfg).fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
    if kind == "reg":
        pred = m.predict(X_te)
    elif kind == "clf":
        pred = m.predict_proba(X_te)[:, 1]
    else:
        part = m.predict_proba(X_te)
        pred = np.full((part.shape[0], n_classes), 1e-15)
        pred[:, np.asarray(m.classes_, dtype=np.int64)] = part
        pred /= pred.sum(axis=1, keepdims=True)
    return pred, int(m.best_iteration_), time.perf_counter() - t0


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def cmd_run(shard: int, nshards: int, arms: list[str]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(kind, name, did, s, fold) for (kind, name, did, s) in CONF for fold in range(5)]
    for i, (kind, name, did, stratum, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        todo = sorted((a for a in arms if not _csv(a, name, fold).exists()), key=lambda a: a != "D0")
        if not todo:
            continue
        try:
            X, y, _, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:  # reported and left out
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        k = int(y.max()) + 1 if kind == "mc" else 0
        for arm in todo:
            try:
                pred, trees, secs = _fit(kind, ARMS[arm], X.iloc[a], y[a], X.iloc[b], y[b], X.iloc[te], fold, k)
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(f"FAIL fit {name} f{fold} {arm}: {type(e).__name__}: {e}", flush=True)
                continue
            with _csv(arm, name, fold).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerow({"kind": kind, "dataset": name, "stratum": stratum, "n_train": len(a), "fold": fold,
                            "arm": arm, "metric": f"{met:.12g}", "auc": f"{auc:.12g}", "trees": trees,
                            "secs": f"{secs:.6f}"})
        print(f"DONE {name} f{fold} {todo}", flush=True)


def _per_dataset() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    df["err"] = np.where(df.kind == "clf", 1.0 - df.auc, df.metric)
    folds = df.groupby(["dataset", "arm"]).fold.nunique().unstack("arm")
    complete = folds.index[(folds.reindex(columns=list(ARMS)) == 5).all(axis=1)]
    df = df[df.dataset.isin(complete)]
    return df


def _decide(df: pd.DataFrame, arm: str, base: str = "D0") -> dict[str, Any]:
    a = df[df.arm == arm].set_index(["dataset", "fold"])
    b = df[df.arm == base].set_index(["dataset", "fold"])
    j = a[["err", "trees", "secs"]].join(b[["err", "trees", "secs", "kind", "stratum"]], lsuffix="_a", rsuffix="_b")
    per = j.groupby(level="dataset").agg(err_a=("err_a", "mean"), err_b=("err_b", "mean"), kind=("kind", "first"),
                                         stratum=("stratum", "first"))
    per["changed"] = j.groupby(level="dataset").apply(lambda g: bool((g.err_a != g.err_b).any()))
    per["fold_wins"] = j.assign(w=j.err_a < j.err_b).groupby(level="dataset").w.sum()
    per["rel"] = 100.0 * (per.err_a - per.err_b) / per.err_b
    thr = per.kind.map(NEAR_ZERO)
    per["near_zero"] = (per.err_a < thr) & (per.err_b < thr)
    dec = per[per.changed & ~per.near_zero]
    out: dict[str, Any] = {"arm": arm, "base": base, "datasets": len(per), "changed": int(per.changed.sum()),
                           "near_zero_changed": int((per.changed & per.near_zero).sum()), "n": len(dec)}
    if len(dec) >= 6:
        out.update({"median": dec.rel.median(), "mean": dec.rel.mean(), "wins": int((dec.rel < 0).sum()),
                    "losses": int((dec.rel > 0).sum()), "worst": dec.rel.max(),
                    "over_5": int((dec.rel > 5.0).sum()),  # amendment 1: at most 1, none over +10%
                    "p": float(wilcoxon(dec.rel, alternative="less").pvalue)})
    ch = j.loc[per.index[per.changed]] if per.changed.any() else j
    out["time_per_tree"] = (ch.secs_a.sum() / ch.trees_a.clip(lower=1).sum()) / (ch.secs_b.sum() / ch.trees_b.clip(lower=1).sum())
    out["time_total"] = ch.secs_a.sum() / ch.secs_b.sum()
    return out, per


def cmd_summarize() -> None:
    df = _per_dataset()
    print(f"{df.dataset.nunique()} complete datasets of {len(CONF)}\n")
    res = {}
    for arm in ("AGES", "QAUTO", "BOTH"):
        res[arm], per = _decide(df, arm)
        print(f"== {arm} vs D0")
        print(per.sort_values(["stratum", "rel"])[["stratum", "kind", "err_b", "err_a", "rel", "fold_wins", "changed",
                                                   "near_zero"]].round(4).to_string())
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[arm].items()}, "\n")
    for single in ("AGES", "QAUTO"):
        r, _ = _decide(df, "BOTH", base=single)
        print(f"BOTH vs {single}:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r_ = sp.add_parser("run")
    r_.add_argument("--shard", type=int, default=0)
    r_.add_argument("--nshards", type=int, default=1)
    r_.add_argument("--arms", nargs="+", default=list(ARMS))
    sp.add_parser("summarize")
    a_ = ap.parse_args()
    if a_.cmd == "run":
        cmd_run(a_.shard, a_.nshards, a_.arms)
    else:
        cmd_summarize()
