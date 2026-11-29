"""E17: quantizer="auto_dataset" as the default, one hypothesis (results/exp_e17_auto_dataset_prereg.md).

Protocol of E15/E16 P20 (5 folds, early stopping on a 20% validation split of each training part,
one thread, at most 25,000 rows) on the 60 datasets chosen by select_e17_set.py.

Usage (from the repo root, build of branch feat/adaptive-es):
    .venv/bin/python benchmarks/bench_exp_e17.py run --shard 0 --nshards 9
    .venv/bin/python benchmarks/bench_exp_e17.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_exp_e15 as e15  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E17_RAW", HERE / "results" / "raw" / "exp_e17"))
FIELDS = e15.FIELDS

# Chosen by select_e17_set.py (rules in the pre-registration): (kind, name, did, stratum).
CONF: list[tuple[str, str, int, str]] = [
    ("mc", "page-blocks", 30, "H"),
    ("reg", "balloon", 512, "H"),
    ("clf", "jEdit_4.2_4.3", 1048, "H"),
    ("mc", "cnae-9", 1468, "H"),
    ("reg", "Buzzinsocialmedia_Twitter", 4549, "H"),
    ("reg", "dating_profile", 42164, "H"),
    ("reg", "WorkersCompensation", 42876, "H"),
    ("reg", "Within-project-Defect-Prediction-for-Ansible", 43357, "H"),
    ("reg", "Candy-crush", 43471, "H"),
    ("reg", "VulNoneVul", 44150, "H"),
    ("reg", "Job_Profitability", 44311, "H"),
    ("reg", "ujiindoorloc_latitude", 46293, "H"),
    ("reg", "UNSW_NB15", 46301, "H"),
    ("reg", "Santander_Customer_Satisfaction", 46634, "H"),
    ("reg", "coffee_distribution_across_94_counties", 46748, "H"),
    ("clf", "colic", 25, "N"),
    ("reg", "delta_elevators", 198, "N"),
    ("reg", "Ailerons", 296, "N"),
    ("reg", "plasma_retinol", 511, "N"),
    ("reg", "fri_c3_500_25", 581, "N"),
    ("reg", "disclosure_x_tampered", 676, "N"),
    ("reg", "SWD", 1028, "N"),
    ("clf", "mw1", 1071, "N"),
    ("reg", "german.numer", 1436, "N"),
    ("mc", "leaf", 1482, "N"),
    ("clf", "sa-heart", 1498, "N"),
    ("mc", "user-knowledge", 1508, "N"),
    ("reg", "debutanizer", 23516, "N"),
    ("reg", "RAM_price", 40601, "N"),
    ("clf", "clean1", 40665, "N"),
    ("clf", "Internet-Advertisements", 40978, "N"),
    ("reg", "test_dataset", 41523, "N"),
    ("reg", "UCI-student-performance-mat", 42352, "N"),
    ("reg", "Waterstress", 42464, "N"),
    ("reg", "NASA_PHM2008", 42821, "N"),
    ("reg", "ames_housing", 43926, "N"),
    ("clf", "guillermo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44748, "N"),
    ("reg", "aids.id", 46130, "N"),
    ("reg", "Cancer_Drug_Response", 46135, "N"),
    ("reg", "nafld1", 46164, "N"),
    ("reg", "tumor", 46171, "N"),
    ("reg", "bladder0", 46172, "N"),
    ("reg", "bengaluru_real_estate_price", 46284, "N"),
    ("reg", "TRS_SCZ", 47013, "N"),
    ("mc", "TabClustPFN-openml-16-v1-6c4e5550", 48185, "N"),
]

ARMS = {"D0": {}, "QDS": {"quantizer": "auto_dataset"}}
PROTOCOLS = {"P20": None}


def _csv(proto: str, arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / proto / f"{arm}_{name}_f{fold}.csv"


def cmd_run(shard: int, nshards: int) -> None:
    for proto in PROTOCOLS:
        (RAW_DIR / proto).mkdir(parents=True, exist_ok=True)
    jobs = [(kind, name, did, s, fold) for (kind, name, did, s) in CONF for fold in range(5)]
    for i, (kind, name, did, stratum, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        todo = [(p, a) for p in PROTOCOLS for a in ARMS if not _csv(p, a, name, fold).exists()]
        if not todo:
            continue
        try:
            X, y, _, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:  # reported and left out
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        splits = {"P20": (a, b)}
        k = int(y.max()) + 1 if kind == "mc" else 0
        for proto, arm in todo:
            fa, fb = splits[proto]
            try:
                pred, trees, secs = e15._fit(kind, ARMS[arm], X.iloc[fa], y[fa], X.iloc[fb], y[fb], X.iloc[te],
                                             fold, k)
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(f"FAIL fit {name} f{fold} {proto} {arm}: {type(e).__name__}: {e}", flush=True)
                continue
            with _csv(proto, arm, name, fold).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerow({"kind": kind, "dataset": name, "stratum": stratum, "n_train": len(fa), "fold": fold,
                            "arm": arm, "metric": f"{met:.12g}", "auc": f"{auc:.12g}", "trees": trees,
                            "secs": f"{secs:.6f}"})
        print(f"DONE {name} f{fold} {todo}", flush=True)


def cmd_summarize() -> None:
    for proto in PROTOCOLS:
        df = pd.concat([pd.read_csv(p) for p in (RAW_DIR / proto).glob("*.csv")], ignore_index=True)
        df["err"] = np.where(df.kind == "clf", 1.0 - df.auc, df.metric)
        folds = df.groupby(["dataset", "arm"]).fold.nunique().unstack("arm")
        complete = folds.index[(folds.reindex(columns=list(ARMS)) == 5).all(axis=1)]
        df = df[df.dataset.isin(complete)]
        res, per = e15._decide(df, "QDS")
        print(f"== {proto}: {len(complete)} complete datasets of {len(CONF)}")
        print(per.sort_values(["stratum", "rel"])[["stratum", "kind", "err_b", "err_a", "rel", "fold_wins",
                                                   "changed", "near_zero"]].round(4).to_string())
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, "\n")
        dec = per[per.changed & ~per.near_zero]
        for s, g in dec.groupby("stratum"):
            print(f"  {s}: n {len(g)}, median {g.rel.median():+.3f}%, wins {(g.rel < 0).sum()}, "
                  f"losses {(g.rel > 0).sum()}")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r_ = sp.add_parser("run")
    r_.add_argument("--shard", type=int, default=0)
    r_.add_argument("--nshards", type=int, default=1)
    sp.add_parser("summarize")
    a_ = ap.parse_args()
    if a_.cmd == "run":
        cmd_run(a_.shard, a_.nshards)
    else:
        cmd_summarize()
