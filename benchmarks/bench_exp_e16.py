"""E16: AutoGluon's adaptive early-stopping patience as the default, one hypothesis
(results/exp_e16_adaptive_es_prereg.md).

Two protocols on the 60 datasets chosen by select_e16_set.py, both with 5 folds, one thread and at
most 25,000 rows:
- P20 (decides): early stopping on a 20% validation split of each training part (E8/E9/E15);
- P8 (reported): the validation split is one eighth of the training part, as a bag child's out-of-fold
  part under TabArena's 8-fold bagging.

Usage (from the repo root, build of branch feat/adaptive-es):
    .venv/bin/python benchmarks/bench_exp_e16.py run --shard 0 --nshards 9
    .venv/bin/python benchmarks/bench_exp_e16.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_exp_e15 as e15  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_E16_RAW", HERE / "results" / "raw" / "exp_e16"))
FIELDS = e15.FIELDS

# Chosen by select_e16_set.py (rules in the pre-registration): (kind, name, did, stratum).
CONF: list[tuple[str, str, int, str]] = [
    ("clf", "SEA(50)", 161, "clf"),
    ("clf", "irish", 451, "clf"),
    ("clf", "PizzaCutter1", 1443, "clf"),
    ("clf", "PieChart1", 1451, "clf"),
    ("clf", "PieChart3", 1453, "clf"),
    ("clf", "eeg-eye-state", 1471, "clf"),
    ("clf", "autoUniv-au1-1000", 1547, "clf"),
    ("clf", "dis", 40713, "clf"),
    ("clf", "1StudentPerfromance", 43255, "clf"),
    ("clf", "pol_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44382, "clf"),
    ("clf", "wilt_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44488, "clf"),
    ("clf", "christine_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44683, "clf"),
    ("clf", "riccardo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44753, "clf"),
    ("clf", "Cardiovascular-Disease-dataset", 45547, "clf"),
    ("clf", "ATLAS-Higgs-Boson-Machine-Learning-Challenge-2014", 45549, "clf"),
    ("clf", "bwin_amlb", 45717, "clf"),
    ("clf", "Financial_Indicators_US_Stocks", 46567, "clf"),
    ("clf", "Skin_Cancer_PAD-UFES-20", 46630, "clf"),
    ("clf", "CodeXGLUE", 46682, "clf"),
    ("clf", "aztrees3", 47151, "clf"),
    ("mc", "waveform-5000", 60, "mc"),
    ("mc", "CovPokElec", 149, "mc"),
    ("mc", "covertype", 150, "mc"),
    ("mc", "Hyperplane_10_1E-4", 153, "mc"),
    ("mc", "baseball", 185, "mc"),
    ("mc", "synthetic_control", 377, "mc"),
    ("mc", "analcatdata_halloffame", 454, "mc"),
    ("mc", "spoken-arabic-digit", 1503, "mc"),
    ("mc", "walking-activity", 1509, "mc"),
    ("mc", "jungle_chess_2pcs_endgame_elephant_elephant", 40999, "mc"),
    ("mc", "USPS", 41082, "mc"),
    ("mc", "hls4ml_lhc_jets_hlf", 42468, "mc"),
    ("mc", "dilbert_seed_1_nrows_2000_nclasses_10_ncols_100_stratify_True", 44514, "mc"),
    ("mc", "Fashion-MNIST_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True", 44698, "mc"),
    ("mc", "Otto-Group-Product-Classification-Challenge", 45548, "mc"),
    ("mc", "Products", 45927, "mc"),
    ("mc", "total_score", 46505, "mc"),
    ("mc", "Interest_Rate", 46507, "mc"),
    ("mc", "Mobile_Price", 46944, "mc"),
    ("mc", "marketing-income", 47588, "mc"),
    ("reg", "bank32nh", 558, "reg"),
    ("reg", "w4a", 1584, "reg"),
    ("reg", "svmguide3", 1589, "reg"),
    ("reg", "NewFuelCar", 41506, "reg"),
    ("reg", "dataset_sales", 42183, "reg"),
    ("reg", "Code_Smells_Blob", 43078, "reg"),
    ("reg", "Forest-Fire-Area", 43440, "reg"),
    ("reg", "law-school-admission-bianry", 43889, "reg"),
    ("reg", "CPS1988", 43963, "reg"),
    ("reg", "3D_Estimation_using_RSSI_of_WLAN_dataset", 45718, "reg"),
    ("reg", "metabric", 46142, "reg"),
    ("reg", "colrec", 46145, "reg"),
    ("reg", "dataFTR", 46149, "reg"),
    ("reg", "appliances_energy_prediction", 46283, "reg"),
    ("reg", "Year_Prediction_MSD", 46672, "reg"),
    ("reg", "md_gender_bias", 46691, "reg"),
    ("reg", "convai2_inferred", 46695, "reg"),
    ("reg", "munich-rent-index-1999", 46772, "reg"),
    ("reg", "check_times", 47177, "reg"),
    ("reg", "food_calorie_searches_36_languages", 48248, "reg"),
]

ARMS = {"D0": {}, "AGES": {"early_stopping_rounds": "adaptive"}}
PROTOCOLS = {"P20": None, "P8": 0.125}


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
        tr = np.concatenate([a, b])
        splits = {"P20": (a, b)}
        a8, b8 = train_test_split(np.sort(tr), test_size=PROTOCOLS["P8"], random_state=0,
                                  stratify=None if kind == "reg" else y[np.sort(tr)])
        splits["P8"] = (a8, b8)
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
        res, per = e15._decide(df, "AGES")
        print(f"== {proto}{' (decides)' if proto == 'P20' else ' (reported)'}: {len(complete)} complete datasets "
              f"of {len(CONF)}")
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
