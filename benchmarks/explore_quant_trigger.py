"""Exploratory (seen data): which per-feature or per-dataset rule should choose quantile codes.

Prototype without C++ changes: the chosen numeric columns are mapped to their training CDF (rank
scale, interpolated over 1024 training quantiles; NaN stays NaN) before a default fit, which is what
quantile codes do to a column. Arms:
  D0       default (linear codes)
  QAUTO    quantizer="auto" (the current per-feature rule, for reference)
  ALLRANK  every numeric column on the rank scale (about quantizer="quantile")
  K20      columns with excess kurtosis > 20
  K100     columns with excess kurtosis > 100
  SWK20    the current rule and excess kurtosis > 20
  DS3      every numeric column if the dataset's median log1p(excess kurtosis) >= 3, else none
Datasets: E15's 40 and exp_quantizer_auto's 18 (TabArena dids). Protocol of E15 (P20).

Usage: .venv/bin/python benchmarks/explore_quant_trigger.py run --shard 0 --nshards 9
       .venv/bin/python benchmarks/explore_quant_trigger.py summarize
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_exp_e15 as e15  # noqa: E402
from bench_exp_external_holdout import _split_cv, eval_metrics, load_dataset  # noqa: E402

RAW_DIR = Path(os.environ.get("MITER_QT_RAW", HERE / "results" / "raw" / "explore_quant_trigger"))
QA = [("reg", "houses", 46934), ("reg", "miami_housing", 46942), ("reg", "physiochemical_protein", 46949),
      ("reg", "superconductivity", 46961), ("reg", "wine_quality", 46964), ("reg", "airfoil_self_noise", 46904),
      ("reg", "concrete_compressive_strength", 46917), ("reg", "QSAR_fish_toxicity", 46954),
      ("clf", "APSFailure", 46908), ("clf", "GiveMeSomeCredit", 46929), ("clf", "polish_companies_bankruptcy", 46950),
      ("clf", "heloc", 46932), ("clf", "jm1", 46979), ("clf", "qsar-biodeg", 46952),
      ("clf", "credit_card_clients_default", 46919), ("clf", "coil2000", 46916),
      ("clf", "taiwanese_bankruptcy_prediction", 46962), ("mc", "SDSS17", 46955)]
DATASETS = [(k, n, d, "E15_" + s) for k, n, d, s in e15.CONF] + [(k, n, d, "QA") for k, n, d in QA]
ARMS = ["D0", "QAUTO", "ALLRANK", "K20", "K100", "SWK20", "DS3"]


def _switches(v: np.ndarray) -> bool:
    import select_e15_set as sel

    return sel._auto_switches(v)


def _kurt(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(kurtosis(v)) if len(v) >= 64 and np.ptp(v) > 0 else 0.0


def _chosen(arm: str, Xa: pd.DataFrame, num: list[str]) -> list[str]:
    if arm in ("D0", "QAUTO"):
        return []
    vals = {c: Xa[c].to_numpy(dtype=np.float64, na_value=np.nan) for c in num}
    k = {c: _kurt(v) for c, v in vals.items()}
    if arm == "ALLRANK":
        return list(num)
    if arm == "K20":
        return [c for c in num if k[c] > 20]
    if arm == "K100":
        return [c for c in num if k[c] > 100]
    if arm == "SWK20":
        return [c for c in num if k[c] > 20 and _switches(vals[c])]
    if arm == "DS3":
        med = float(np.median([np.log1p(max(x, 0.0)) for x in k.values()])) if k else 0.0
        return list(num) if med >= 3 else []
    raise ValueError(arm)


def _rank(X: pd.DataFrame, Xa: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = X.copy()
    for c in cols:
        v = Xa[c].to_numpy(dtype=np.float64, na_value=np.nan)
        v = v[np.isfinite(v)]
        if len(v) < 2:
            continue  # nothing to rank on (a column without finite training values stays as it is)
        qs = np.quantile(v, np.linspace(0, 1, 1025))
        knots, idx = np.unique(qs, return_index=True)
        cdf = np.linspace(0, 1, 1025)[idx]
        x = X[c].to_numpy(dtype=np.float64, na_value=np.nan)
        out = np.interp(x, knots, cdf) if len(knots) > 1 else np.zeros_like(x)
        out[~np.isfinite(x)] = np.nan
        X[c] = out
    return X


def _csv(arm: str, name: str, fold: int) -> Path:
    return RAW_DIR / f"{arm}_{name}_f{fold}.csv"


def cmd_run(shard: int, nshards: int) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(k, n, d, s, f) for (k, n, d, s) in DATASETS for f in range(5)]
    for i, (kind, name, did, src, fold) in enumerate(jobs):
        if i % nshards != shard:
            continue
        todo = [a for a in ARMS if not _csv(a, name, fold).exists()]
        if not todo:
            continue
        try:
            X, y, cat, _, _ = load_dataset(kind, did)
            a, b, te = _split_cv(kind, X, y)[fold]
        except Exception as e:
            print(f"FAIL load {name} f{fold}: {type(e).__name__}: {e}", flush=True)
            continue
        num = [c for c in X.columns if c not in cat]
        Xa = X.iloc[a]
        k = int(y.max()) + 1 if kind == "mc" else 0
        for arm in todo:
            cols = _chosen(arm, Xa, num)
            Xt = _rank(X, Xa, cols) if cols else X
            cfg = {"quantizer": "auto"} if arm == "QAUTO" else {}
            try:
                pred, trees, secs = e15._fit(kind, cfg, Xt.iloc[a], y[a], Xt.iloc[b], y[b], Xt.iloc[te], fold, k)
                met, auc = eval_metrics(kind, y[te], pred)
            except Exception as e:
                print(f"FAIL fit {name} f{fold} {arm}: {type(e).__name__}: {e}", flush=True)
                continue
            with _csv(arm, name, fold).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[*e15.FIELDS, "n_ranked"])
                w.writeheader()
                w.writerow({"kind": kind, "dataset": name, "stratum": src, "n_train": len(a), "fold": fold,
                            "arm": arm, "metric": f"{met:.12g}", "auc": f"{auc:.12g}", "trees": trees,
                            "secs": f"{secs:.6f}", "n_ranked": len(cols)})
        print(f"DONE {name} f{fold}", flush=True)


def cmd_summarize() -> None:
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    df["err"] = np.where(df.kind == "clf", 1.0 - df.auc, df.metric)
    m = df.groupby(["dataset", "arm"]).err.mean().unstack("arm")
    nf = df.groupby(["dataset", "arm"]).fold.nunique().unstack("arm")
    m = m[(nf[ARMS] == 5).all(axis=1)]
    src = df.groupby("dataset").stratum.first()
    kinds = df.groupby("dataset").kind.first()
    nr = df.groupby(["dataset", "arm"]).n_ranked.mean().unstack("arm")
    rel = 100.0 * m[ARMS[1:]].sub(m.D0, axis=0).div(m.D0, axis=0)
    thr = kinds.map(e15.NEAR_ZERO)
    near = (m.D0 < thr[m.index])
    print(f"{len(m)} datasets ({int(near.sum())} near zero, left out of the summary rows)\n")
    out = rel[~near].join(src.rename("src")).join(nr.add_prefix("n_")[["n_K20", "n_K100", "n_SWK20", "n_DS3"]])
    print(out.round(2).sort_values("ALLRANK").to_string())
    print("\nPer arm over datasets not near zero (changed = nonzero):")
    for a in ARMS[1:]:
        v = rel.loc[~near, a]
        nz = v[v != 0]
        p = wilcoxon(nz, alternative="less").pvalue if len(nz) >= 6 else float("nan")
        print(f"  {a:8s} changed {len(nz):2d}  median(changed) {nz.median():+6.2f}%  mean(all) {v.mean():+6.2f}%  "
              f"wins {(nz < 0).sum():2d} losses {(nz > 0).sum():2d}  worst {v.max():+6.2f}%  p {p:.3f}")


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
