"""Task K: analysis fixed by notes/mc_one_system/PREREG.md (read-only; never trains).

    MITER_DEV_RAW=$S/mc1_raw MC1_SUITE=mc1_suite.json python mc1_summarize.py

Per problem: err = mean over its outer splits (log loss), rel = 100 * (arm / BASE - 1).
Rule (METHODOLOGY_v2 §4, scope = the arm's K range):
  1 effect   median rel < 0 and the 90% bootstrap interval of the median (10,000 resamples of problems,
             seed 0) entirely < 0 (superiority); non-inferiority variant: upper end <= +0.5%;
  3 harm     #problems with rel > band (band = 95th percentile of |A/A rel| over the multiclass
             problems of the scope's A/A pairs) <= #A/A problems beyond the band + 2;
  5 time     sum of secs arm / BASE (reported; SH_ALL's purpose includes speed).
Reported by K band: 3 | 4-5 | 6-9 | >= 10, and by size bin.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ["MITER_DEV_RAW"])
SUITE = json.loads((HERE / os.environ.get("MC1_SUITE", "mc1_suite.json")).read_text())
DEV_RAW = Path(os.environ["DEV_RAW"])  # miter-dev raw results (BASE / BASE_AA)
K = {p["pid"]: int(p["entry"]["row"].get("k") or 0) for p in SUITE["problems"]}
for p in SUITE["problems"]:  # e24a rows carry k under 'n_classes' or not at all: fall back to the inventory value
    if K[p["pid"]] == 0:
        K[p["pid"]] = 3 if p["role"] == "xk3" else 0


def band(k: int) -> str:
    return "3" if k == 3 else "4-5" if k <= 5 else "6-9" if k <= 9 else ">=10"


def load(root: Path) -> pd.DataFrame:
    fs = glob.glob(str(root / "suite" / "*" / "*.csv")) + glob.glob(str(root / "xk3" / "*" / "*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def boot_ci(x: np.ndarray, q=(5, 95), n=10000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = np.median(rng.choice(x, (n, len(x))), axis=1)
    return tuple(np.percentile(m, q))


def main() -> None:
    df = load(RAW)
    df = df[df.kind == "mc"]
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).secs.sum().unstack()
    nsplit = df.groupby(["pid", "arm"]).split.count().unstack()
    meta = df.groupby("pid")[["name", "form", "n_train"]].first()
    meta["K"] = [K[p] for p in meta.index]
    meta["band"] = meta.K.map(band)
    # A/A pairs: this run's BASE_AA where present, else miter-dev's BASE vs BASE_AA (same build family)
    dev = load(DEV_RAW)
    dev = dev[(dev.kind == "mc") & dev.arm.isin(["BASE", "BASE_AA"])]
    de = dev.groupby(["pid", "arm"]).err.mean().unstack()
    aa = pd.Series(dtype=float)
    if "BASE_AA" in e:
        aa = 100 * (e.BASE_AA / e.BASE - 1)
    aa = aa.dropna()
    aa_dev = (100 * (de.BASE_AA / de.BASE - 1)).dropna()
    aa_all = pd.concat([aa, aa_dev[~aa_dev.index.isin(aa.index)]])
    bnd = float(np.percentile(aa_all.abs(), 95)) if len(aa_all) else float("nan")
    print(f"A/A: {len(aa_all)} problems, median {aa_all.median():+.3f}%, band (p95 |rel|) {bnd:.3f}%")
    for arm, scope in (("SH_ALL", lambda m: m.K == 3), ("SH_CAP30K", lambda m: m.K >= 4), ("BASE_AA", lambda m: m.K == 3)):
        if arm not in e:
            continue
        rel = (100 * (e[arm] / e.BASE - 1)).dropna()
        complete = (nsplit[arm] == nsplit.BASE).reindex(rel.index).fillna(False)
        rel = rel[complete & scope(meta.loc[rel.index])]
        if rel.empty:
            continue
        lo, hi = boot_ci(rel.values)
        harm = int((rel > bnd).sum())
        aa_scope = aa_all[aa_all.index.isin(rel.index)] if arm != "BASE_AA" else aa_all
        aa_harm = int((aa_scope > bnd).sum())
        tr = t[arm].reindex(rel.index).sum() / t.BASE.reindex(rel.index).sum()
        print(f"\n{arm}: {len(rel)} problems, median {rel.median():+.3f}%, CI90 [{lo:+.3f}, {hi:+.3f}], "
              f"better {int((rel < 0).sum())}/{len(rel)}, harm {harm} (A/A in scope {aa_harm}, allowed {aa_harm + 2}), "
              f"time {tr:.3f}x")
        print(f"  rule 1 superiority: {'PASS' if hi < 0 and rel.median() < 0 else 'fail'}; "
              f"non-inferiority (hi <= +0.5%): {'PASS' if hi <= 0.5 else 'fail'}; "
              f"rule 3 harm: {'PASS' if harm <= aa_harm + 2 else 'fail'}")
        tab = meta.loc[rel.index].assign(rel=rel.round(3), base=e.BASE.reindex(rel.index).round(5),
                                         arm=e[arm].reindex(rel.index).round(5),
                                         t_ratio=(t[arm] / t.BASE).reindex(rel.index).round(2))
        print(tab.sort_values(["K", "pid"]).to_string())
        print(tab.groupby("band").rel.agg(["count", "median", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
