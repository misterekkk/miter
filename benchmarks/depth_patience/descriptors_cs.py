"""Task DP descriptors of the oblique "when" table (PREREG 5.6 / 5.8), incl. the combination signal CS0 / CS50
(miter._exp_cs, the same code as the B5 switch MITER_EXP_OBL_RIDGEGATE). One row per problem, light (one
50-round axis-only fit on <= 20,000 rows per problem).

    DP_SUITE=... DP_CACHE=... BENCH=... python descriptors_cs.py dev --role suite --out desc_dev.csv [--pids 0,13]
    python descriptors_cs.py speed --data DIR --datasets higgs,pm10 --sizes 10000,50000,200000 --out desc_s.csv

dev: the outer training pool of split 0 (PREREG 5.6). speed: the n_fit training rows of size n (validation rows
pos % 10 == 9 removed, as run_sdp.py). Columns: task type, K, n (rows used), p, p_num, p_cat, n/p, missing share,
n_cont, share_cont, mean_abs_corr, CS0, CS50, R2_ridge0/50, R2_axis0/50, R2_lin1_0/50, secs.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def describe(X, y, task):
    import miter
    from miter._exp_cs import combination_signal
    t0 = time.perf_counter()
    ds = miter.Dataset(X)
    cs = combination_signal(X, y, task, ds=ds, n_jobs=1, seed=0)
    is_cat = list(ds.is_categorical)
    p, p_cat = len(is_cat), int(sum(is_cat))
    miss = float(np.mean(X.isna().to_numpy())) if hasattr(X, "isna") else float(np.mean(np.isnan(np.asarray(X, float))))
    row = dict(task=task, K=int(np.max(y)) + 1 if task == "multiclass" else (2 if task == "binary" else 0),
               n=len(y), p=p, p_num=p - p_cat, p_cat=p_cat, n_over_p=len(y) / max(p, 1), missing_share=miss)
    row.update(cs)
    row["secs"] = time.perf_counter() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "speed"])
    ap.add_argument("--role", default="suite")
    ap.add_argument("--pids", default="")
    ap.add_argument("--data")
    ap.add_argument("--datasets")
    ap.add_argument("--sizes", default="10000,50000,200000")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    if a.mode == "dev":
        import run_dp
        only = {int(x) for x in a.pids.split(",") if x}
        for prob in run_dp.SUITE["problems"]:
            if prob["role"] != a.role or (only and prob["pid"] not in only):
                continue
            X, y, kind = run_dp._load(prob["entry"])
            pool, _ = run_dp._outer(prob, X, y, kind)[0]
            task = {"reg": "regression", "clf": "binary", "mc": "multiclass"}[kind]
            yy = y[pool]
            if task == "multiclass":
                yy = np.unique(yy, return_inverse=True)[1]
            r = dict(pid=prob["pid"], name=prob["name"], **describe(X.iloc[pool].reset_index(drop=True), yy, task))
            rows.append(r)
            print(f"DESC {r['pid']} {r['name']} n_cont={r['n_cont']:.0f} CS0={r['CS0']:.4f} CS50={r['CS50']:.4f}", flush=True)
    else:
        import run_sdp
        for dsn in a.datasets.split(","):
            for size in a.sizes.split(","):
                Xtr, ytr, _, _, _, _, ent = run_sdp.load(a.data, dsn, size)
                task = {"reg": "regression", "bin": "binary", "mc": "multiclass"}[ent["kind"]]
                yy = ytr.astype(float) if task == "regression" else np.unique(ytr, return_inverse=True)[1]
                r = dict(pid=f"{dsn}_{size}", name=dsn, **describe(Xtr, yy, task))
                rows.append(r)
                print(f"DESC {r['pid']} n_cont={r['n_cont']:.0f} CS0={r['CS0']:.4f} CS50={r['CS50']:.4f}", flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
