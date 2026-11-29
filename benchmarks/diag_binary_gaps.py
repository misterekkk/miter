"""Exploratory diagnosis: TabArena tasks where the miter default (with E9's CTR) loses most to the
CatBoost default. Seen data (TabArena), so this motivates hypotheses and decides nothing.

Modes:
  dump <outdir>                      (.venv_tabarena: openml) X, y and outer splits to parquet/npz
  run <datadir> <outdir> <task> ...  (a venv with miter and catboost) every variant, <outdir>/<task>.csv
  report <outdir>                    median relative error vs the miter default per variant

Protocol: TabArena's OpenML outer splits (repeat r, fold f; 9 splits below 10,000 rows, 3 above);
inside the outer train set a fixed random 80/20 split (seed 1000 r + f) is the early-stopping set
for every library (patience 50, at most 10,000 trees); one model per variant, no bagging; one
thread. Error: 1 - AUC (binary), log-loss (multiclass).
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np
import pandas as pd

TASKS = [
    "Amazon_employee_access",
    "in_vehicle_coupon_recommendation",
    "credit-g",
    "taiwanese_bankruptcy_prediction",
    "anneal",
    "kddcup09_appetency",
    "polish_companies_bankruptcy",
    "customer_satisfaction_in_airline",
    "MIC",
    "Is-this-a-good-customer",
    "churn",
    "HR_Analytics_Job_Change_of_Data_Scientists",
]
ES = 50
MAXT = 10000


def dump(outdir: str) -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tabarena"))
    import openml
    import run_tabarena_ensemble  # noqa: F401  (sets the caches)
    from tabarena.contexts import TabArenaContext

    tm = TabArenaContext().task_metadata.set_index("name")
    os.makedirs(outdir, exist_ok=True)
    for name in TASKS:
        r = tm.loc[name]
        task = openml.tasks.get_task(int(r.tid), download_data=False)
        ds = task.get_dataset()
        X, y, cat_mask, _ = ds.get_data(target=task.target_name, dataset_format="dataframe")
        for c, is_cat in zip(X.columns, cat_mask):
            if is_cat:
                X[c] = X[c].astype("category")
        classes = sorted(pd.unique(y.astype(str)))
        y_codes = pd.Categorical(y.astype(str), categories=classes).codes.astype(np.int64)
        splits = [(rr, ff) for rr in range(3) for ff in range(3)] if len(X) < 10000 else [(0, f) for f in range(3)]
        idx = {}
        for rr, ff in splits:
            tr, te = task.get_train_test_split_indices(repeat=rr, fold=ff)
            idx[f"tr_{rr}_{ff}"], idx[f"te_{rr}_{ff}"] = tr, te
        X.to_parquet(os.path.join(outdir, f"{name}.parquet"))
        np.savez(os.path.join(outdir, f"{name}.npz"), y=y_codes, **idx)
        print("dumped", name, X.shape, len(classes), "classes", flush=True)


def miter_variants() -> dict[str, dict]:
    return {
        "M_DEF": {},
        "M_CTR_ALL": {"ctr_min_cardinality": 0, "max_cat_to_onehot": 2},  # CTR on every cat > 2
        "M_CPLX2": {"max_ctr_complexity": 2},  # combinations of high-cardinality features
        "M_CPLX2_ALL": {"max_ctr_complexity": 2, "ctr_min_cardinality": 0, "max_cat_to_onehot": 2},
        "M_NOCTR": {"max_ctr_complexity": 0},
        "M_CATREG": {"cat_l2": 50.0, "cat_smooth": 50.0, "min_data_per_group": 200},  # strong K1 reg
        "M_LR02": {"learning_rate": 0.02},
        "M_D4": {"max_depth": 4},
    }


def cat_variants() -> dict[str, dict]:
    return {
        "C_DEF": {},
        "C_NOCOMB": {"max_ctr_complexity": 1},  # no feature combinations
        "C_OH255": {"one_hot_max_size": 255},  # low-cardinality features one-hot, no CTR on them
        "C_RS0": {"random_strength": 0.0},
        "C_NOBOOT": {"bootstrap_type": "No"},
    }


def _full(proba: np.ndarray, classes: np.ndarray, k: int) -> np.ndarray:
    """Probabilities for all k classes (a rare class can be missing from the training fold)."""
    out = np.full((proba.shape[0], k), 1e-15)
    out[:, np.asarray(classes, dtype=np.int64)] = proba
    return out / out.sum(axis=1, keepdims=True)


def _err(kind: str, y: np.ndarray, proba: np.ndarray) -> float:
    from sklearn.metrics import log_loss, roc_auc_score

    if kind == "binary":
        return 1.0 - roc_auc_score(y, proba[:, 1])
    return log_loss(y, proba, labels=np.arange(proba.shape[1]))


def run(datadir: str, outdir: str, names: list[str]) -> None:
    import miter
    from catboost import CatBoostClassifier

    os.makedirs(outdir, exist_ok=True)
    for name in names:
        X = pd.read_parquet(os.path.join(datadir, f"{name}.parquet"))
        z = np.load(os.path.join(datadir, f"{name}.npz"))
        y = z["y"]
        k = int(y.max()) + 1
        kind = "binary" if k == 2 else "multiclass"
        for c in X.columns:
            if X[c].dtype == object or pd.api.types.is_string_dtype(X[c].dtype):
                X[c] = X[c].astype("category")  # string columns not flagged categorical by OpenML
        cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        Xc = X.copy()
        for c in cat_cols:  # CatBoost needs strings; pandas 3 keeps NaN through astype(str)
            Xc[c] = np.array(["nan" if pd.isna(v) else str(v) for v in Xc[c].astype(object)], dtype=object)
        out = os.path.join(outdir, f"{name}.csv")
        done = set()
        if os.path.exists(out):
            with open(out) as f:
                done = {(r["variant"], r["split"]) for r in csv.DictReader(f)}
        keys = sorted({k_[3:] for k_ in z.files if k_.startswith("tr_")})
        for sp in keys:
            tr, te = z[f"tr_{sp}"], z[f"te_{sp}"]
            rr, ff = (int(v) for v in sp.split("_"))
            rng = np.random.default_rng(1000 * rr + ff)
            perm = rng.permutation(tr)
            n_val = max(1, len(perm) // 5)
            va, fit = perm[:n_val], perm[n_val:]
            jobs = [("miter", v, p) for v, p in miter_variants().items()]
            keep = os.environ.get("DIAG_CAT")  # e.g. "C_DEF,C_NOCOMB" to limit CatBoost's arms
            jobs += [("cat", v, p) for v, p in cat_variants().items()
                     if not keep or v in keep.split(",")]
            for lib, var, p in jobs:
                if (var, sp) in done:
                    continue
                t0 = time.perf_counter()
                if lib == "miter":
                    cls = miter.MiterClassifier
                    m = cls(n_estimators=MAXT, early_stopping_rounds=ES, n_jobs=1, random_state=0, **p)
                    m.fit(X.iloc[fit], y[fit], eval_set=[(X.iloc[va], y[va])])
                    proba = _full(m.predict_proba(X.iloc[te]), m.classes_, k)
                    trees = int(getattr(m, "best_iteration_", 0) or 0)
                else:
                    m = CatBoostClassifier(
                        iterations=MAXT, od_type="Iter", od_wait=ES, thread_count=1, random_seed=0,
                        verbose=False, cat_features=cat_cols, **p,
                    )
                    m.fit(Xc.iloc[fit], y[fit], eval_set=(Xc.iloc[va], y[va]), use_best_model=True)
                    proba = _full(m.predict_proba(Xc.iloc[te]), m.classes_, k)
                    trees = int(m.get_best_iteration() or 0)
                secs = time.perf_counter() - t0
                row = {"task": name, "kind": kind, "split": sp, "variant": var,
                       "err": f"{_err(kind, y[te], proba):.10g}", "trees": trees, "secs": f"{secs:.3f}"}
                new = not os.path.exists(out)
                with open(out, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(name, sp, var, row["err"], trees, row["secs"], flush=True)


def report(outdir: str) -> None:
    import glob

    df = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(outdir, "*.csv"))])
    piv = df.pivot_table(index=["task", "split"], columns="variant", values="err")
    rel = 100.0 * piv.sub(piv["M_DEF"], axis=0).div(piv["M_DEF"], axis=0)
    per_task = rel.groupby(level="task").mean()
    order = [c for c in list(miter_variants()) + list(cat_variants()) if c in per_task.columns]
    print("Mean relative error per task vs M_DEF (%; negative = better)")
    print(per_task[order].round(2).to_string())
    print("\nMedian over tasks:")
    print(per_task[order].median().round(2).to_string())
    t = df.pivot_table(index="task", columns="variant", values="secs", aggfunc="sum")
    print("\nTime vs M_DEF (sum of fits):")
    print(t[order].div(t["M_DEF"], axis=0).median().round(2).to_string())


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dump":
        dump(sys.argv[2])
    elif mode == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        report(sys.argv[2])
