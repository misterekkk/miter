"""Synthetic grouped / temporal data with known truth for fit(groups=, time=) (dev check, not a gate).

    python benchmarks/grouped_temporal_synth.py GEN SEED OUT.jsonl [--arms a,b,...]

GEN: g1 (random intercept, ICC x group size grid), g2 (ID-like categorical: every level is a group,
test levels unseen), g3 (drifting / new levels over time, forward split), g4 (pseudo-replication
trap: per-group label, group-level proxies). One JSON line per (cell, arm): test metrics and the
excess risk E(f_hat - f)^2 against the noise-free truth f where it is defined. Every arm uses the
same structured validation split (miter.structured_holdout) for early stopping.

Arms (the FULL noise engine is the env of notes/full/NOISE_REPORT.md section 5):
    base      library defaults, no groups / time
    base_k    library defaults, with the key (groups= / time=): M2 / M4 only
    full      FULL engine, no key
    full_k    FULL engine, with the key: M2 + M3 (+ group sign flips) / M4
    full_k_noctr, full_k_nonoise   ablations of full_k (MITER_EXP_GT_ABL)
"""

from __future__ import annotations

import json
import os
import sys
import time as _time

import numpy as np
import pandas as pd

FULL_ENV = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_PSEL": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=replace",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
}
EXP_KEYS = [*FULL_ENV, "MITER_EXP_GT_ABL"]


# ----------------------------------------------------------------------------------------------
# generators: each returns dict(Xtr, ytr, Xte, yte, ftr, fte, groups_tr, time_tr, kind)
# ----------------------------------------------------------------------------------------------


def g1(seed: int, icc: float, m: int, n_train: int = 2000, n_test: int = 1500) -> dict:
    """Random intercept: y = f(x_row, x_grp) + b_g + e, Var(b) + Var(e) = 1, ICC = Var(b).
    Groups nest in 20 sites with no effect of their own (a group-proxy categorical trap)."""
    rng = np.random.default_rng(seed)
    k_tr = max(n_train // m, 4)
    k_te = max(n_test // m, 4)

    def draw(k: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        gid = np.repeat(np.arange(k), m)
        n = gid.shape[0]
        xg = rng.normal(size=(k, 2))[gid]
        xr = rng.normal(size=(n, 3))
        site = rng.integers(0, 20, k)[gid]
        f = np.sin(1.5 * xr[:, 0]) + 0.5 * xr[:, 1] + 0.7 * xg[:, 0]
        b = rng.normal(0.0, np.sqrt(icc), k)[gid]
        e = rng.normal(0.0, np.sqrt(1.0 - icc), n)
        X = pd.DataFrame(
            {
                "r0": xr[:, 0],
                "r1": xr[:, 1],
                "r2": xr[:, 2],
                "g0": xg[:, 0],
                "g1": xg[:, 1],
                "site": pd.Categorical([f"s{v}" for v in site]),
            }
        )
        return X, f + b + e, f, gid

    Xtr, ytr, ftr, gtr = draw(k_tr)
    Xte, yte, fte, _ = draw(k_te)
    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, ftr=ftr, fte=fte, groups_tr=gtr, time_tr=None,
                kind="reg")


def g2(seed: int, n_levels: int = 300, m: int = 8, n_test_levels: int = 100) -> dict:
    """ID-like categorical: each level is one group (a user / post id) with a random effect;
    test rows come from unseen levels, so only x carries over. The id column is a feature."""
    rng = np.random.default_rng(seed)

    def draw(k: int, off: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        gid = np.repeat(np.arange(k), m)
        n = gid.shape[0]
        x = rng.normal(size=(n, 3))
        b = rng.normal(0.0, 1.0, k)[gid]
        f = np.sin(1.5 * x[:, 0]) + 0.5 * x[:, 1]
        y = f + b + rng.normal(0.0, 0.7, n)
        X = pd.DataFrame(
            {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
             "uid": pd.Categorical([f"u{v + off}" for v in gid])}
        )
        return X, y, f, gid

    Xtr, ytr, ftr, gtr = draw(n_levels, 0)
    Xte, yte, fte, _ = draw(n_test_levels, 10**6)
    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, ftr=ftr, fte=fte, groups_tr=gtr, time_tr=None,
                kind="reg")


def g3(seed: int, n_periods: int = 100, per_period: int = 40, train_periods: int = 80) -> dict:
    """Temporal: store effects drift as a random walk, new stores arrive (Poisson), plus a linear
    trend and a row-level signal; forward split. The CTR of `store` is the lever (M4)."""
    rng = np.random.default_rng(seed)
    n_init = 30
    eff = list(rng.normal(0.0, 1.0, n_init))
    rows = []
    for t in range(n_periods):
        for _ in range(rng.poisson(0.5)):
            eff.append(rng.normal(0.0, 1.0))
        eff = [e + rng.normal(0.0, 0.08) for e in eff]
        n_st = len(eff)
        # newer stores are busier (arrivals matter)
        w = np.linspace(1.0, 2.0, n_st)
        st = rng.choice(n_st, per_period, p=w / w.sum())
        x = rng.normal(size=(per_period, 2))
        f = np.array([eff[s] for s in st]) + 0.01 * t + 0.6 * x[:, 0]
        y = f + rng.normal(0.0, 0.7, per_period)
        for i in range(per_period):
            rows.append((t, f"st{st[i]}", x[i, 0], x[i, 1], f[i], y[i]))
    df = pd.DataFrame(rows, columns=["t", "store", "x0", "x1", "f", "y"])
    df["store"] = pd.Categorical(df["store"])
    tr = df["t"] < train_periods
    X = df[["t", "store", "x0", "x1"]]
    return dict(Xtr=X[tr].reset_index(drop=True), ytr=df["y"][tr].to_numpy(),
                Xte=X[~tr].reset_index(drop=True), yte=df["y"][~tr].to_numpy(),
                ftr=df["f"][tr].to_numpy(), fte=df["f"][~tr].to_numpy(), groups_tr=None,
                time_tr=df["t"][tr].to_numpy(), kind="reg")


def g4(seed: int, k_train: int = 120, m: int = 25, n_test_groups: int = 120) -> dict:
    """Pseudo-replication trap (video_game_fps-like): the label is per group (constant within a
    group), y_g = f(x_g) + b_g; each group has one real and eight noise group-level specs, a
    noise categorical spec (12 levels), and m rows that differ only in row-level noise columns."""
    rng = np.random.default_rng(seed)

    def draw(k: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        gid = np.repeat(np.arange(k), m)
        n = gid.shape[0]
        spec = rng.normal(size=(k, 9))
        arch = rng.integers(0, 12, k)
        fg = np.tanh(spec[:, 0]) * 1.2
        yg = fg + rng.normal(0.0, 0.8, k)
        cols = {f"spec{j}": spec[gid, j] for j in range(9)}
        cols["arch"] = pd.Categorical([f"a{v}" for v in arch[gid]])
        for j in range(3):
            cols[f"noise{j}"] = rng.normal(size=n)
        return pd.DataFrame(cols), yg[gid], fg[gid], gid

    Xtr, ytr, ftr, gtr = draw(k_train)
    Xte, yte, fte, _ = draw(n_test_groups)
    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, ftr=ftr, fte=fte, groups_tr=gtr, time_tr=None,
                kind="reg")


def cells(gen: str) -> list[tuple[str, dict]]:
    if gen == "g1":
        return [(f"icc{icc}_m{m}", dict(icc=icc, m=m)) for icc in (0.0, 0.3, 0.7) for m in (2, 10, 50)]
    if gen == "g2":
        return [("id", {})]
    if gen == "g3":
        return [("drift", {})]
    if gen == "g4":
        return [("trap", {})]
    raise ValueError(gen)


GENS = {"g1": g1, "g2": g2, "g3": g3, "g4": g4}


def run_arm(d: dict, arm: str, seed: int) -> dict:
    import miter
    from miter import MiterRegressor

    for k in EXP_KEYS:
        os.environ.pop(k, None)
    if arm.startswith("full"):
        os.environ.update(FULL_ENV)
    if arm.endswith("_noctr"):
        os.environ["MITER_EXP_GT_ABL"] = "noctr"
    if arm.endswith("_nonoise"):
        os.environ["MITER_EXP_GT_ABL"] = "nonoise"
    keyed = "_k" in arm
    gtr, ttr = d["groups_tr"], d["time_tr"]
    # the same structured split for every arm (early stopping on new groups / later rows)
    tr, va = miter.structured_holdout(groups=gtr, time=ttr, frac=0.2, random_state=seed)
    X, y = d["Xtr"], d["ytr"]
    kw = {}
    if keyed:
        if gtr is not None:
            kw["groups"] = gtr[tr]
        if ttr is not None:
            kw["time"] = ttr[tr]
    est = MiterRegressor(random_state=seed, n_jobs=1, n_estimators=3000)
    t0 = _time.process_time()
    est.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], **kw)
    secs = _time.process_time() - t0
    p = est.predict(d["Xte"])
    out = {
        "arm": arm,
        "rmse": float(np.sqrt(np.mean((p - d["yte"]) ** 2))),
        "excess": float(np.mean((p - d["fte"]) ** 2)),
        "best_iter": int(est.best_iteration_),
        "cpu_s": secs,
    }
    rep = getattr(est, "fit_report_", {}) or {}
    if rep.get("groups"):
        out["icc"] = rep["groups"]["icc_first_gradients"]
        out["deff"] = rep["groups"]["design_effect"]
    return out


def main() -> None:
    gen, seed, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    arms = ["base", "base_k", "full", "full_k", "full_k_noctr", "full_k_nonoise"]
    if len(sys.argv) > 5 and sys.argv[4] == "--arms":
        arms = sys.argv[5].split(",")
    for cell, kw in cells(gen):
        d = GENS[gen](seed, **kw)
        for arm in arms:
            if arm.endswith("_nonoise") and d["groups_tr"] is None:
                continue
            r = run_arm(d, arm, seed)
            r.update(gen=gen, cell=cell, seed=seed, n_train=int(len(d["ytr"])))
            with open(out_path, "a") as fh:
                fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    import warnings

    warnings.simplefilter("ignore")
    main()
