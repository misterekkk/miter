"""Task MAXT runner (SFLIP-calibrated level stop MITER_EXP_MAXT and family choice MITER_EXP_PSEL;
notes/maxt/PREREG.md = PREREG.md here). A copy of exp/ugain run_ug.py (agent UG), itself a copy of exp/binning
run_qb.py (itself a copy of exp/miter-dev run_dev.py, beac306): the same outer splits,
inner children, seeds, metrics, one process per problem with a memory cap. Differences from run_qb.py:
- suite / arms / raw dir from env MX_SUITE (default mx_suite.json here: the <= 1,000-row binary and multiclass
  problems of the frozen miter_dev_v1.json, sha256 d66a8478..., chosen by build_mx_suite.py = UG's set), MX_ARMS
  (default mx_arms.json here), MX_RAW (default ./raw); the data cache from MX_CACHE (default MX_RAW/_data_cache:
  the pickles of `run_dev.py cache`, same file names);
- MAXT diagnostics per outer split: each miter child writes its SFLIP calibration line (MITER_EXP_MAXT_LOG) to a
  temporary file; the row records the children's total calibration seconds (cal_secs) and, per depth d, the
  median over children of tau_d (tau_dD, null winner in nu units), the raw null winner (raw_dD) and nu (nu_dD);
  the share of trees shallower than the full depth 6 (lt6) is recorded next to depth and d0;
- miter fits record the mechanism: mean tree depth over the model's trees (column depth: median over the
  children) and the share of depth-0 trees (d0);
- an arm with "kinds": [...] runs only problems of those kinds (the _NOH3 arms: binary only, as H3 acts
  only there);
- no QB probe / copy.

    MX_RAW=... BENCH=... python run_maxt.py run ARM --role sbsm --shard i --nshards k
    python run_maxt.py one ARM --role sbsm --pid P

Outer splits:
  natural problems: 3-fold (stratified for classification), seed = pid;
  subsampled problems: 3 draws; n_train rows (stratified), the test set is the rest, capped at 20k.
Inner (each outer split): 5x5 repeated (stratified) k-fold when the training rows are <= 500, else
8-fold; each child early-stops on its held-out fold; the prediction is the mean of the children.
Metric: 1 - AUC (binary), log loss (multiclass), RMSE / std(y) (regression).

An ARM is a row of mx_arms.json: {"lib": miter, "env": {...}, "params": {...}}. One CSV per (arm, pid, split).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("MX_RAW", HERE / "raw"))
SUITE = json.loads(Path(os.environ.get("MX_SUITE", HERE / "mx_suite.json")).read_text())
ARMS = json.loads(Path(os.environ.get("MX_ARMS", HERE / "mx_arms.json")).read_text())
LR, MAX_ROUNDS, PATIENCE_OTHERS = 0.05, 10000, 300


CACHE = Path(os.environ.get("MX_CACHE", RAW / "_data_cache"))


def _cache_path(entry):
    import hashlib
    return CACHE / (hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:16] + ".pkl")


def _load_source(entry):
    """The loader's (X, y, kind), from a pickle written by `run_dev.py cache` when there is one.
    2026-12-04: some loaders read the whole source (chen_10_null: 5.1M rows) and peak at ~4.6 GB for a
    few seconds before subsampling to 25k rows, above the 3.5 GB cap of a problem's process. The data
    are the same either way (the pickle is the loader's own output)."""
    import pickle
    f = _cache_path(entry)
    if f.exists():
        with f.open("rb") as fh:
            return pickle.load(fh)
    sys.path.insert(0, os.environ["BENCH"])
    import bench_exp_e26 as b
    return b._load(entry)


def _load(entry):
    X, y, kind = _load_source(entry)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    if kind != "reg":
        y = np.unique(y, return_inverse=True)[1]
    else:
        y = y.astype(float)
    return X, y, kind


def _err(kind, y, p):
    from sklearn.metrics import roc_auc_score
    if kind == "clf":
        return 1.0 - float(roc_auc_score(y, p))
    if kind == "mc":
        q = np.clip(p[np.arange(len(y)), y], 1e-15, 1.0)
        return float(-np.mean(np.log(q)))
    return float(np.sqrt(np.mean((p - y) ** 2)) / np.std(y))


def _outer(prob, X, y, kind):
    from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
    n, pid = len(y), prob["pid"]
    if prob["form"] == "natural":
        sk = KFold(3, shuffle=True, random_state=pid) if kind == "reg" else StratifiedKFold(3, shuffle=True, random_state=pid)
        return [(a, b) for a, b in sk.split(np.zeros(n), None if kind == "reg" else y)][: prob["outer_folds"]]
    out = []
    for d in range(prob["draws"]):
        tr, rest = train_test_split(np.arange(n), train_size=prob["n_train"], random_state=1000 * pid + d,
                                    stratify=None if kind == "reg" else y)
        rng = np.random.default_rng(1000 * pid + d)
        te = rng.permutation(rest)[: prob["n_test_cap"]]
        out.append((np.sort(tr), np.sort(te)))
    return out


def _children(pool, y, kind, seed):
    from sklearn.model_selection import (
        KFold,
        RepeatedKFold,
        RepeatedStratifiedKFold,
        StratifiedKFold,
    )
    if len(pool) <= 500:
        sk = RepeatedKFold(n_splits=5, n_repeats=5, random_state=seed) if kind == "reg" else \
            RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    else:
        sk = KFold(8, shuffle=True, random_state=seed) if kind == "reg" else StratifiedKFold(8, shuffle=True, random_state=seed)
    yy = None if kind == "reg" else y[pool]
    if yy is not None and np.bincount(yy).min() < sk.get_n_splits() // (5 if len(pool) <= 500 else 1):
        sk = KFold(8 if len(pool) > 500 else 5, shuffle=True, random_state=seed)  # a class too rare to stratify
        yy = None
    kids = [(pool[a], pool[b]) for a, b in sk.split(np.zeros(len(pool)), yy)]
    if kind != "reg":  # 2026-12-04: a class whose only rows fall in the held-out fold (kr-vs-k: 1 row
        out = []       # in the pool) stops CatBoost and miter; those rows move to that child's training.
        for tr, va in kids:  # Children without such a class are unchanged.
            only = np.isin(y[va], np.setdiff1d(y[va], y[tr]))
            out.append((np.sort(np.concatenate([tr, va[only]])), va[~only]) if only.any() else (tr, va))
        kids = out
    return kids


def _cats(X):
    return [c for c in X.columns if str(X[c].dtype) in ("category", "object")]


XGB_MAX_CATS = 255


def _xgb_frames(Xtr, Xva, Xte, cats):
    """Categoricals for XGBoost (2026-12-05; v1 failures on pids 14, 30-34, 54, 66, 96, 100, 102): values as
    strings (boolean categories are refused), columns with no training value dropped (zero categories is an
    error), as are id-like columns (each training value occurs once), at most XGB_MAX_CATS categories per column = the most frequent in the child's training rows,
    the rest and unseen values are missing. Text-like columns (25k distinct values, reddit / opensubtitles /
    convai2 / Metro date_time) otherwise make the histograms grow past the 3.5 GB cap or run for hours."""
    drop, kept = [], {}
    for c in cats:
        vc = Xtr[c].astype(object).map(lambda v: None if pd.isna(v) else str(v)).value_counts()
        if len(vc) == 0 or (vc.iloc[0] == 1 and len(vc) >= 20):  # empty, or an id (darwin: every row its own
            drop.append(c)                                       # category, the first tree memorises it, 0.5)
        else:
            kept[c] = pd.CategoricalDtype(list(vc.index[:XGB_MAX_CATS]))

    def conv(D):
        D = D.drop(columns=drop)
        return D.assign(**{c: D[c].astype(object).map(lambda v: None if pd.isna(v) else str(v)).astype(t)
                           for c, t in kept.items()})
    return conv(Xtr), conv(Xva), conv(Xte)


DEPTH: list[tuple[float, float, float]] = []  # (mean depth, share depth 0, share depth < 6) per miter child
CAL: list[dict] = []  # parsed MITER_EXP_MAXT_LOG line of each miter child (MAXT arms only)


def _depth_stats(m):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "m.json"
        m.save_model(str(f))
        d = json.loads(f.read_text())
    dep = np.array([t.get("depth", np.nan) for t in d.get("trees", [])], dtype=float)
    if not len(dep):
        return (np.nan, np.nan, np.nan)
    return (float(np.nanmean(dep)), float(np.nanmean(dep == 0)), float(np.nanmean(dep < 6)))


def _parse_cal(text):
    """'maxt n_root=.. reps=.. kappa=.. floor=.. secs=S d0:tau=..,raw=..,nu=..,cnt=.. d1:...' -> dict."""
    out = {}
    for line in text.splitlines():
        for tok in line.split()[1:]:
            if tok.startswith("secs="):
                out["secs"] = out.get("secs", 0.0) + float(tok[5:])
            elif tok[0] == "d" and ":" in tok:
                d, rest = tok.split(":", 1)
                for kv in rest.split(","):
                    k, v = kv.split("=")
                    out[f"{k}_{d}"] = float(v)
    return out


def _fit(arm, kind, X, y, tr, va, te, seed, k):
    lib, params = arm["lib"], dict(arm.get("params", {}))
    Xtr, Xva, Xte = X.iloc[tr], X.iloc[va], X.iloc[te]
    if lib == "miter":
        import miter
        cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
        import tempfile
        m = cls(n_jobs=1, random_state=seed, n_estimators=MAX_ROUNDS, learning_rate=LR,
                early_stopping_rounds="adaptive", **params)
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "maxt.log"
            os.environ["MITER_EXP_MAXT_LOG"] = str(log)
            try:
                m.fit(Xtr, y[tr], eval_set=[(Xva, y[va])])
            finally:
                os.environ.pop("MITER_EXP_MAXT_LOG", None)
            if log.exists():
                CAL.append(_parse_cal(log.read_text()))
        trees = int(m.best_iteration_)
        DEPTH.append(_depth_stats(m))
    elif lib == "cb":
        import catboost as cb
        cats = _cats(X)
        conv = lambda D: D.assign(**{c: D[c].astype(object).map(lambda v: "__nan__" if pd.isna(v) else str(v)) for c in cats})  # noqa: E731
        Xtr, Xva, Xte = conv(Xtr), conv(Xva), conv(Xte)
        cls = cb.CatBoostRegressor if kind == "reg" else cb.CatBoostClassifier
        m = cls(iterations=MAX_ROUNDS, learning_rate=LR, random_seed=seed, thread_count=1, verbose=0,
                allow_writing_files=False, use_best_model=True, early_stopping_rounds=PATIENCE_OTHERS,
                cat_features=cats, **params)
        m.fit(Xtr, y[tr], eval_set=(Xva, y[va]))
        trees = int(m.get_best_iteration() or 0)
    elif lib == "lgb":
        import lightgbm as lgb
        cats = _cats(X)
        conv = lambda D: D.assign(**{c: D[c].astype("category") for c in cats})  # noqa: E731
        Xtr, Xva, Xte = conv(Xtr), conv(Xva), conv(Xte)
        cls = lgb.LGBMRegressor if kind == "reg" else lgb.LGBMClassifier
        m = cls(n_estimators=MAX_ROUNDS, learning_rate=LR, random_state=seed, n_jobs=1, verbose=-1, **params)
        m.fit(Xtr, y[tr], eval_set=[(Xva, y[va])], callbacks=[lgb.early_stopping(PATIENCE_OTHERS, verbose=False)])
        trees = int(m.best_iteration_ or 0)
    elif lib == "xgb":
        import xgboost as xgb
        Xtr, Xva, Xte = _xgb_frames(Xtr, Xva, Xte, _cats(X))
        cls = xgb.XGBRegressor if kind == "reg" else xgb.XGBClassifier
        m = cls(n_estimators=MAX_ROUNDS, learning_rate=LR, random_state=seed, n_jobs=1, nthread=1, tree_method="hist",
                enable_categorical=True, early_stopping_rounds=PATIENCE_OTHERS, **params)
        ytr, yva = y[tr], y[va]
        if kind == "mc":  # XGBoost wants labels 0..K'-1 of the classes the child's training rows have
            known = np.unique(ytr)
            ytr, yva = np.searchsorted(known, ytr), np.searchsorted(known, yva)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        trees = int(m.best_iteration or 0)
        if kind == "mc":
            q = m.predict_proba(Xte)
            full = np.full((len(te), k), 1e-15)
            full[:, known] = q
            return full / full.sum(1, keepdims=True), trees
    else:
        raise ValueError(lib)
    if kind == "reg":
        p = m.predict(Xte)
    else:
        p = m.predict_proba(Xte)
        if kind == "clf":
            p = p[:, 1]
        elif p.shape[1] < k:  # a child never saw a class: pad by the classes it knows
            full = np.full((len(te), k), 1e-15)
            full[:, np.asarray(m.classes_, dtype=int)] = p
            p = full / full.sum(1, keepdims=True)
    return p, trees


def _fit_plain(arm, kind, X, y, pool, te, seed, k):
    """fit(X, y) without eval_set. arm["variant"]:
    today  the library's defaults (miter: 5,000 trees at lr 0.05, no stopping);
    hold   miter takes a 10% holdout (stratified for classification), early-stops ('adaptive') on it,
           keeps the model trained on 90%;
    refit  as hold to find the tree count, then refits on all rows with best_iter / 0.9 trees.
    lib cb: CatBoost's defaults, fit(X, y)."""
    from sklearn.model_selection import train_test_split
    Xp, yp, Xte = X.iloc[pool], y[pool], X.iloc[te]

    def proba(m, Xt):
        if kind == "reg":
            return m.predict(Xt)
        q = m.predict_proba(Xt)
        if kind == "clf":
            return q[:, 1]
        if q.shape[1] < k:
            full = np.full((len(Xt), k), 1e-15)
            full[:, np.asarray(m.classes_, dtype=int)] = q
            q = full / full.sum(1, keepdims=True)
        return q

    if arm["lib"] == "cb":
        import catboost as cb
        cats = _cats(X)
        conv = lambda D: D.assign(**{c: D[c].astype(object).map(lambda v: "__nan__" if pd.isna(v) else str(v)) for c in cats})  # noqa: E731
        cls = cb.CatBoostRegressor if kind == "reg" else cb.CatBoostClassifier
        m = cls(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, cat_features=cats)
        m.fit(conv(Xp), yp)
        return proba(m, conv(Xte)), int(m.tree_count_)
    import miter
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    v = arm["variant"]
    if v == "today":
        m = cls(n_jobs=1, random_state=seed).fit(Xp, yp)
        return proba(m, Xte), int(m.n_estimators)
    strat = None if kind == "reg" else yp
    try:
        a, b = train_test_split(np.arange(len(yp)), test_size=0.1, random_state=seed, stratify=strat)
    except ValueError:  # a class too rare to stratify
        a, b = train_test_split(np.arange(len(yp)), test_size=0.1, random_state=seed)
    m = cls(n_jobs=1, random_state=seed, early_stopping_rounds="adaptive")
    m.fit(Xp.iloc[a], yp[a], eval_set=[(Xp.iloc[b], yp[b])])
    if v == "hold":
        return proba(m, Xte), int(m.best_iteration_)
    n = max(1, int(round(m.best_iteration_ / 0.9)))
    m2 = cls(n_jobs=1, random_state=seed, n_estimators=n).fit(Xp, yp)
    return proba(m2, Xte), n


MEM_LIMIT_KB = int(os.environ.get("MITER_DEV_MEM_LIMIT_MB", 3500)) * 1000


# AMENDMENT_1 (2026-12-05, owner OK): darwin (39) and movement_libras (71) run to the ~10,000-round cap
# (early stopping never fires: audit BOOST B1) and cost ~70% of the run; excluded before any summary.
EXCLUDED_PIDS = {39, 71}


def cmd_run(arm_name, role, shard, nshards):
    """Each problem runs in its own process; above the memory limit it is killed and marked
    `<pid>.failmem` (2026-12-03: letter, 26 classes, grew past 6 GB at predict time)."""
    import subprocess
    kinds = ARMS[arm_name].get("kinds")
    probs = [p for p in SUITE["problems"] if p["role"] == role and (kinds is None or p["kind"] in kinds)]
    out_dir = RAW / role / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, prob in enumerate(probs):
        if i % nshards != shard:
            continue
        if prob["pid"] in EXCLUDED_PIDS:  # AMENDMENT_1: round-cap problems (ES tolerance bug), not run
            continue
        n_s = prob.get("outer_folds", prob.get("draws", 3))
        mark = out_dir / f"{prob['pid']}.failmem"
        if mark.exists() or all((out_dir / f"{prob['pid']}_s{s}.csv").exists() for s in range(n_s)):
            continue
        t0, peak, mem_killed = time.time(), 0, False
        c = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "one", arm_name, "--role", role,
                              "--pid", str(prob["pid"])])
        while c.poll() is None:
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(c.pid)], capture_output=True, text=True).stdout.strip()
            peak = max(peak, int(r or 0))
            if peak > MEM_LIMIT_KB:
                c.kill()
                c.wait()
                mark.write_text(f"killed at {peak / 1e3:.0f} MB\n")
                print(f"FAIL_MEM {arm_name} {prob['pid']} {prob['name']} rss {peak / 1e3:.0f} MB "
                      f"after {time.time() - t0:.0f}s", flush=True)
                mem_killed = True
                break
            time.sleep(1)
        if not mem_killed and c.returncode not in (0, None, -9, -15):  # crash: Python error exit, SIGSEGV, SIGABRT
            print(f"FAIL {arm_name} {prob['pid']} {prob['name']} rc={c.returncode}", flush=True)
            _fail_marker(out_dir, prob["pid"], f"process exit code {c.returncode}")


def cmd_one(arm_name, role, pid):
    arm = ARMS[arm_name]
    if arm["lib"] == "xgb":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
    for kk in ("MITER_EXP_MAXT", "MITER_EXP_PSEL", "MITER_EXP_MAXT_LOG"):
        os.environ.pop(kk, None)
    for kk, v in arm.get("env", {}).items():
        os.environ[kk] = v
    probs = [p for p in SUITE["problems"] if p["role"] == role and p["pid"] == pid]
    jobs = [(p, s) for p in probs for s in range(p.get("outer_folds", p.get("draws", 3)))]
    out_dir = RAW / role / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for prob, s in jobs:
        out = out_dir / f"{prob['pid']}_s{s}.csv"
        if out.exists():
            continue
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            if prob["pid"] not in cache:
                cache.clear()
                X, y, kind = _load(prob["entry"])
                cache[prob["pid"]] = (X, y, kind, _outer(prob, X, y, kind))
            X, y, kind, splits = cache[prob["pid"]]
            pool, te = splits[s]
            k = int(y.max()) + 1 if kind != "reg" else 0
            if arm.get("protocol") == "plain":  # a user's fit(X, y): no eval_set, no bagging
                kids = [None]
                p, t = _fit_plain(arm, kind, X, y, np.asarray(pool), te, 1000 * s, k)
                preds, trees = [p], [t]
            else:
                kids = _children(np.asarray(pool), y, kind, seed=1000 * prob["pid"] + s)
                DEPTH.clear()
                CAL.clear()
                preds, trees = [], []
                for j, (tr, va) in enumerate(kids):
                    p, t = _fit(arm, kind, X, y, tr, va, te, 1000 * s + j + int(arm.get("seed_offset", 0)), k)
                    preds.append(p)
                    trees.append(t)
            p = np.mean(preds, axis=0)
            row = dict(pid=prob["pid"], name=prob["name"], kind=kind, form=prob["form"], n_src=prob["n_src"],
                       n_train=len(pool), n_test=len(te), split=s, arm=arm_name, err=_err(kind, y[te], p),
                       trees=float(np.median(trees)), children=len(kids), trees_le5=int(sum(t <= 5 for t in trees)),
                       trees_sum=int(sum(trees)), capped=int(sum(t >= MAX_ROUNDS - PATIENCE_OTHERS for t in trees)),
                       secs=time.perf_counter() - t0, cpu_secs=time.process_time() - c0,
                       n_num=int(sum(pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
                                     for c in X.columns)),
                       depth=float(np.median([a for a, _, _ in DEPTH])) if DEPTH else np.nan,
                       d0=float(np.median([b for _, b, _ in DEPTH])) if DEPTH else np.nan,
                       lt6=float(np.median([c for _, _, c in DEPTH])) if DEPTH else np.nan,
                       cal_secs=float(sum(c.get("secs", 0.0) for c in CAL)), cal_n=len(CAL))
            for key in ("tau", "raw", "nu"):
                for d in range(6):
                    vals = [c[f"{key}_d{d}"] for c in CAL if f"{key}_d{d}" in c]
                    row[f"{key}_d{d}"] = float(np.median(vals)) if vals else np.nan
            with out.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                w.writeheader()
                w.writerow(row)
            print(f"DONE {arm_name} {prob['pid']} {prob['name']} s{s} err={row['err']:.5f} {row['secs']:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {arm_name} {prob['pid']} {prob['name']} s{s}: {type(e).__name__}: {e}", flush=True)
            _fail_marker(out_dir, prob["pid"], f"s{s}: {type(e).__name__}: {e}")


def _fail_marker(out_dir, pid, msg):
    """PIPEFIX (UG / LVL / MAXT / mc2 amendments): a deterministic error (exception in `one`, or a child crash with an
    exit code other than 0 or a kill) writes <pid>.fail next to the .failmem markers (tmp + rename). It does not stop
    a re-run; the summary reads it only where the arm's splits are incomplete. SIGKILL / SIGTERM from outside
    (watchdog) writes nothing."""
    tmp = out_dir / f"{pid}.fail.tmp"
    tmp.write_text(msg + "\n")
    tmp.replace(out_dir / f"{pid}.fail")


def cmd_cache(role):
    """Write each source of the role's problems once, each in its own process (no memory cap here;
    run it alone)."""
    import subprocess
    seen = set()
    for prob in [p for p in SUITE["problems"] if p["role"] == role]:
        f = _cache_path(prob["entry"])
        if f in seen or f.exists():
            seen.add(f)
            continue
        seen.add(f)
        subprocess.run([sys.executable, "-W", "ignore", __file__, "cache-one", "--role", role,
                        "--pid", str(prob["pid"])], check=True)
        print(f"cached {prob['pid']} {prob['name']} -> {f.name}", flush=True)


def cmd_cache_one(role, pid):
    import pickle
    prob = next(p for p in SUITE["problems"] if p["role"] == role and p["pid"] == pid)
    data = _load_source(prob["entry"])
    f = _cache_path(prob["entry"])
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(f)


def cmd_summarize(role):
    df = pd.concat([pd.read_csv(p) for p in (RAW / role).glob("*/*.csv")], ignore_index=True)
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).secs.sum().unstack()
    meta = df.groupby("pid")[["name", "kind", "form", "n_train"]].first()
    print(f"{role}: {len(e)} problems, arms {list(e.columns)}")
    print(pd.concat([meta, e.round(5)], axis=1).to_string())
    print("\ntotal seconds per arm:\n", t.sum().round(0).to_string())
    if "BASE" in e:
        for a in e.columns:
            if a != "BASE":
                rel = 100 * (e[a] / e["BASE"] - 1)
                print(f"{a} vs BASE: median {rel.median():+.2f}%, better {int((rel < 0).sum())}/{rel.notna().sum()}")


if __name__ == "__main__":
    a = sys.argv
    role = a[a.index("--role") + 1] if "--role" in a else "suite"
    if a[1] == "run":
        cmd_run(a[2], role, int(a[a.index("--shard") + 1]), int(a[a.index("--nshards") + 1]))
    elif a[1] == "one":
        cmd_one(a[2], role, int(a[a.index("--pid") + 1]))
    elif a[1] == "cache":
        cmd_cache(role)
    elif a[1] == "cache-one":
        cmd_cache_one(role, int(a[a.index("--pid") + 1]))
    else:
        cmd_summarize(role)
