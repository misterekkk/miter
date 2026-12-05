"""ES logging runner (notes/early_stopping/PREREG.md §6). miter-dev protocol as benchmarks/depth_patience/run_dp.py
(exp/depth-patience 07d49c7): same outer splits, inner children, metrics, one process per problem with a memory cap.
Library unchanged (main 524cad7); everything below uses the public API (fit with eval_set, val_loss_,
best_iteration_, predict / predict_proba with num_iteration).

Copies:
- LOG: children seed 1000 pid + s (= miter-dev BASE), model seeds 1000 s + j.
- AAF: the A/A with REDRAWN bag folds: children seed 1000 pid + s + 7919, model seeds 1000 s + j + 7.

Per child: one fit with the union patience (es_rules.UNION, >= today's adaptive rule everywhere), so today's rule
and every ES arm are replayed from one curve. The library keeps only best_iteration trees after an early stop, so a
gated child is fitted a second time without early stopping for exactly len(val_loss_) rounds (its curve is checked
equal to the first fit's bit for bit) and every prediction of that child comes from the second model. Today's best_iteration (adaptive) is checked against an exact replay.
For gated children (n_va < 300 or binary minority < 30) the runner also computes per-row validation losses on the
grid G (<= 150 rounds) and staged predictions of a fixed 500-row test subset on G. Every arm of es_rules.ARMS is
decided AT RUN TIME (rules frozen in the prereg) and its bag is scored on the FULL test set with exact
num_iteration predictions: one CSV per (copy_arm, pid, split) in RAW/<role>/<COPY>_<ARM>/. The arrays go to
RAW/<role>/arrays_<COPY>/<pid>_s<k>.npz (audit + exploratory replays; replay_es.py).

    ES_RAW=... BENCH=... python run_es.py run COPY --role suite --pids 1,2     (parent: memory watchdog)
    python run_es.py one COPY --role suite --pid P
    python run_es.py gate --role pilot --kids 2       (A0: direct adaptive fits == replay, bitwise)
    python run_es.py scope --role suite               (list problems with estimated n_fit < 5000)
"""

from __future__ import annotations

import csv
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_rules as R  # noqa: E402

RAW = Path(os.environ.get("ES_RAW", HERE / "raw"))
SUITE = json.loads(Path(os.environ.get("ES_SUITE", HERE / "dp_suite.json")).read_text())
CACHE = Path(os.environ.get("ES_CACHE", RAW / "_data_cache"))
MEM_LIMIT_KB = int(os.environ.get("MITER_DEV_MEM_LIMIT_MB", 3500)) * 1000
LR, MAX_ROUNDS = 0.05, 10000
N_SUB = 500
SCOPE_NFIT = 5000
COPIES = {"LOG": dict(kid_off=0, seed_off=0), "AAF": dict(kid_off=7919, seed_off=7)}
G = R.grid(MAX_ROUNDS)


def adaptive(n_fit):
    from miter.booster import adaptive_early_stopping
    return adaptive_early_stopping(n_fit)


def n_fit_est(p):
    """Estimated child training rows: pool = n_train (subsampled) or 2/3 of the rows (3 outer folds)."""
    pool = p["n_train"] if p["form"] == "sub" else p["n_src"] - -(-p["n_src"] // 3)
    return int(pool * 4 / 5) if pool <= 500 else int(pool * 7 / 8)


def in_scope(p):
    return n_fit_est(p) < SCOPE_NFIT


def _cache_path(entry):
    import hashlib
    return CACHE / (hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:16] + ".pkl")


def _load(entry):
    import pickle
    f = _cache_path(entry)
    if f.exists():
        with f.open("rb") as fh:
            X, y, kind = pickle.load(fh)
    else:
        sys.path.insert(0, os.environ["BENCH"])
        import bench_exp_e26 as b
        X, y, kind = b._load(entry)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    y = y.astype(float) if kind == "reg" else np.unique(y, return_inverse=True)[1]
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
        out.append((np.sort(tr), np.sort(rng.permutation(rest)[: prob["n_test_cap"]])))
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
        sk = KFold(8 if len(pool) > 500 else 5, shuffle=True, random_state=seed)
        yy = None
    kids = [(pool[a], pool[b]) for a, b in sk.split(np.zeros(len(pool)), yy)]
    if kind != "reg":
        out = []
        for tr, va in kids:
            only = np.isin(y[va], np.setdiff1d(y[va], y[tr]))
            out.append((np.sort(np.concatenate([tr, va[only]])), va[~only]) if only.any() else (tr, va))
        kids = out
    return kids


def _proba(m, kind, Xte, k, n_iter):
    if kind == "reg":
        return m.predict(Xte, num_iteration=n_iter)
    p = m.predict_proba(Xte, num_iteration=n_iter)
    if kind == "clf":
        return p[:, 1]
    if p.shape[1] < k:
        full = np.full((len(Xte), k), 1e-15)
        full[:, np.asarray(m.classes_, dtype=int)] = p
        p = full / full.sum(1, keepdims=True)
    return p


def _row_loss(kind, y, p):
    if kind == "reg":
        return (p - y) ** 2
    if kind == "clf":
        q = np.clip(np.where(y == 1, p, 1 - p), 1e-15, 1.0)
        return -np.log(q)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))


def _row_pred(kind, y, p):
    """One number per row that the bag metric needs: p1 (binary), p_true (multiclass: the bag's p_true is the mean
    of the children's), prediction (regression)."""
    if kind == "mc":
        return p[np.arange(len(y)), y]
    return p


def make_model(kind, seed, n_rounds=None):
    """Union-patience fit; with n_rounds: a fit of exactly n_rounds rounds without early stopping (the library
    keeps only best_iteration trees after an early stop, so rounds past it need this second fit)."""
    import miter
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    if n_rounds is not None:
        return cls(n_jobs=1, random_state=seed, n_estimators=n_rounds, learning_rate=LR, early_stopping_rounds=None)
    r, rate, off = R.UNION
    return cls(n_jobs=1, random_state=seed, n_estimators=MAX_ROUNDS, learning_rate=LR, early_stopping_rounds=r,
               early_stopping_rate=rate, early_stopping_offset=off)


def refit_full(kind, X, y, tr, va, seed, vl):
    """Second fit of a gated child: all len(vl) rounds kept; its curve must equal the union fit's bit for bit."""
    m = make_model(kind, seed, n_rounds=len(vl))
    t0, c0 = time.perf_counter(), time.process_time()
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    if not np.array_equal(np.asarray(m.val_loss_, dtype=np.float64), vl) or int(m._model.n_rounds) != len(vl):
        raise RuntimeError("refit curve != union fit curve (determinism) or rounds missing")
    return m, wall, cpu


def fit_child(kind, X, y, tr, va, seed):
    m = make_model(kind, seed)
    t0, c0 = time.perf_counter(), time.process_time()
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    vl = np.asarray(m.val_loss_, dtype=np.float64)
    b_u, s_u, _ = R.replay(vl, *R.UNION)
    if b_u != int(m.best_iteration_) or s_u != len(vl):
        raise RuntimeError(f"union replay {b_u}/{s_u} != fit {m.best_iteration_}/{len(vl)}")
    return m, vl, wall, cpu


def cmd_one(copy, role, pid):
    cfg = COPIES[copy]
    prob = next(p for p in SUITE["problems"] if p["role"] == role and p["pid"] == pid)
    n_s = prob.get("outer_folds", prob.get("draws", 3))
    names = [f"{copy}_{a}" for a in R.ARMS]
    for nm in names:
        (RAW / role / nm).mkdir(parents=True, exist_ok=True)
    (RAW / role / f"arrays_{copy}").mkdir(parents=True, exist_ok=True)
    X = y = kind = splits = None
    for s in range(n_s):
        if all((RAW / role / nm / f"{pid}_s{s}.csv").exists() for nm in names):
            continue
        if X is None:
            X, y, kind = _load(prob["entry"])
            splits = _outer(prob, X, y, kind)
        pool, te = (np.asarray(a) for a in splits[s])
        k = int(y.max()) + 1 if kind != "reg" else 0
        sub = np.sort(np.random.default_rng(1000 * pid + s + 77).permutation(len(te))[:N_SUB])
        kids = _children(pool, y, kind, seed=1000 * pid + s + cfg["kid_off"])
        Xte = X.iloc[te]
        recs, arrays = [], {"G": G, "test_sub": te[sub].astype(np.int32), "y_sub": y[te[sub]]}
        walls, cpus, logs = [], [], []
        for j, (tr, va) in enumerate(kids):
            m, vl, wall, cpu = fit_child(kind, X, y, tr, va, 1000 * s + j + cfg["seed_off"])
            ad = adaptive(len(tr))
            b, s_b, _ = R.replay(vl, *ad)
            mino = int(np.bincount(y[va], minlength=2).min()) if kind == "clf" else 0
            gated = R.is_gated(kind, len(va), mino)
            rec = dict(m=m, vl=vl, tr=tr, va=va, b=b, s=s_b, ad=ad, n_va=len(va), mino=mino, gated=gated, L=None)
            arrays[f"c{j}_vl"] = vl
            arrays[f"c{j}_va"] = va.astype(np.int32)
            t1 = time.perf_counter()
            if gated:
                m, w2, c2 = refit_full(kind, X, y, tr, va, 1000 * s + j + cfg["seed_off"], vl)
                rec["m"] = m
                wall, cpu = wall + w2, cpu + c2
                Gj = G[G <= len(vl)]
                Xva = X.iloc[va]
                L = np.stack([_row_loss(kind, y[va], _proba(m, kind, Xva, k, int(t))) for t in Gj]).astype(np.float32)
                T = np.stack([_row_pred(kind, y[te[sub]], _proba(m, kind, Xte.iloc[sub], k, int(t))) for t in Gj])
                rec["L"] = L
                arrays[f"c{j}_L"] = L
                arrays[f"c{j}_T"] = T.astype(np.float32 if kind == "reg" else np.float16)
                if kind != "reg":  # the per-row losses must average to val_loss_ (same metric)
                    rec["vl_check"] = float(np.max(np.abs(L.astype(np.float64).mean(1) - vl[Gj - 1])))
            arrays[f"c{j}_Tb"] = _row_pred(kind, y[te[sub]], _proba(m, kind, Xte.iloc[sub], k, b)).astype(np.float32)
            logs.append(time.perf_counter() - t1)
            walls.append(wall)
            cpus.append(cpu)
            recs.append(rec)
        gk = [r for r in recs if r["gated"]]
        pool_t = R.pool_pick([r["vl"] for r in gk], gk[0]["ad"]) if gk else None
        chosen = {}
        for a in R.ARMS:
            chosen[a] = [R.choose(a, kind, r["vl"], r["n_va"], r["mino"], r["ad"], r["L"], G[G <= len(r["vl"])],
                                  seed=1000 * pid + 100 * s + j, pool_t=pool_t) for j, r in enumerate(recs)]
        arrays["chosen"] = np.array([[c[0] for c in chosen[a]] for a in R.ARMS], dtype=np.int32)
        arrays["meta"] = np.array(json.dumps(dict(pid=pid, split=s, copy=copy, kind=kind, arms=R.ARMS,
                                                  gated=[bool(r["gated"]) for r in recs],
                                                  n_va=[r["n_va"] for r in recs], n_fit=[len(r["tr"]) for r in recs], mino=[r["mino"] for r in recs],
                                                  base=[r["b"] for r in recs], stop=[r["s"] for r in recs],
                                                  pool_t=pool_t)))
        cache = [{} for _ in recs]
        n_pool = np.zeros(len(y))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1e3
        rows = []
        for a in R.ARMS:
            preds, oof, cnt = [], None, n_pool.copy()
            for j, (r, (t, _)) in enumerate(zip(recs, chosen[a], strict=True)):
                if not 1 <= t <= int(r["m"]._model.n_rounds):
                    raise RuntimeError(f"{a} child {j}: T {t} outside the model's {r['m']._model.n_rounds} rounds")
                if t not in cache[j]:
                    cache[j][t] = (_proba(r["m"], kind, Xte, k, int(t)), _proba(r["m"], kind, X.iloc[r["va"]], k, int(t)))
                pt, pv = cache[j][t]
                preds.append(pt)
                if oof is None:
                    oof = np.zeros((len(y),) + pv.shape[1:])
                oof[r["va"]] += pv
                cnt[r["va"]] += 1
            p = np.mean(preds, axis=0)
            seen = cnt > 0
            oof_p = oof[seen] / (cnt[seen] if oof.ndim == 1 else cnt[seen][:, None])
            ts = [c[0] for c in chosen[a]]
            g_ts = [t for t, r in zip(ts, recs, strict=True) if r["gated"]]
            rows.append(dict(pid=pid, name=prob["name"], kind=kind, form=prob["form"], n_src=prob["n_src"],
                             n_train=len(pool), n_fit=int(np.median([len(r["tr"]) for r in recs])), n_test=len(te),
                             split=s, arm=f"{copy}_{a}", err=_err(kind, y[te], p), oof_err=_err(kind, y[seen], oof_p),
                             trees=float(np.median(ts)), trees_gated=float(np.median(g_ts)) if g_ts else float("nan"),
                             best_json=json.dumps(ts), children=len(recs), n_gated=len(gk),
                             trees_le5=int(sum(t <= 5 for t in ts)), trunc=int(sum(c[1] for c in chosen[a])),
                             vl_check=max([r.get("vl_check", 0.0) for r in recs]), secs_union=sum(walls),
                             cpu_union=sum(cpus), secs_log=sum(logs), peak_rss_mb=round(rss_mb, 1)))
        npz = RAW / role / f"arrays_{copy}" / f"{pid}_s{s}.npz"
        np.savez_compressed(npz.with_suffix(".tmp.npz"), **arrays)
        npz.with_suffix(".tmp.npz").replace(npz)
        for row in rows:
            out_f = RAW / role / row["arm"] / f"{pid}_s{s}.csv"
            tmp = out_f.with_suffix(".tmp")
            with tmp.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                w.writeheader()
                w.writerow(row)
            tmp.replace(out_f)
        print(f"DONE {copy} {pid} {prob['name']} s{s} gated {len(gk)}/{len(recs)} base_err={rows[0]['err']:.5f}", flush=True)


def cmd_run(copy, role, pids):
    """One process per problem; killed above the memory limit -> <pid>.failmem in RAW/<role>/<COPY>_ES_BASE."""
    import subprocess
    probs = [p for p in SUITE["problems"] if p["role"] == role and (not pids or p["pid"] in pids)]
    fm_dir = RAW / role / f"{copy}_ES_BASE"
    fm_dir.mkdir(parents=True, exist_ok=True)
    for prob in probs:
        pid, n_s = prob["pid"], prob.get("outer_folds", prob.get("draws", 3))
        if (fm_dir / f"{pid}.failmem").exists() or all(
                (RAW / role / f"{copy}_{a}" / f"{pid}_s{s}.csv").exists() for a in R.ARMS for s in range(n_s)):
            continue
        t0, peak, mem_killed = time.time(), 0, False
        c = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "one", copy, "--role", role, "--pid", str(pid)])
        while c.poll() is None:
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(c.pid)], capture_output=True, text=True).stdout.strip()
            peak = max(peak, int(r or 0))
            if peak > MEM_LIMIT_KB:
                c.kill()
                c.wait()
                (fm_dir / f"{pid}.failmem").write_text(f"killed at {peak / 1e3:.0f} MB\n")
                print(f"FAIL_MEM {copy} {pid} {prob['name']} rss {peak / 1e3:.0f} MB after {time.time() - t0:.0f}s", flush=True)
                mem_killed = True
                break
            time.sleep(1)
        if not mem_killed and c.returncode not in (0, None, -9, -15):
            # ES AMENDMENT_1: a deterministic error (Python exception exit, SIGSEGV / SIGABRT ...) writes <pid>.fail
            # next to the .failmem markers (tmp + rename); SIGKILL / SIGTERM from outside (watchdog) writes nothing.
            # A .fail does not stop a re-run; a later run that writes every split supersedes it.
            print(f"FAIL {copy} {pid} {prob['name']} rc={c.returncode}", flush=True)
            tmp = fm_dir / f"{pid}.fail.tmp"
            tmp.write_text(f"process exit code {c.returncode}\n")
            tmp.replace(fm_dir / f"{pid}.fail")


def cmd_gate(role, n_kids):
    """A0: for split 0 of each problem of the role, the first n_kids children: a direct fit with today's default
    early stopping ('adaptive') == the replay of the union fit (best_iteration_, stop round, test predictions)."""
    import miter
    bad = 0
    for prob in [p for p in SUITE["problems"] if p["role"] == role]:
        X, y, kind = _load(prob["entry"])
        pool, te = _outer(prob, X, y, kind)[0]
        k = int(y.max()) + 1 if kind != "reg" else 0
        for j, (tr, va) in enumerate(_children(np.asarray(pool), y, kind, seed=1000 * prob["pid"])[:n_kids]):
            m, vl, _, _ = fit_child(kind, X, y, tr, va, j)
            b, s, _ = R.replay(vl, *adaptive(len(tr)))
            cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
            d = cls(n_jobs=1, random_state=j, n_estimators=MAX_ROUNDS, learning_rate=LR, early_stopping_rounds="adaptive")
            d.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
            ok = (int(d.best_iteration_) == b and len(d.val_loss_) == s
                  and np.array_equal(_proba(d, kind, X.iloc[te], k, None), _proba(m, kind, X.iloc[te], k, b)))
            bad += not ok
            print(f"GATE {'OK ' if ok else 'BAD'} pid {prob['pid']} child {j}: best {d.best_iteration_}/{b} "
                  f"stop {len(d.val_loss_)}/{s} union_stop {len(vl)}", flush=True)
    print("GATE_PASS" if bad == 0 else f"GATE_FAIL {bad}", flush=True)
    return bad


def cmd_scope(role):
    ps = [p for p in SUITE["problems"] if p["role"] == role and in_scope(p)]
    for p in ps:
        print(p["pid"], p["kind"], p["form"], p["n_src"], p.get("n_train", ""), n_fit_est(p), p["name"])
    print("IN_SCOPE", len(ps))
    return ps


if __name__ == "__main__":
    a = sys.argv
    role = a[a.index("--role") + 1] if "--role" in a else "suite"
    if a[1] == "run":
        pids = {int(x) for x in a[a.index("--pids") + 1].split(",") if x} if "--pids" in a else set()
        cmd_run(a[2], role, pids)
    elif a[1] == "one":
        cmd_one(a[2], role, int(a[a.index("--pid") + 1]))
    elif a[1] == "gate":
        sys.exit(cmd_gate(role, int(a[a.index("--kids") + 1]) if "--kids" in a else 1))
    elif a[1] == "scope":
        cmd_scope(role)
