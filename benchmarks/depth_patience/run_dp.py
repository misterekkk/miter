"""Task DP runner for miter-dev-protocol sets (PREREG §2-§4). Derived from exp/miter-dev run_dev.py (dcad548):
same outer splits, inner children, metrics, one process per problem with a memory cap. Differences:

- suite and arms from env DP_SUITE / DP_ARMS (default: the frozen miter_dev_v1.json / dp_arms.json here);
- miter only; arm params are merged OVER the defaults (n_jobs 1, n_estimators 10,000, lr 0.05);
- every fit uses the UNION patience (rounds 300, rate 0.3, offset 20 = max(300, round(0.3 (best-1) + 20)));
  the stopping rules of the arm's "rules" are replayed exactly from val_loss_ (library logic: improvement
  = loss < best - 1e-12; stop when rounds since best >= patience(best_iter)), and the test rows are
  predicted with num_iteration = the replayed best iteration. One CSV per (derived arm, pid, split);
- new columns: n_fit (median child training rows), trees_max, best_json (every child's best iteration),
  rounds_trained (sum over children of the rule's stop round), at_cap, cpu_secs, secs (wall), both scaled
  from the union fit by rounds_trained(rule) / rounds_trained(union) (stated estimate), secs_union,
  cpu_union, peak_rss_mb (ru_maxrss of the problem process at the end of the split).

    DP_RAW=... BENCH=... python run_dp.py run ARM --role suite --shard i --nshards k
    python run_dp.py one ARM --role suite --pid P
    python run_dp.py gate --role pilot          # PREREG A0: direct fits vs replay, bitwise
"""

from __future__ import annotations

import csv
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("DP_RAW", HERE / "raw"))
SUITE = json.loads(Path(os.environ.get("DP_SUITE", HERE / "miter_dev_v1.json")).read_text())
ARMS = json.loads(Path(os.environ.get("DP_ARMS", HERE / "dp_arms.json")).read_text())
LR, MAX_ROUNDS = 0.05, 10000
UNION = dict(early_stopping_rounds=300, early_stopping_rate=0.3, early_stopping_offset=20)
CACHE = Path(os.environ.get("DP_CACHE", RAW / "_data_cache"))
MEM_LIMIT_KB = int(os.environ.get("MITER_DEV_MEM_LIMIT_MB", 3500)) * 1000


def rule_params(rule: str, n_fit: int) -> tuple[int, float, int]:
    """(rounds, rate, offset) of a stopping rule."""
    if rule == "adaptive":
        from miter.booster import adaptive_early_stopping
        return adaptive_early_stopping(n_fit)
    if rule == "union":
        return 300, 0.3, 20
    if rule.startswith("p"):  # p300, p200, p100: fixed patience
        return int(rule[1:]), 0.0, 0
    if rule == "max100_0.1":  # max(100, round(0.1 (best-1)))
        return 100, 0.1, 0
    raise ValueError(rule)


def patience(rounds: int, rate: float, offset: int, best_iter: int) -> int:
    if rate == 0.0:
        return rounds
    best_round = float(best_iter - 1 if best_iter > 0 else 0)
    v = rate * best_round + float(offset)  # the same double arithmetic as booster.cpp
    return max(rounds, max(0, int(math.floor(v + 0.5))))  # std::round: half away from zero (v >= 0)


def replay(val_loss, rounds, rate, offset):
    """(best_iter, stop_round) of the library's early stopping (booster.cpp) on a recorded validation curve."""
    best, best_iter, since = np.inf, 0, 0
    for i, v in enumerate(val_loss):
        if v < best - 1e-12:
            best, best_iter, since = v, i + 1, 0
        else:
            since += 1
            if rounds > 0 and since >= patience(rounds, rate, offset, best_iter):
                return best_iter, i + 1
    return best_iter, len(val_loss)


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
    from sklearn.model_selection import KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold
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


def make_model(kind, seed, params):
    import miter
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    kw = dict(n_jobs=1, random_state=seed, n_estimators=MAX_ROUNDS, learning_rate=LR, **UNION)
    kw.update(params)
    return cls(**kw)


def fit_child(arm, kind, X, y, tr, va, te, seed, k):
    """One union fit; per rule: (prediction, best_iter, stop_round). Plus (wall, cpu, union stop round)."""
    m = make_model(kind, seed, arm.get("params", {}))
    t0, c0 = time.perf_counter(), time.process_time()
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    vl = list(m.val_loss_)
    b_u, s_u = replay(vl, *rule_params("union", len(tr)))
    if b_u != int(m.best_iteration_) or s_u != len(vl):
        raise RuntimeError(f"replay of the union rule {b_u}/{s_u} != fit {m.best_iteration_}/{len(vl)}")
    out, preds = {}, {}
    for suffix, rule in arm["rules"].items():
        b, s = replay(vl, *rule_params(rule, len(tr)))
        if b not in preds:
            preds[b] = _proba(m, kind, X.iloc[te], k, b)
        out[suffix] = (preds[b], b, s)
    return out, wall, cpu, s_u


def cmd_one(arm_name, role, pid):
    arm = ARMS[arm_name]
    for kk, v in arm.get("env", {}).items():
        os.environ[kk] = v
    prob = next(p for p in SUITE["problems"] if p["role"] == role and p["pid"] == pid)
    n_s = prob.get("outer_folds", prob.get("draws", 3))
    names = {suf: arm_name + suf for suf in arm["rules"]}
    for nm in names.values():
        (RAW / role / nm).mkdir(parents=True, exist_ok=True)
    X = y = kind = splits = None
    for s in range(n_s):
        if all((RAW / role / nm / f"{pid}_s{s}.csv").exists() for nm in names.values()):
            continue
        try:
            if X is None:
                X, y, kind = _load(prob["entry"])
                splits = _outer(prob, X, y, kind)
            pool, te = splits[s]
            k = int(y.max()) + 1 if kind != "reg" else 0
            kids = _children(np.asarray(pool), y, kind, seed=1000 * prob["pid"] + s)
            res = {suf: [] for suf in arm["rules"]}
            walls, cpus, stops_u, nfit = [], [], [], []
            for j, (tr, va) in enumerate(kids):
                out, wall, cpu, s_u = fit_child(arm, kind, X, y, tr, va, te,
                                                1000 * s + j + int(arm.get("seed_offset", 0)), k)
                walls.append(wall)
                cpus.append(cpu)
                stops_u.append(s_u)
                nfit.append(len(tr))
                for suf, v in out.items():
                    res[suf].append(v)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1e3
            for suf, rows in res.items():
                p = np.mean([r[0] for r in rows], axis=0)
                best = [r[1] for r in rows]
                stop = [r[2] for r in rows]
                frac = sum(stop) / max(1, sum(stops_u))
                row = dict(pid=pid, name=prob["name"], kind=kind, form=prob["form"], n_src=prob["n_src"],
                           n_train=len(pool), n_fit=int(np.median(nfit)), n_test=len(te), split=s,
                           arm=names[suf], rule=arm["rules"][suf], err=_err(kind, y[te], p),
                           trees=float(np.median(best)), trees_max=int(max(best)), best_json=json.dumps(best),
                           rounds_trained=int(sum(stop)), children=len(kids), trees_le5=int(sum(b <= 5 for b in best)),
                           at_cap=int(sum(b >= 0.99 * MAX_ROUNDS for b in best)),
                           secs=sum(walls) * frac, cpu_secs=sum(cpus) * frac, secs_union=sum(walls),
                           cpu_union=sum(cpus), peak_rss_mb=round(rss_mb, 1))
                out_f = RAW / role / names[suf] / f"{pid}_s{s}.csv"
                tmp = out_f.with_suffix(".tmp")
                with tmp.open("w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    w.writeheader()
                    w.writerow(row)
                tmp.replace(out_f)
                print(f"DONE {names[suf]} {pid} {prob['name']} s{s} err={row['err']:.5f}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {arm_name} {pid} {prob['name']} s{s}: {type(e).__name__}: {e}", flush=True)


def cmd_run(arm_name, role, shard, nshards):
    """One process per problem; killed above the memory limit -> <pid>.failmem in every derived arm dir."""
    import subprocess
    arm = ARMS[arm_name]
    names = [arm_name + suf for suf in arm["rules"]]
    pids_env = os.environ.get("DP_PIDS", "")
    only = {int(x) for x in pids_env.split(",") if x}
    probs = [p for p in SUITE["problems"] if p["role"] == role and (not only or p["pid"] in only)]
    for nm in names:
        (RAW / role / nm).mkdir(parents=True, exist_ok=True)
    for i, prob in enumerate(probs):
        if i % nshards != shard:
            continue
        pid, n_s = prob["pid"], prob.get("outer_folds", prob.get("draws", 3))
        if (RAW / role / names[0] / f"{pid}.failmem").exists() or all(
                (RAW / role / nm / f"{pid}_s{s}.csv").exists() for nm in names for s in range(n_s)):
            continue
        t0, peak = time.time(), 0
        c = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "one", arm_name, "--role", role, "--pid", str(pid)])
        while c.poll() is None:
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(c.pid)], capture_output=True, text=True).stdout.strip()
            peak = max(peak, int(r or 0))
            if peak > MEM_LIMIT_KB:
                c.kill()
                c.wait()
                for nm in names:
                    (RAW / role / nm / f"{pid}.failmem").write_text(f"killed at {peak / 1e3:.0f} MB\n")
                print(f"FAIL_MEM {arm_name} {pid} {prob['name']} rss {peak / 1e3:.0f} MB after {time.time() - t0:.0f}s", flush=True)
                break
            time.sleep(1)


def cmd_gate(role, n_kids):
    """PREREG A0: for each problem of the role (split 0, first n_kids children), depth 6 and 8: the union fit's
    replayed rules vs direct fits with that rule: best_iteration_ equal and test predictions bitwise equal."""
    bad = 0
    for prob in [p for p in SUITE["problems"] if p["role"] == role]:
        X, y, kind = _load(prob["entry"])
        pool, te = _outer(prob, X, y, kind)[0]
        k = int(y.max()) + 1 if kind != "reg" else 0
        kids = _children(np.asarray(pool), y, kind, seed=1000 * prob["pid"])
        for depth in (6, 8):
            arm = {"params": {"max_depth": depth}, "rules": {"": "adaptive", "_P300": "p300"}}
            for j, (tr, va) in enumerate(kids[:n_kids]):
                out, _, _, s_u = fit_child(arm, kind, X, y, tr, va, te, j, k)
                for suf, rule in arm["rules"].items():
                    r, rate, off = rule_params(rule, len(tr))
                    m = make_model(kind, j, {"max_depth": depth, "early_stopping_rounds": r,
                                             "early_stopping_rate": rate, "early_stopping_offset": off})
                    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
                    p_direct = _proba(m, kind, X.iloc[te], k, None)
                    p_rep, b_rep, s_rep = out[suf]
                    ok = (int(m.best_iteration_) == b_rep and len(m.val_loss_) == s_rep
                          and np.array_equal(p_direct, p_rep))
                    bad += not ok
                    print(f"GATE {'OK ' if ok else 'BAD'} pid {prob['pid']} d{depth} child {j} {rule}: best "
                          f"{m.best_iteration_}/{b_rep} stop {len(m.val_loss_)}/{s_rep} union_stop {s_u}", flush=True)
    print("GATE_PASS" if bad == 0 else f"GATE_FAIL {bad}", flush=True)
    return bad


if __name__ == "__main__":
    a = sys.argv
    role = a[a.index("--role") + 1] if "--role" in a else "suite"
    if a[1] == "run":
        cmd_run(a[2], role, int(a[a.index("--shard") + 1]), int(a[a.index("--nshards") + 1]))
    elif a[1] == "one":
        cmd_one(a[2], role, int(a[a.index("--pid") + 1]))
    elif a[1] == "gate":
        sys.exit(cmd_gate(role, int(a[a.index("--kids") + 1]) if "--kids" in a else 1))
