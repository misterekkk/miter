"""OSR runner: does a lower default `oblique_sample_rows` keep quality and save time? (notes/osr/PREREG.md)

    python run_osr.py one  --arm A --dataset D --size N --seed K --threads T --data DIR --out DIR [--max-rounds R]
    python run_osr.py run  --set gate|main|noharm|timing --data DIR --out DIR [--workers W] [--arms ..] [--datasets ..]
                           [--cap-mb 3500] [--max-load 12] [--min-free 25] [--dry]
    python run_osr.py summarize --data DIR --out DIR [--md FILE]

`one` = one fit in this process: the frozen rows are loaded first (not timed), then fit alone is timed (wall + CPU),
then predict on the test set. One JSON per fit, written atomically to OUT/<set>/<arm>/<dataset>_<size>_s<K>_t<T>.json;
its existence is the done marker (resumable: `run` skips it). Protocol = the speed set's (bench/speed-set run_s.py):
lr 0.05, up to 10,000 rounds, early stopping "adaptive" on the validation rows, everything else the library default;
the arm sets only `oblique_sample_rows` (and BASE_AA the seed).

`run` = the driver: each fit in its own process group (`one`), at most W at a time, RSS of the group polled every
second and killed above --cap-mb (then OUT/.../<job>.failmem; not retried unless --retry-failmem). A new fit starts only
if: 1-min load <= --max-load, free memory (memory_pressure) >= --min-free %, and no exclusive timing block is active
(lock file or process pattern, TIMING_BLOCK below). Failed fits (rc != 0) are retried by the next `run`.
`--set timing` is itself an exclusive timing block: one fit at a time, only on a quiet machine (no other benchmark
process, CPU idle >= 85%, load < 3.5), holding the lock file so that other OSR runs wait.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261205  # = select_osr.SEED (the test/pool split); seed s draws the training order with SEED + 1 + s
LR, MAX_ROUNDS = 0.05, 10_000
ARMS = {  # arm: (oblique_sample_rows, random_state offset)
    "BASE": (65536, 0),     # main 524cad7 default
    "BASE_AA": (65536, 7),  # A/A: BASE with seed + 7 (noise band)
    "S16K": (16384, 0),     # candidate default
    "S8K": (8192, 0),       # more aggressive candidate
}
SETS = {
    "gate": dict(sizes=[5000, 9000], seeds=[0], arms=["BASE", "S16K", "S8K"], threads=[1]),
    "main": dict(sizes=[12000, 24000, 48000, 72000], seeds=[0, 1, 2], arms=["BASE", "BASE_AA", "S16K", "S8K"], threads=[1]),
    "noharm": dict(sizes=[120000, 200000], seeds=[0, 1, 2], arms=["BASE", "BASE_AA", "S16K", "S8K"], threads=[1]),
    "timing": dict(sizes=[24000, 48000, 72000, 200000], seeds=[0], arms=["BASE", "S16K", "S8K"], threads=[1, 4]),
    "smoke": dict(sizes=[5000, 20000], seeds=[0], arms=["BASE", "S16K", "S8K"], threads=[1]),
    "fresh": dict(sizes=[12000, 24000, 48000, 72000], seeds=[0, 1, 2], arms=["BASE", "BASE_AA", "S16K", "S8K"],
                  threads=[1]),  # secondary, descriptive (the 12 fresh OpenML datasets; PREREG 3.3)
}
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT")
SCRATCH = "/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad"
TIMING_LOCK = Path(os.environ.get("OSR_TIMING_LOCK", f"{SCRATCH}/TIMING_EXCLUSIVE.lock"))
# processes that mean "an exclusive timing block is running" (agent T's launch_T.sh, its calibration and speed set)
TIMING_BLOCK = ["launch_T.sh", "calib_tt.py", "speed_set_T.json", "speed_set/run_s.py", "run_osr.py run --set timing"]
# processes that must not run during OSR's own timing block
FOREIGN = ["q/pool.py", "pool.py", "run_dev.py", "run_dp.py", "run_sdp.py", "run_tabarena", "run_ba_tuned", "calib",
           "bsched.py", "run_s.py", "autogluon", "agrun", "bench_exp_", "pytest", "cmake --build", "ninja", "clang++",
           "run_osr.py one", "run_osr.py run --set gate", "run_osr.py run --set main", "run_osr.py run --set noharm"]


# ------------------------------------------------------------------------------------------------ one fit

def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def sample_plan(n_fit, target):
    """What the library does (symmetric_tree.cpp:766, symmetric_oblique.cpp:1350): sampled iff n_fit > target."""
    if target <= 0 or n_fit <= target:
        return dict(sampled=False, stride=1, n_sample=n_fit)
    stride = -(-n_fit // target)
    return dict(sampled=True, stride=stride, n_sample=-(-n_fit // stride))


DEV_TEST_CAP, CL_PID0 = 20_000, 10_000


def dev_manifest(root):
    """miter-dev mode (--data = dev_sources.py cache dir): one <name>.json per source; n_pool = rows - test cap."""
    out = {}
    for i, f in enumerate(sorted(Path(root).glob("*.json"))):
        m = json.loads(f.read_text())
        m["pid"] = m["pid"] if m.get("pid") is not None else CL_PID0 + i  # C_L sources: no miter-dev pid
        out[f.stem] = dict(m, kind={"clf": "bin"}.get(m["kind"], m["kind"]), n_pool=m["n"] - DEV_TEST_CAP,
                           classes=None if m["kind"] == "reg" else [str(c) for c in range(len(m["classes"]))])
    return out


def manifest(data):
    root = Path(data)
    if (root / "manifest.json").exists():
        return json.loads((root / "manifest.json").read_text())["datasets"]
    return dev_manifest(root)


def load_dev(root, ds, size, seed):
    """miter-dev's convention (run_dev.py _outer / _children): draw d = seed; outer split train_test_split(train_size =
    size, random_state = 1000 pid + d, stratified), test = rest permuted with default_rng(1000 pid + d), capped at
    20,000; then miter-dev's first inner child: (Stratified)KFold(8, shuffle, random_state = 1000 pid + d), fold 0 ->
    fit rows (7/8) and early-stopping rows (1/8). One child instead of miter-dev's 8 (cost; PREREG 3.2)."""
    import pickle

    import numpy as np
    from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
    ent = dev_manifest(root)[ds]
    with (Path(root) / f"{ds}.pkl").open("rb") as fh:
        X, y, kind = pickle.load(fh)
    n, rs = len(y), 1000 * ent["pid"] + seed
    strat = None if kind == "reg" else y
    tr, rest = train_test_split(np.arange(n), train_size=int(size), random_state=rs, stratify=strat)
    te = np.sort(np.random.default_rng(rs).permutation(rest)[:DEV_TEST_CAP])
    tr = np.sort(tr)
    sk = KFold(8, shuffle=True, random_state=rs) if kind == "reg" else StratifiedKFold(8, shuffle=True, random_state=rs)
    yy = None if kind == "reg" else y[tr]
    if yy is not None and np.bincount(yy).min() < 8:
        sk, yy = KFold(8, shuffle=True, random_state=rs), None
    a, b = next(iter(sk.split(np.zeros(len(tr)), yy)))
    fit, va = tr[a], tr[b]
    sha = hashlib.sha256(np.concatenate([fit, va, te]).astype(np.int64).tobytes()).hexdigest()
    X = X.reset_index(drop=True)
    return (X.iloc[fit].reset_index(drop=True), y[fit], X.iloc[va].reset_index(drop=True), y[va],
            X.iloc[te].reset_index(drop=True), y[te], ent, sha)


def load(data, ds, size, seed):
    import numpy as np
    import pyarrow.parquet as pq
    root = Path(data)
    if not (root / "manifest.json").exists():
        return load_dev(root, ds, size, seed)
    ent = json.loads((root / "manifest.json").read_text())["datasets"][ds]
    n = int(size)
    if n > ent["n_pool"]:
        raise SystemExit(f"{ds}: size {n} > pool {ent['n_pool']}")
    order = np.random.default_rng(SEED + 1 + seed).permutation(ent["n_pool"])[:n]
    t = pq.read_table(root / ent["files"]["pool"]["path"]).take(order).to_pandas()
    te = pq.read_table(root / ent["files"]["test"]["path"]).to_pandas()
    val = np.arange(n) % 10 == 9
    drop = set(ent.get("id_like_columns") or [])  # one distinct value per row (row ids): never features (PREREG 3.2)
    schema = pq.read_schema(root / ent["files"]["pool"]["path"])
    drop |= {f.name for f in schema if str(f.type) == "null"}  # all-missing columns (public_procurement)
    cols = [c for c in t.columns if not c.startswith("__") and c not in drop]
    y = t["__y"].to_numpy()
    X = t[cols]
    return (X[~val].reset_index(drop=True), y[~val], X[val].reset_index(drop=True), y[val], te[cols],
            te["__y"].to_numpy(), ent, hashlib.sha256(order.astype(np.int64).tobytes()).hexdigest())


def errors(kind, y, p):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    if kind == "reg":
        rmse = float(np.sqrt(np.mean((p - y) ** 2)))
        return dict(err=rmse / float(np.std(y)), rmse=rmse)
    if kind == "bin":
        q = np.clip(p, 1e-15, 1 - 1e-15)
        return dict(err=1.0 - float(roc_auc_score(y, p)),
                    logloss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))))
    q = np.clip(p[np.arange(len(y)), y], 1e-15, 1.0)
    return dict(err=float(-np.mean(np.log(q))), error_rate=float(np.mean(p.argmax(1) != y)))


def out_path(out, set_, arm, ds, size, seed, threads):
    return Path(out) / set_ / arm / f"{ds}_{size}_s{seed}_t{threads}.json"


def run_one(a):
    for k in THREAD_ENV:
        os.environ[k] = str(a.threads)
    import inspect

    import miter
    import numpy as np
    default = inspect.signature(miter.MiterClassifier.__init__).parameters["oblique_sample_rows"].default
    if default != ARMS["BASE"][0]:
        raise SystemExit(f"installed miter default oblique_sample_rows={default}, BASE expects {ARMS['BASE'][0]}")
    osr, seed_off = ARMS[a.arm]
    Xtr, ytr, Xva, yva, Xte, yte, ent, order_sha = load(a.data, a.dataset, a.size, a.seed)
    kind, k = ent["kind"], len(ent["classes"] or [])
    P = dict(n_jobs=a.threads, random_state=a.seed + seed_off, n_estimators=a.max_rounds or MAX_ROUNDS,
             learning_rate=LR, early_stopping_rounds="adaptive", oblique_sample_rows=osr)
    m = (miter.MiterRegressor if kind == "reg" else miter.MiterClassifier)(**P)
    rss_load = rss_mb()
    c0, w0 = time.process_time(), time.perf_counter()
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)])
    fit_wall, fit_cpu = time.perf_counter() - w0, time.process_time() - c0
    c0, w0 = time.process_time(), time.perf_counter()
    p = np.asarray(m.predict(Xte) if kind == "reg" else m.predict_proba(Xte), dtype=np.float64)
    pred_wall = time.perf_counter() - w0
    if kind == "bin":
        p = p[:, 1]
    elif kind == "mc" and p.shape[1] < k:  # a class absent from the training rows
        full = np.full((len(yte), k), 1e-15)
        full[:, np.asarray(m.classes_, dtype=int)] = p
        p = full / full.sum(1, keepdims=True)
    core = Path(miter.__file__).with_name("_core.abi3.so")
    rec = dict(set=a.set, arm=a.arm, dataset=a.dataset, kind=kind, size=int(a.size), seed=a.seed, threads=a.threads,
               oblique_sample_rows=osr, random_state=a.seed + seed_off, n_fit=len(ytr), n_val=len(yva), n_test=len(yte),
               plan=sample_plan(len(ytr), osr), fit_wall=fit_wall, fit_cpu=fit_cpu, pred_wall=pred_wall,
               trees=int(m.best_iteration_), **errors(kind, yte, p),
               pred_sha256=hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest(), order_sha256=order_sha,
               rss_load_mb=rss_load, rss_peak_mb=rss_mb(), load_avg_end=os.getloadavg()[0],
               load_avg_start=float(os.environ.get("OSR_LOAD_AT_START", "nan")), ts=time.time(),
               miter_core_sha256=hashlib.sha256(core.read_bytes()).hexdigest() if core.exists() else None,
               **({"probe_rounds": a.max_rounds} if a.max_rounds else {}))
    f = out_path(a.out, a.set, a.arm, a.dataset, a.size, a.seed, a.threads)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec) + "\n")
    tmp.rename(f)
    print(json.dumps(rec), flush=True)


# ------------------------------------------------------------------------------------------------ driver

def ps_lines():
    return subprocess.run(["ps", "-Ao", "pid=,pgid=,command="], capture_output=True, text=True).stdout.splitlines()


def free_pct():
    try:
        o = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 100
    m = re.search(r"free percentage:\s*(\d+)", o)
    return int(m.group(1)) if m else 100


def idle_pct():
    o = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"], capture_output=True, text=True).stdout
    m = re.findall(r"CPU usage:.*?([\d.]+)% idle", o)
    return float(m[-1]) if m else 0.0


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def foreign(patterns, own_pgids):
    me = os.getpgid(0)
    for line in ps_lines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pgid, cmd = int(parts[1]), parts[2]
        if pgid == me or pgid in own_pgids or "grep" in cmd or "tail -" in cmd:
            continue
        for p in patterns:
            if p in cmd:
                return f"{p!r} running: {cmd[:110]}"
    return None


def timing_block_active(own_pgids, i_am_timing):
    if TIMING_LOCK.exists():
        try:
            pid = int(TIMING_LOCK.read_text().split()[0])
        except (ValueError, IndexError):
            pid = -1
        if pid != os.getpid() and pid_alive(pid):
            return f"timing lock {TIMING_LOCK} held by pid {pid}"
    if not i_am_timing:
        return foreign(TIMING_BLOCK, own_pgids)
    return None


def gate(a, own_pgids):
    """None = a new fit may start; else the reason to wait."""
    tb = timing_block_active(own_pgids, a.set == "timing")
    if tb:
        return tb
    if a.set == "timing":
        f = foreign(FOREIGN, own_pgids)
        if f:
            return f
        load1 = os.getloadavg()[0]
        if load1 >= 3.5:
            return f"timing: load {load1:.1f} >= 3.5"
        idle = idle_pct()
        if idle < 85:
            return f"timing: CPU idle {idle:.0f}% < 85%"
        return None
    load1 = os.getloadavg()[0]
    if load1 > a.max_load:
        return f"load {load1:.1f} > {a.max_load}"
    fr = free_pct()
    if fr < a.min_free:
        return f"free memory {fr}% < {a.min_free}%"
    return None


def group_rss_kb(pgids):
    o = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True).stdout.split()
    out = dict.fromkeys(pgids, 0)
    for g, r in zip(o[::2], o[1::2], strict=False):
        if int(g) in out:
            out[int(g)] += int(r)
    return out


def plan_jobs(a):
    man = manifest(a.data)
    spec = SETS[a.set]
    arms = a.arms or spec["arms"]
    jobs = []
    for ds, ent in sorted(man.items()):
        if a.datasets and ds not in a.datasets:
            continue
        for size in spec["sizes"]:
            if size > ent["n_pool"]:
                continue
            for seed in spec["seeds"]:
                for t in spec["threads"]:
                    for arm in arms:  # arms of one problem back to back (paired in time)
                        jobs.append(dict(arm=arm, dataset=ds, size=size, seed=seed, threads=t))
    jobs.sort(key=lambda j: (-j["size"], j["dataset"], j["seed"], j["threads"]))  # largest first (packing)
    return jobs


def run_driver(a):
    jobs = plan_jobs(a)
    todo, done, failmem = [], 0, 0
    for j in jobs:
        f = out_path(a.out, a.set, j["arm"], j["dataset"], j["size"], j["seed"], j["threads"])
        if f.exists():
            done += 1
        elif f.with_suffix(".failmem").exists() and not a.retry_failmem:
            failmem += 1
        else:
            todo.append((j, f))
    print(f"[osr] set {a.set}: {len(jobs)} fits, done {done}, failmem {failmem}, to run {len(todo)}", flush=True)
    if a.dry:
        for j, _ in todo[:40]:
            print("  ", j)
        return 0
    workers = 1 if a.set == "timing" else a.workers
    logs = Path(a.out) / a.set / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    running = {}  # pgid -> (job, path, proc, t0, peak_kb, logfile)
    if a.set == "timing":
        why = timing_block_active(set(), True)
        if why:
            print(f"[osr] timing refused: {why}", flush=True)
            return 2
        TIMING_LOCK.write_text(f"{os.getpid()} run_osr timing {time.ctime()}\n")

    def stop(signum, _):
        for pg in list(running):
            try:
                os.killpg(pg, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if a.set == "timing" and TIMING_LOCK.exists() and TIMING_LOCK.read_text().startswith(str(os.getpid())):
            TIMING_LOCK.unlink()
        sys.exit(130)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    last_wait, fails = "", 0
    try:
        while todo or running:
            rss = group_rss_kb(list(running))
            for pg, (j, f, proc, t0, peak, lf) in list(running.items()):
                kb = rss.get(pg, 0)
                peak = max(peak, kb)
                running[pg] = (j, f, proc, t0, peak, lf)
                if kb > a.cap_mb * 1024 and not f.exists():
                    os.killpg(pg, signal.SIGKILL)
                    proc.wait()
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.with_suffix(".failmem").write_text(f"peak {peak // 1024} MB > cap {a.cap_mb} MB at {time.ctime()}\n")
                    print(f"[osr] FAIL_MEM {j} peak {peak // 1024} MB", flush=True)
                    lf.close()
                    del running[pg]
                    continue
                rc = proc.poll()
                if rc is not None:
                    lf.close()
                    del running[pg]
                    ok = rc == 0 and f.exists()
                    fails += 0 if ok else 1
                    if not ok and rc not in (-9, -15):  # AMENDMENT_1: deterministic failure -> <job>.fail
                        f.parent.mkdir(parents=True, exist_ok=True)  # (SIGKILL / SIGTERM from outside: nothing)
                        tmp = f.with_suffix(".fail.tmp")
                        tmp.write_text(f"exit code {rc}, no result, at {time.ctime()}\n")
                        tmp.replace(f.with_suffix(".fail"))
                    print(f"[osr] {'DONE' if ok else 'FAIL rc=' + str(rc)} {j} {time.time() - t0:.1f}s peak {peak // 1024} MB "
                          f"(left {len(todo)}, running {len(running)})", flush=True)
            if todo and len(running) < workers:
                why = gate(a, set(running))
                if why:
                    if why != last_wait:
                        print(f"[osr] waiting: {why} ({time.strftime('%H:%M:%S')})", flush=True)
                        last_wait = why
                    time.sleep(a.wait_s)
                    continue
                last_wait = ""
                j, f = todo.pop(0)
                cmd = [sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "one", "--set", a.set,
                       "--arm", j["arm"], "--dataset", j["dataset"], "--size", str(j["size"]), "--seed", str(j["seed"]),
                       "--threads", str(j["threads"]), "--data", a.data, "--out", a.out]
                if a.max_rounds:
                    cmd += ["--max-rounds", str(a.max_rounds)]
                if a.nice:
                    cmd = ["nice", "-n", str(a.nice)] + cmd
                env = dict(os.environ, OSR_LOAD_AT_START=str(os.getloadavg()[0]))
                lf = open(logs / f"{j['arm']}_{j['dataset']}_{j['size']}_s{j['seed']}_t{j['threads']}.log", "w")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=env)
                running[proc.pid] = (j, f, proc, time.time(), 0, lf)
                if a.set == "timing":
                    continue
            time.sleep(1.0)
    finally:
        if a.set == "timing" and TIMING_LOCK.exists() and TIMING_LOCK.read_text().startswith(str(os.getpid())):
            TIMING_LOCK.unlink()
    print(f"[osr] set {a.set} finished; failures this run: {fails}", flush=True)
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------------ summary + rules

NEAR_ZERO = {"bin": 0.005, "mc": 0.01, "reg": 0.01}  # E22's definition (err_BASE below: reported, not decided)
RULES = dict(med_main=0.10, hl_upper=0.50, p_worse=0.05, harm_extra=2, tail_abs=2.0, tail_band=1.5, med_kind=0.25,
             min_kind=4, min_decided=8, med_noharm=0.25, t1_S16K=0.85, t1_S8K=0.80, t4=0.95, s8k_vs_s16k=0.90)


def read_all(out, bad=None):
    """All result records; an unreadable / truncated json is skipped and listed in bad (AMENDMENT_1)."""
    import pandas as pd
    rows = []
    for f in sorted(Path(out).glob("*/*/*.json")):
        try:
            rec = json.loads(f.read_text())
            ok = isinstance(rec, dict) and rec.get("err") is not None and math.isfinite(float(rec["err"]))
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            rows.append(rec)
        elif bad is not None:
            bad.append(str(f))
    return pd.DataFrame(rows)


def read_markers(out):
    """AMENDMENT_1: {(set, arm, dataset, size, seed, threads)} with a FAIL_MEM (.failmem) or FAIL (.fail) marker."""
    marks = set()
    for f in Path(out).glob("*/*/*"):
        if f.suffix not in (".failmem", ".fail"):
            continue
        m = re.fullmatch(r"(.+)_(\d+)_s(\d+)_t(\d+)", f.stem)
        if m:
            marks.add((f.parent.parent.name, f.parent.name, m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return marks


def expected_problems(a, set_):
    """AMENDMENT_1: the (dataset, size) problems the run plans for this set (manifest + SETS), minus --exclude."""
    if set_ not in SETS:
        return set()
    try:
        jobs = plan_jobs(argparse.Namespace(data=a.data, set=set_, arms=None, datasets=None))
    except Exception:  # noqa: BLE001  (no manifest: fall back to the problems present)
        return set()
    return {(j["dataset"], j["size"]) for j in jobs if j["dataset"] not in (a.exclude or [])}


def per_problem(df, set_, arm, marks=frozenset(), expected=frozenset(), status=None):
    """problem (dataset, size) -> dict(rel, rel_seeds, changed, kind, base_err, n_fit).
    AMENDMENT_1 (status dict given): over the expected problems (plus any present), BASE finished every seed and the
    arm did not, with a FAIL_MEM / FAIL marker on a missing seed -> rel = +inf (changed, a harm, a tail problem);
    no marker -> status["miss"] (INCOMPLETE); BASE not finished but marked -> status["base_fail"] (left out)."""
    b = df[(df.set == set_) & (df.arm == "BASE") & (df.threads == 1)] if len(df) else df
    x = df[(df.set == set_) & (df.arm == arm) & (df.threads == 1)] if len(df) else df
    seeds = SETS[set_]["seeds"]
    m = b.merge(x, on=["dataset", "size", "seed"], suffixes=("_b", "_a")) if len(df) else df
    res = {}
    if status is not None:
        status.update(fail=[], miss=[], base_fail=[])
        probs = set(expected) | ({(d, int(z)) for d, z in zip(b.dataset, b["size"], strict=True)} if len(b) else set())
        for ds, size in sorted(probs):
            bs = set(b[(b.dataset == ds) & (b["size"] == size)].seed) if len(b) else set()
            xs = set(x[(x.dataset == ds) & (x["size"] == size)].seed) if len(x) else set()
            tag = f"{ds}@{size}"
            if not set(seeds) <= bs:
                (status["base_fail"] if any((set_, "BASE", ds, size, s, 1) in marks for s in set(seeds) - bs)
                 else status["miss"]).append(tag)
            elif not set(seeds) <= xs:
                if any((set_, arm, ds, size, s, 1) in marks for s in set(seeds) - xs):
                    g = b[(b.dataset == ds) & (b["size"] == size)]
                    eb = g.err.mean()
                    k = g.kind.iloc[0]
                    res[(ds, size)] = dict(kind=k, base_err=eb, rel=math.inf, rel_seeds=[math.inf], changed=True,
                                           n_fit=int(g.n_fit.iloc[0]), near_zero=eb < NEAR_ZERO[k],
                                           t_ratio_cpu=float("nan"), trees_ratio=float("nan"), failed=True)
                    status["fail"].append(tag)
                else:
                    status["miss"].append(tag)
    for (ds, size), g in (m.groupby(["dataset", "size"]) if len(m) else []):
        if len(g) < len(seeds):
            continue  # a problem counts only when both arms finished every seed (else: status above)
        eb, ea = g.err_b.mean(), g.err_a.mean()
        res[(ds, size)] = dict(kind=g.kind_b.iloc[0], base_err=eb, rel=100 * (ea / eb - 1),
                               rel_seeds=list(100 * (g.err_a.to_numpy() / g.err_b.to_numpy() - 1)),
                               changed=bool((g.pred_sha256_b != g.pred_sha256_a).any()), n_fit=int(g.n_fit_b.iloc[0]),
                               near_zero=eb < NEAR_ZERO[g.kind_b.iloc[0]],
                               t_ratio_cpu=g.fit_cpu_a.sum() / g.fit_cpu_b.sum(), trees_ratio=g.trees_a.sum() / max(1, g.trees_b.sum()))
    return res


def bands(aa_by_set):
    """band per kind = 95th percentile of |rel(A/A)| over the problems of the main and noharm sets (not near zero)."""
    import numpy as np
    vals = {}
    for res in aa_by_set:
        for v in res.values():
            if not v["near_zero"]:
                vals.setdefault(v["kind"], []).append(abs(v["rel"]))
    return {k: float(np.percentile(v, 95)) for k, v in vals.items()}


def decide_scope(res, aa, band, scope, status=None, aa_status=None):
    import numpy as np
    sys.path.insert(0, str(HERE))
    import report_stats as rs
    status, aa_status = status or {}, aa_status or {}
    # AMENDMENT_1: a marked failure of the arm on a near-zero problem still counts as a harm
    nz_fail = [p for p, v in res.items() if v.get("failed") and v["near_zero"]]
    dec = {p: v for p, v in res.items() if v["changed"] and not v["near_zero"]}
    rel = np.array([v["rel"] for v in dec.values()])
    rel = np.where(np.isinf(rel), 1e9, rel)  # +inf (failed) as a huge loss for the rank statistics
    out = dict(n_problems=len(res), n_changed=sum(v["changed"] for v in res.values()), n_decided=len(dec),
               near_zero=[f"{p[0]}@{p[1]}" for p, v in res.items() if v["near_zero"]],
               failed_inf=status.get("fail", []), missing=status.get("miss", []), base_failed=status.get("base_fail", []),
               aa_missing=aa_status.get("miss", []))
    incomplete = bool(status.get("miss")) or bool(aa_status.get("miss"))
    if len(dec) == 0:
        return dict(out, verdict="INCOMPLETE (no verdict)" if incomplete else "NOT DECIDABLE (no changed problem)")
    harm = sum(v["rel"] > band.get(v["kind"], 0.0) for v in dec.values()) + len(nz_fail)
    aaharm = sum(aa[p]["rel"] > band.get(aa[p]["kind"], 0.0) for p in dec if p in aa)
    tail = {f"{p[0]}@{p[1]}": round(v["rel"], 3) for p, v in dec.items()
            if v["rel"] > max(RULES["tail_abs"], RULES["tail_band"] * band.get(v["kind"], 0.0))}
    lo, hi = rs.wilcoxon_ci(rel, 0.90)
    p_worse = rs.wilcoxon_p_less(-rel)  # one-sided signed-rank p for H1 "arm worse" (rel > 0)
    bay = rs.bayes_signrank(rel, rope=0.5)
    kinds = {}
    for k in ("bin", "mc", "reg"):
        r = [v["rel"] for v in dec.values() if v["kind"] == k]
        if r:
            kinds[k] = dict(n=len(r), median=float(np.median(r)), worst=float(max(r)))  # inf = failed
    out.update(median=float(np.median(rel)), mean=float(rel.mean()), worst=float(rel.max()), hl=rs.hodges_lehmann(rel),
               hl_ci90=(lo, hi), p_worse=p_worse, wins=int((rel < 0).sum()), losses=int((rel > 0).sum()), harm=int(harm),
               aaharm=int(aaharm), tail=tail, per_kind=kinds, bayes=bay)
    checks = {}
    if scope in ("main", "fresh"):  # fresh: same rules, reported as descriptive (PREREG 3.3)
        checks["min_decided"] = len(dec) >= RULES["min_decided"]
        checks["M1_median"] = out["median"] <= RULES["med_main"]
        checks["M1_hl_upper"] = hi <= RULES["hl_upper"]
        checks["M2_p_worse"] = p_worse >= RULES["p_worse"]
        checks["M3_harm"] = harm <= aaharm + RULES["harm_extra"]
        checks["M4_tail"] = not tail
        checks["M5_per_kind"] = all(v["median"] <= RULES["med_kind"] for v in kinds.values() if v["n"] >= RULES["min_kind"])
    else:
        checks["H1_median"] = out["median"] <= RULES["med_noharm"]
        checks["H2_harm"] = harm <= aaharm + RULES["harm_extra"]
        checks["H3_tail"] = not tail
    out["checks"] = {k: bool(v) for k, v in checks.items()}
    out["verdict"] = "INCOMPLETE (no verdict)" if incomplete else "PASS" if all(checks.values()) else "FAIL"
    return out


def gates(df):
    """G1: gate set bit-identical across arms; G2: S16K identical at n_fit <= 16384 in main; G3: thread determinism."""
    g = {}
    gs = df[df.set == "gate"]
    if len(gs):
        piv = gs.pivot_table(index=["dataset", "size", "seed"], columns="arm", values="pred_sha256", aggfunc="first")
        g["G1_gate_identical"] = bool(piv.nunique(axis=1).eq(1).all()) and not piv.isna().any().any()
        g["G1_problems"] = int(len(piv))
    m = df[(df.set == "main") & (df.threads == 1)]
    if len(m):
        small = m[(m.n_fit <= 16384) & m.arm.isin(["BASE", "S16K"])]
        piv = small.pivot_table(index=["dataset", "size", "seed"], columns="arm", values="pred_sha256", aggfunc="first")
        g["G2_S16K_identical_small"] = (bool(piv.nunique(axis=1).eq(1).all()) and not piv.isna().any().any()
                                        and piv.shape[1] == 2) if len(piv) else None  # AMENDMENT_1: missing != identical
    t = df[df.set == "timing"]
    if len(t):
        piv = t.pivot_table(index=["arm", "dataset", "size", "seed"], columns="threads", values="pred_sha256", aggfunc="first")
        g["G3_thread_identical"] = bool(piv.nunique(axis=1).eq(1).all()) and not piv.isna().any().any()
    return g


def speed(df, marks=frozenset(), expected=frozenset()):
    """T ratios over the problems both arms finished (paired). AMENDMENT_1: per key, missing (no result, no marker:
    INCOMPLETE) and failed (marker: the T check fails) problems of the planned timing set are listed."""
    t = df[df.set == "timing"] if len(df) else df
    out = {}
    if len(t) or expected:
        for th in (1, 4):
            for scope, sizes in (("main", [24000, 48000, 72000]), ("noharm", [200000])):
                exp = {p for p in expected if p[1] in sizes}
                have = {arm: {(d, int(z)) for d, z, th_, a_ in zip(t.dataset, t["size"], t.threads, t.arm, strict=True)
                              if th_ == th and a_ == arm} if len(t) else set() for arm in ("BASE", "S16K", "S8K")}
                for arm in ("S16K", "S8K"):
                    miss, fail = [], []
                    for p in sorted(exp):
                        for a_ in ("BASE", arm):
                            if p not in have[a_]:
                                (fail if ("timing", a_, p[0], p[1], 0, th) in marks else miss).append(f"{a_}:{p[0]}@{p[1]}")
                    out[f"{arm}_t{th}_{scope}_status"] = dict(missing=miss, failed=fail)
    for th in (1, 4):
        for scope, sizes in (("main", [24000, 48000, 72000]), ("noharm", [200000])):
            x = t[(t.threads == th) & t["size"].isin(sizes)]
            b = x[x.arm == "BASE"].set_index(["dataset", "size"])
            for arm in ("S16K", "S8K"):
                a = x[x.arm == arm].set_index(["dataset", "size"])
                common = b.index.intersection(a.index)
                if len(common):
                    out[f"{arm}_t{th}_{scope}"] = dict(n=len(common), ratio=float(a.loc[common].fit_wall.sum() / b.loc[common].fit_wall.sum()),
                                                       median=float((a.loc[common].fit_wall / b.loc[common].fit_wall).median()))
    return out


def summarize(a):
    import pandas as pd
    bad = []
    df = read_all(a.out, bad)
    marks = read_markers(a.out)
    if df.empty:
        print("no results")
        return
    if a.exclude:  # PREREG 6.6 subsets (e.g. without the C pools, without the simulated sources)
        df = df[~df.dataset.isin(a.exclude)]
        marks = {m for m in marks if m[2] not in a.exclude}
    # AMENDMENT_1: expected problems from the plan (the manifest of --data), so an arm without results is not dropped
    present = set(df.set)
    scopes = [s for s in ("main", "noharm", "fresh") if s in present]
    exp = {s: expected_problems(a, s) for s in scopes + (["timing"] if {"main", "noharm"} & present else [])}
    rep = dict(gates=gates(df), speed=speed(df, marks, exp.get("timing", set())), arms={},
               unreadable=bad, markers=len(marks))
    st = {(arm, s): {} for arm in ("BASE_AA", "S16K", "S8K") for s in scopes}
    pp = {(arm, s): per_problem(df, s, arm, marks, exp[s], st[(arm, s)]) for arm in ("BASE_AA", "S16K", "S8K")
          for s in scopes}
    aa = {s: {p: v for p, v in pp[("BASE_AA", s)].items() if not v.get("failed")} for s in scopes}
    band = bands(aa.values())
    rep["band"] = band
    for arm in ("BASE_AA", "S16K", "S8K"):
        rep["arms"][arm] = {s: decide_scope(pp[(arm, s)], aa[s], band, s, st[(arm, s)], st[("BASE_AA", s)])
                            for s in scopes}
        rep["arms"][arm]["cpu_ratio_quality_runs"] = {  # per-problem ratio, both arms finished (paired)
            s: float(pd.Series([v["t_ratio_cpu"] for v in pp[(arm, s)].values() if not v.get("failed")]).median())
            for s in scopes}
    sp = rep["speed"]
    incomplete = []
    for arm in ("S16K", "S8K"):
        s = rep["arms"][arm]
        st1, st4 = sp.get(f"{arm}_t1_main_status", {}), sp.get(f"{arm}_t4_main_status", {})
        s["speed_checks"] = {
            "T1_main_1thread": not st1.get("failed") and sp.get(f"{arm}_t1_main", {}).get("ratio", math.inf) <= RULES[f"t1_{arm}"],
            "T2_main_4threads": not st4.get("failed") and sp.get(f"{arm}_t4_main", {}).get("ratio", math.inf) <= RULES["t4"]}
        incomplete += [f"{arm} timing ({k})" for k, st in (("t1", st1), ("t4", st4)) if st.get("missing")]
        incomplete += [f"{arm} {sc}" for sc in ("main", "noharm") if str(s.get(sc, {}).get("verdict", "")).startswith("INCOMPLETE")]
    incomplete += [k for k, v in rep["gates"].items() if k.startswith("G") and not k.endswith("_problems") and v is None]
    rep["incomplete"] = incomplete

    def ok(arm):
        return (all(v for k, v in rep["gates"].items() if k.startswith("G") and isinstance(v, bool))
                and rep["arms"][arm].get("main", {}).get("verdict") == "PASS"
                and rep["arms"][arm].get("noharm", {}).get("verdict") == "PASS"
                and all(rep["arms"][arm]["speed_checks"].values()))
    s16, s8 = ok("S16K"), ok("S8K")
    r8 = sp.get("S8K_t1_main", {}).get("ratio", math.inf) / max(1e-9, sp.get("S16K_t1_main", {}).get("ratio", math.inf))
    if incomplete:
        rep["decision"] = f"INCOMPLETE (no verdict): {incomplete}"
    elif not s16:
        rep["decision"] = "no change (S16K fails" + ("; S8K passes: anomaly, analyse" if s8 else "") + ")"
    elif s8 and r8 <= RULES["s8k_vs_s16k"]:
        rep["decision"] = f"promote 8192 to the TabArena gate (S8K passes, time {r8:.2f}x S16K)"
    else:
        rep["decision"] = "promote 16384 to the TabArena gate"
    txt = json.dumps(rep, indent=1, default=str)
    print(txt)
    if a.md:
        Path(a.md).write_text("# OSR summary (run_osr.py summarize)\n\n```\n" + txt + "\n```\n")


def check_gate(a):
    """Exit 0 only if every gate-set problem exists for every arm and all arms are bit-identical to BASE."""
    df = read_all(a.out)
    g = df[df.set == a.set] if len(df) else df
    if g.empty:
        print("gate: no results")
        return 1
    piv = g.pivot_table(index=["dataset", "size", "seed"], columns="arm", values="pred_sha256", aggfunc="first")
    tr = g.pivot_table(index=["dataset", "size", "seed"], columns="arm", values="trees", aggfunc="first")
    bad = piv[piv.isna().any(axis=1) | (piv.nunique(axis=1) > 1) | (tr.nunique(axis=1) > 1)]
    print(f"gate ({a.set}): {len(piv)} problems x {piv.shape[1]} arms; not identical / missing: {len(bad)}")
    if len(bad):
        print(bad.to_string())
    return 0 if len(bad) == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--set", default="adhoc")
    o.add_argument("--arm", required=True, choices=list(ARMS))
    o.add_argument("--dataset", required=True)
    o.add_argument("--size", type=int, required=True)
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--threads", type=int, required=True)
    o.add_argument("--data", required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--max-rounds", type=int, default=None, help="smoke / probe only; the record is marked")
    r = sub.add_parser("run")
    r.add_argument("--set", required=True, choices=list(SETS))
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--arms", nargs="*")
    r.add_argument("--datasets", nargs="*")
    r.add_argument("--cap-mb", type=int, default=3500)
    r.add_argument("--max-load", type=float, default=12.0)
    r.add_argument("--min-free", type=int, default=25)
    r.add_argument("--wait-s", type=float, default=30.0)
    r.add_argument("--nice", type=int, default=0)
    r.add_argument("--max-rounds", type=int, default=None)
    r.add_argument("--retry-failmem", action="store_true")
    r.add_argument("--dry", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--md", default=None)
    s.add_argument("--exclude", nargs="*", default=[], help="datasets left out (reported subsets, PREREG 6.6)")
    c = sub.add_parser("check-gate")
    c.add_argument("--out", required=True)
    c.add_argument("--set", default="gate")
    a = ap.parse_args(argv)
    if a.cmd == "check-gate":
        sys.exit(check_gate(a))
    if a.cmd == "one":
        run_one(a)
    elif a.cmd == "run":
        sys.exit(run_driver(a))
    else:
        summarize(a)


if __name__ == "__main__":
    main()
