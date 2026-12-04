"""Task DP runner for the speed-set protocol (PREREG §2.1-§2.2): speed set S and the large set C_L.

    python run_sdp.py one --data DIR --dataset D --size N --arm ARM --seed K [--threads 4] [--out DIR]
    python run_sdp.py all --data DIR --datasets a,b --sizes 10000,50000,200000 --arms BASE,D8 --seeds 0,1,2

Data: frozen files of bench/speed-set prep_data.py or prep_large.py (manifest.json; size n = first n pool rows,
validation pos % 10 == 9, test = test.parquet). One fit per (dataset, size, arm, seed), no bagging, lr 0.05,
cap 10,000, union patience (as run_dp.py), stopping rules of the arm replayed exactly from val_loss_. Seed =
K + the arm's seed_offset (BASE_AA: + 7). Writes OUT/<dataset>_<size>_<arm>_s<K>.json (one line per rule, the
file's existence = done). `all` runs each job in its own process with a memory cap (FAIL_MEM marker file).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_dp  # noqa: E402  (rule_params, replay, UNION, ARMS)

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT")


def load(data, ds, size):
    import pyarrow.parquet as pq
    root = Path(data)
    ent = json.loads((root / "manifest.json").read_text())["datasets"][ds]
    n = int(size)
    pf = pq.ParquetFile(root / ent["files"]["pool"]["path"])
    rg = pf.metadata.row_group(0).num_rows
    t = pf.read_row_groups(list(range(-(-n // rg)))).to_pandas().iloc[:n]
    te = pq.read_table(root / ent["files"]["test"]["path"]).to_pandas()
    val = np.arange(n) % 10 == 9
    cols = [c for c in t.columns if not c.startswith("__")]
    y = t["__y"].to_numpy()
    X = t[cols]
    return (X[~val].reset_index(drop=True), y[~val], X[val].reset_index(drop=True), y[val],
            te[cols], te["__y"].to_numpy(), ent)


def err(kind, y, p):
    from sklearn.metrics import roc_auc_score
    if kind == "reg":
        return float(np.sqrt(np.mean((p - y) ** 2)) / np.std(y))
    if kind == "bin":
        return 1.0 - float(roc_auc_score(y, p))
    q = np.clip(p[np.arange(len(y)), y], 1e-15, 1.0)
    return float(-np.mean(np.log(q)))


def cmd_one(a):
    out = Path(a.out) / f"{a.dataset}_{a.size}_{a.arm}_s{a.seed}.json"
    if out.exists():
        return
    for k in THREAD_ENV:
        os.environ[k] = str(a.threads)
    arm = run_dp.ARMS[a.arm]
    for k, v in arm.get("env", {}).items():
        os.environ[k] = v
    Xtr, ytr, Xva, yva, Xte, yte, ent = load(a.data, a.dataset, a.size)
    kind = ent["kind"]
    import miter
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    kw = dict(n_jobs=a.threads, random_state=a.seed + int(arm.get("seed_offset", 0)),
              n_estimators=run_dp.MAX_ROUNDS, learning_rate=run_dp.LR, **run_dp.UNION)
    kw.update(arm.get("params", {}))
    m = cls(**kw)
    t0, c0 = time.perf_counter(), time.process_time()
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    vl = list(m.val_loss_)
    b_u, s_u = run_dp.replay(vl, *run_dp.rule_params("union", len(ytr)))
    if b_u != int(m.best_iteration_) or s_u != len(vl):
        raise SystemExit(f"replay mismatch {b_u}/{s_u} vs {m.best_iteration_}/{len(vl)}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rows = []
    for suf, rule in arm["rules"].items():
        b, s = run_dp.replay(vl, *run_dp.rule_params(rule, len(ytr)))
        p = m.predict(Xte, num_iteration=b) if kind == "reg" else m.predict_proba(Xte, num_iteration=b)
        if kind == "bin":
            p = p[:, 1]
        frac = s / max(1, s_u)
        rows.append(dict(dataset=a.dataset, size=int(a.size), n_fit=len(ytr), kind=kind, arm=a.arm + suf, rule=rule,
                         seed=a.seed, err=err(kind, yte, p), best=b, rounds_trained=s, at_cap=b >= 0.99 * run_dp.MAX_ROUNDS,
                         secs=wall * frac, cpu_secs=cpu * frac, secs_union=wall, cpu_union=cpu, threads=a.threads,
                         peak_rss_mb=round(rss / 1e6 if sys.platform == "darwin" else rss / 1e3, 1),
                         load=os.getloadavg()[0], miter=getattr(miter, "__version__", "?")))
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tmp.replace(out)
    for r in rows:
        print(f"DONE {r['dataset']} {r['size']} {r['arm']} s{r['seed']} err={r['err']:.5f} best={r['best']}", flush=True)


def cmd_all(a):
    lim_kb = int(os.environ.get("MITER_DEV_MEM_LIMIT_MB", 3500)) * 1000
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for ds in a.datasets.split(","):
        for size in a.sizes.split(","):
            for arm in a.arms.split(","):
                for seed in a.seeds.split(","):
                    tag = f"{ds}_{size}_{arm}_s{seed}"
                    if (Path(a.out) / f"{tag}.json").exists() or (Path(a.out) / f"{tag}.failmem").exists():
                        continue
                    c = subprocess.Popen([sys.executable, "-W", "ignore", __file__, "one", "--data", a.data, "--dataset", ds,
                                          "--size", size, "--arm", arm, "--seed", seed, "--threads", str(a.threads),
                                          "--out", a.out])
                    peak = 0
                    while c.poll() is None:
                        r = subprocess.run(["ps", "-o", "rss=", "-p", str(c.pid)], capture_output=True, text=True).stdout.strip()
                        peak = max(peak, int(r or 0))
                        if peak > lim_kb:
                            c.kill()
                            c.wait()
                            (Path(a.out) / f"{tag}.failmem").write_text(f"killed at {peak / 1e3:.0f} MB\n")
                            print(f"FAIL_MEM {tag} rss {peak / 1e3:.0f} MB", flush=True)
                            break
                        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    o = sp.add_parser("one")
    for k in ("data", "dataset", "size", "arm"):
        o.add_argument(f"--{k}", required=True)
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--threads", type=int, default=4)
    o.add_argument("--out", default=str(HERE / "raw_s"))
    al = sp.add_parser("all")
    for k in ("data", "datasets", "sizes", "arms", "seeds"):
        al.add_argument(f"--{k}", required=True)
    al.add_argument("--threads", type=int, default=4)
    al.add_argument("--out", default=str(HERE / "raw_s"))
    a = ap.parse_args()
    (cmd_one if a.cmd == "one" else cmd_all)(a)


if __name__ == "__main__":
    main()
