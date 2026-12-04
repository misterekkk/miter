# ruff: noqa  (experiment script, kept as run)
"""Letter diagnosis (task K step 2): one process, fits of one arm on miter-dev letter (pilot pid 13).

    python letter_diag.py ARM_JSON --draws 0 --children 0,1,2 --out file.jsonl [--pid 13] [--curve N]

ARM_JSON: {"name":..., "params": {...miter params...}, "env": {...}} (env must be set by the caller
before python starts when it is read at process start; we set os.environ before importing miter).
Default (no --curve): the runner's protocol (n_estimators 10000, lr 0.05, adaptive ES on the child's
held-out fold). With --curve N: no early stopping, N rounds, val curve recorded, test loss on a grid of
prefixes; the adaptive stop is simulated offline from the val curve.
"""
import json, os, sys, time
import numpy as np

a = sys.argv
arm = json.loads(a[1])
for k, v in arm.get("env", {}).items():
    os.environ[k] = v
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("MITER_DEV_RAW", os.environ.get("MC1_RAW", ""))
import run_dev as r  # noqa: E402
import miter  # noqa: E402

def opt(name, default):
    return a[a.index(name) + 1] if name in a else default

pid = int(opt("--pid", 13))
draws = [int(x) for x in opt("--draws", "0").split(",")]
children = opt("--children", "all")
curve = int(opt("--curve", 0))
out = opt("--out", None)
prob = next(p for p in r.SUITE["problems"] if p["pid"] == pid)
X, y, kind = r._load(prob["entry"])
K = int(y.max()) + 1
splits = r._outer(prob, X, y, kind)

def ll(yt, p):
    q = np.clip(p[np.arange(len(yt)), yt], 1e-15, 1.0)
    return float(-np.mean(np.log(q)))

def pad(m, p, n):
    if p.shape[1] < K:
        full = np.full((n, K), 1e-15)
        full[:, np.asarray(m.classes_, dtype=int)] = p
        p = full / full.sum(1, keepdims=True)
    return p

E24 = "--e24" in a  # E24 dev protocol: full data, StratifiedKFold(5, rs 42), 20% val (rs 0), library defaults (ES 50)
if E24:
    from sklearn.model_selection import StratifiedKFold, train_test_split
    e24 = []
    for tri, tei in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        aa, bb = train_test_split(tri, test_size=0.2, random_state=0, stratify=y[tri])
        e24.append((aa, bb, tei))
for d in draws:
    if E24:
        kids, te = [(e24[d][0], e24[d][1])], e24[d][2]
    else:
        pool, te = splits[d]
        kids = r._children(np.asarray(pool), y, kind, seed=1000 * prob["pid"] + d)
    idx = range(len(kids)) if children == "all" else [int(c) for c in children.split(",")]
    for j in idx:
        tr, va = kids[j]
        seed = d if E24 else 1000 * d + j
        params = (dict(n_jobs=1, random_state=seed) if E24 else
                  dict(n_jobs=1, random_state=seed, n_estimators=10000, learning_rate=0.05,
                       early_stopping_rounds="adaptive"))
        params.update(arm.get("params", {}))
        if curve:
            params.update(n_estimators=curve, early_stopping_rounds=None)
        m = miter.MiterClassifier(**params)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
        fit_s = time.perf_counter() - t0
        mod = m._model
        rec = dict(arm=arm["name"], proto="e24" if E24 else "dev", pid=pid, draw=d, child=j, n_tr=len(tr), n_va=len(va), n_te=len(te),
                   fit_s=round(fit_s, 2), best_iter=int(m.best_iteration_), n_rounds=int(mod.n_rounds),
                   trees_stored=int(mod.n_trees), shared=bool(mod.shared_rounds))
        p = pad(m, m.predict_proba(X.iloc[te]), len(te))
        rec["test_ll"] = ll(y[te], p)
        pred = p.argmax(1)
        rec["test_err"] = float(np.mean(pred != y[te]))
        # per-class error (recall miss rate)
        rec["class_err"] = [round(float(np.mean(pred[y[te] == c] != c)), 4) if np.any(y[te] == c) else None for c in range(K)]
        if curve:
            params.update(n_estimators=curve, early_stopping_rounds=None)
        m = miter.MiterClassifier(**params)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])])
        fit_s = time.perf_counter() - t0
        mod = m._model
        rec = dict(arm=arm["name"], proto="e24" if E24 else "dev", pid=pid, draw=d, child=j, n_tr=len(tr), n_va=len(va), n_te=len(te),
                   fit_s=round(fit_s, 2), best_iter=int(m.best_iteration_), n_rounds=int(mod.n_rounds),
                   trees_stored=int(mod.n_trees), shared=bool(mod.shared_rounds))
        p = pad(m, m.predict_proba(X.iloc[te]), len(te))
        rec["test_ll"] = ll(y[te], p)
        pred = p.argmax(1)
        rec["test_err"] = float(np.mean(pred != y[te]))
        # per-class error (recall miss rate)
        rec["class_err"] = [round(float(np.mean(pred[y[te] == c] != c)), 4) if np.any(y[te] == c) else None for c in range(K)]
        if curve:
            from miter.booster import adaptive_early_stopping  # type: ignore
            rounds, rate, off = (50, 0.0, 0) if E24 else adaptive_early_stopping(len(tr))
            rounds = int(arm.get("sim_patience", rounds))
            vl = list(m.val_loss_)
            best, bi, since, stop = np.inf, 0, 0, len(vl)
            for t, v in enumerate(vl):
                if v < best - 1e-12:
                    best, bi, since = v, t + 1, 0
                else:
                    since += 1
                    pat = max(rounds, int(max(0.0, round(rate * (bi - 1) + off))))
                    if since >= pat:
                        stop = t + 1
                        break
            rec["sim_best_iter"], rec["sim_stop"] = bi, stop
            rec["val_curve"] = [round(v, 5) for v in vl[::10]]
            grid = sorted(set([g for g in list(range(10, curve + 1, 10 if curve <= 500 else 25)) + [bi] if g >= 1]))
            tl = []
            for g in grid:
                q = pad(m, m.predict_proba(X.iloc[te], num_iteration=g), len(te))
                tl.append((g, round(ll(y[te], q), 5)))
            rec["test_curve"] = tl
            g_best = min(tl, key=lambda z: z[1])
            rec["oracle_iter"], rec["oracle_test_ll"] = g_best
            rec["test_ll_at_sim"] = dict(tl)[bi]
            rec["train_curve"] = [round(v, 5) for v in list(m.train_loss_)[::10]]
        print(json.dumps({k: v for k, v in rec.items() if k not in ("val_curve", "test_curve", "train_curve", "class_err")}), flush=True)
        if out:
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
