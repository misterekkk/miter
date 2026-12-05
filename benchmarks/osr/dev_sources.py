"""OSR main set from miter-dev: the sources of miter-dev v1 (suite + pilot) and of the C pools (C_dev, C_L) whose
source is large enough, loaded by the SAME loaders with the 25k row cap raised (owner, 2026-12-05).

    python dev_sources.py list  DP_SUITE.json CL_DIR            # which sources qualify (metadata n_meta), per type
    python dev_sources.py cache DP_SUITE.json CL_DIR CACHE NAME  # one source -> CACHE/<name>.pkl + .json (load check)

Loaders: miter-dev's (`run_dev.py _load_source` -> `bench_exp_e26._load`, loaders e25 / e24a / e26 in $BENCH), with
`e26_sources.MAX_ROWS` / `e24a_sources.MAX_ROWS` / e22's `max_rows` raised from 25,000 to CAP = 1,000,000 (their own
`_cap_rows`, rng 42, picks the rows above the cap). C_L (albert, Buzzinsocialmedia_Twitter, Yolanda, hls4ml): DP's
frozen parquet files (test + pool, prep_large.py). Nothing else is changed in a loader.

Qualification (PREREG §3.1): a size s is available for a source when its loaded rows >= s + 20,000 (miter-dev's test
cap); a source enters M if 12,000 is available. Synthetic / simulated sources are kept (they are miter-dev members).
Speed-set sources (taxi = C_S) are left out: they motivated the hypothesis.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

CAP, TEST_CAP = 1_000_000, 20_000
SIZES_M, SIZES_H = [12_000, 24_000, 48_000, 72_000], [120_000, 200_000]
CL_KIND = {"bin": "clf", "mc": "mc", "reg": "reg"}


def safe(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def sources(dp_suite, cl_dir):
    """name -> dict(kind, loader, entry, pid, roles, n_meta, origin)."""
    d = json.loads(Path(dp_suite).read_text())
    out = {}
    for p in sorted(d["problems"], key=lambda q: q["pid"]):
        e = p["entry"]
        r = e.get("row", {})
        s = out.setdefault(e["name"], dict(kind=p["kind"], loader=e.get("loader"), entry=e, pid=p["pid"], roles=set(),
                                           n_meta=int(r.get("n_meta") or p.get("n_src") or 0), origin="miter-dev"))
        s["roles"].add(p["role"])
    if cl_dir and Path(cl_dir, "manifest.json").exists():
        man = json.loads(Path(cl_dir, "manifest.json").read_text())["datasets"]
        for name, ent in man.items():
            out[name] = dict(kind=CL_KIND[ent["kind"]], loader="cl_parquet", entry=dict(name=name, dir=str(cl_dir)),
                             pid=None, roles={"C_L"}, n_meta=int(ent["n_test"] + ent["n_pool"]), origin="DP C_L")
    for s in out.values():
        s["roles"] = sorted(s["roles"])
    return out


def sizes_for(n):
    return [s for s in SIZES_M + SIZES_H if n >= s + TEST_CAP]


def cmd_list(dp_suite, cl_dir):
    src = sources(dp_suite, cl_dir)
    q = {k: v for k, v in src.items() if sizes_for(v["n_meta"])}
    for k, v in sorted(q.items(), key=lambda x: (x[1]["kind"], -x[1]["n_meta"])):
        print(f"{v['kind']:4s} {k:40s} n_meta {v['n_meta']:>9,} roles {','.join(v['roles']):8s} loader {v['loader']:10s} "
              f"sizes {[s // 1000 for s in sizes_for(v['n_meta'])]}")
    by = {}
    for v in q.values():
        by[v["kind"]] = by.get(v["kind"], 0) + 1
    print("qualifying sources (metadata):", by, "of", len(src))


def load_source(s):
    if s["loader"] == "cl_parquet":
        import pandas as pd
        import pyarrow.parquet as pq
        root = Path(s["entry"]["dir"])
        man = json.loads((root / "manifest.json").read_text())["datasets"][s["entry"]["name"]]
        t = pd.concat([pq.read_table(root / man["files"][part]["path"]).to_pandas() for part in ("test", "pool")],
                      ignore_index=True)
        y = t["__y"].to_numpy()
        X = t[[c for c in t.columns if not c.startswith("__")]]
        return X, y, s["kind"]
    sys.path.insert(0, os.environ["BENCH"])
    import e24a_sources
    import e26_sources
    e26_sources.MAX_ROWS = CAP
    e24a_sources.MAX_ROWS = CAP
    import bench_exp_e26 as b
    e = s["entry"]
    if e["loader"] == "e25" and e["row"].get("loader") == "e22":
        from e22_loader import load_e22_task_dataset
        X, y, _, kind, _ = load_e22_task_dataset(e["row"]["task_kind"], e["row"]["did"], e["row"]["target"],
                                                 max_rows=CAP, max_features=200)
        return X, y, kind
    return b._load(e)


def cmd_cache(dp_suite, cl_dir, cache, name):
    import pandas as pd
    s = sources(dp_suite, cl_dir)[name]
    X, y, kind = load_source(s)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y)
    y = np.unique(y, return_inverse=True)[1] if kind != "reg" else y.astype(float)  # = run_dev._load
    out = Path(cache)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{safe(name)}.pkl"
    with f.open("wb") as fh:
        pickle.dump((X, y, kind), fh, protocol=5)
    cats = [c for c in X.columns if str(X[c].dtype) in ("category", "object")]
    meta = dict(name=name, kind=kind, pid=s["pid"], roles=s["roles"], origin=s["origin"], loader=s["loader"],
                n=len(y), n_meta=s["n_meta"], p=X.shape[1], p_num=X.shape[1] - len(cats),
                classes=None if kind == "reg" else np.bincount(y).tolist(), sizes=sizes_for(len(y)),
                y_sha256=hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest(),
                pkl_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (out / f"{safe(name)}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("name", "kind", "n", "p", "p_num", "sizes")}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        cmd_list(sys.argv[2], sys.argv[3])
    else:
        cmd_cache(*sys.argv[2:6])
