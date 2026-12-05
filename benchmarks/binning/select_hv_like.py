"""Task QB: the hill-valley-like set, chosen by a fixed label-free rule before any QB run on it.

    BENCH=<dir with bench_exp_e26.py and the E22-E28 set files> python select_hv_like.py OUT.json

Candidates: the miter-dev candidate pool (build_suite.py _entries over the E24a-E28 set files), minus the
miter-dev v1 problems (by name) and their families, minus BeyondArena duplicates (inventory.csv ba_dup), minus
load errors. Family = first name token (split on - _ space .), lower case, digits removed.
A candidate qualifies when, on a seeded subsample of min(n, 3000) rows (seed 20261205):
  - at least 8 numeric columns with >= 64 distinct values, and
  - at least half of those switch under the QB rule (occupancy entropy of 64 equal-width linear bins < 0.5).
Qualifying candidates are put in random order (seed 20261205); one per family; the first 6 are taken.
Protocol per chosen dataset: natural (3 outer folds) when n <= 5000, else subsampled with n_train 1000 and
3000 (3 draws each, test capped at 20k), as miter-dev v1.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qb_rule import describe_frame, row_scale_spread  # noqa: E402

BENCH = Path(os.environ["BENCH"])
sys.path.insert(0, str(BENCH))
SEED = 20261205


def family(name: str) -> str:
    return re.sub(r"\d", "", re.split(r"[-_ .]", name.strip().lower())[0])


def main(out: str) -> None:
    import bench_exp_e26 as b
    sys.path.insert(0, os.environ.get("MITER_DEV_SCRIPTS", str(HERE.parent / "miter_dev")))
    from build_suite import (
        _entries,  # exp/miter-dev benchmarks/miter_dev/build_suite.py
    )

    suite = json.loads((HERE / "miter_dev_v1.json").read_text())
    dev_names = {p["name"].strip().lower() for p in suite["problems"]}
    dev_fams = {family(p["name"]) for p in suite["problems"]}
    inv = pd.read_csv(HERE / "inventory.csv")
    ba = set(inv.loc[inv.ba_dup.astype(str) == "True", "name"].str.strip().str.lower())
    rows, entries = [], {}
    for e in _entries():
        nm = e["name"].strip()
        if nm.lower() in dev_names or nm.lower() in ba or family(nm) in dev_fams:
            continue
        try:
            X, y, kind = b._load(e)
        except Exception as ex:  # noqa: BLE001
            print("ERR", nm, type(ex).__name__, flush=True)
            continue
        X = pd.DataFrame(X).reset_index(drop=True)
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(X), size=min(len(X), 3000), replace=False))
        d = describe_frame(X.iloc[idx])
        d64 = d[d.ndist >= 64] if len(d) else d
        r = dict(name=nm, family=family(nm), kind=kind, n=len(X), p=X.shape[1], n_num=len(d), n_num64=len(d64),
                 n_switch=int(d64.switch.sum()) if len(d64) else 0,
                 med_h64=float(d64.h64.median()) if len(d64) else np.nan,
                 row_scale=row_scale_spread(X.iloc[idx]))
        r["qualifies"] = bool(r["n_num64"] >= 8 and r["n_switch"] >= 0.5 * r["n_num64"])
        rows.append(r)
        entries[nm] = e
        print(json.dumps(r), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out).with_suffix(".csv"), index=False)
    q = df[df.qualifies].sample(frac=1.0, random_state=SEED)
    chosen = q.drop_duplicates("family").head(6)
    probs = []
    for i, r in enumerate(chosen.itertuples()):
        e = entries[r.name]
        base = dict(entry=e, kind=r.kind, name=r.name, n_src=int(r.n), role="hv", bin="hv")
        if r.n <= 5000:
            probs.append(dict(base, pid=200 + 10 * i, form="natural", outer_folds=3))
        else:
            for j, nt in enumerate((1000, 3000)):
                probs.append(dict(base, pid=200 + 10 * i + j + 1, form="sub", n_train=nt, draws=3, n_test_cap=20000))
    Path(out).write_text(json.dumps(dict(version="qb-hv-1", seed=SEED, problems=probs), indent=1, default=str))
    print(f"qualify {int(df.qualifies.sum())} of {len(df)}; chosen {list(chosen.name)}")


if __name__ == "__main__":
    main(sys.argv[1])
