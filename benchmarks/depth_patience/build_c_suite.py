"""Task DP confirmation set C_dev (PREREG §2.2), built by rule from the miter-dev inventory.

    python build_c_suite.py MITER_DEV_DIR   # exp/miter-dev benchmarks/miter_dev (inventory.csv, entries.json)

Writes dp_suite.json here = the frozen miter-dev v1 problems (roles suite / pilot, unchanged) plus role "conf":
every inventory dataset that loaded without error, is not a BeyondArena duplicate and is not used in v1, in
natural form (3 outer folds, seed = pid = 1000 + inventory index i), with its n_fit bucket.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EDGES = [(0, 1000, "<1k"), (1000, 5000, "1k-5k"), (5000, 20000, "5k-20k"), (20000, 100000, "20k-100k"),
         (100000, 10**12, ">=100k")]


def n_fit(n):
    pool = min(n, 25000) * 2 / 3
    return pool * 4 / 5 if pool <= 500 else pool * 7 / 8


def main(src):
    src = Path(src)
    v1 = json.loads((HERE / "miter_dev_v1.json").read_text())
    inv = pd.read_csv(src / "inventory.csv")
    entries = {e["name"]: e for e in json.loads((src / "entries.json").read_text())}
    used = {p["name"] for p in v1["problems"]}
    ok = inv[(inv.error.isna() | (inv.error == "")) & ~inv.ba_dup.astype(bool) & ~inv.name.isin(used)]
    conf = []
    for _, r in ok.sort_values("i").iterrows():
        nf = n_fit(int(r.n))
        conf.append({"role": "conf", "form": "natural", "name": r["name"], "kind": r.kind, "n_src": int(r.n),
                     "bucket": next(lbl for lo, hi, lbl in EDGES if lo <= nf < hi), "outer_folds": 3,
                     "pid": 1000 + int(r.i), "entry": entries[r["name"]]})
    out = dict(v1, version="DP suite = miter-dev v1 + C_dev", problems=v1["problems"] + conf)
    txt = json.dumps(out, indent=1, sort_keys=True)
    (HERE / "dp_suite.json").write_text(txt)
    print(len(conf), "conf problems;", pd.Series([c["bucket"] for c in conf]).value_counts().to_dict(),
          "sha256", hashlib.sha256(txt.encode()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1])
