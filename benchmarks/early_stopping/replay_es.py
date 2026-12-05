"""ES audit replay (PREREG §6.3): recompute every arm's chosen rounds from the stored arrays (curves, per-row
grid losses) with es_rules and compare with (a) the rounds stored at run time and (b) best_json of the arm CSVs.
Any mismatch is printed; the summary must not be used if AUDIT_FAIL. (Exploratory rules can be replayed later on the
stored 500-row test subset: c{j}_T on the grid for gated children, c{j}_Tb at the base round for every child.)

    ES_RAW=... python replay_es.py audit --role suite --copy LOG
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_rules as R  # noqa: E402

RAW = Path(os.environ.get("ES_RAW", HERE / "raw"))


def _adaptive(n_fit):
    rounds = 300 if n_fit <= 10000 else max(20, round(300 * 10000 / n_fit))
    return int(rounds), 0.3, 20


def recompute(z):
    meta = json.loads(str(z["meta"]))
    kind, G = meta["kind"], z["G"]
    n = len(meta["gated"])
    vls = [z[f"c{j}_vl"] for j in range(n)]
    ads = [_adaptive(nf) for nf in meta["n_fit"]]
    gj = [j for j in range(n) if meta["gated"][j]]
    pool_t = R.pool_pick([vls[j] for j in gj], ads[gj[0]]) if gj else None
    out = {}
    for a in meta["arms"]:
        ts = []
        for j in range(n):
            L = z[f"c{j}_L"] if f"c{j}_L" in z.files else None
            Gj = G[G <= len(vls[j])]
            t, _ = R.choose(a, kind, vls[j], meta["n_va"][j], meta["mino"][j], ads[j], L, Gj,
                            seed=1000 * meta["pid"] + 100 * meta["split"] + j, pool_t=pool_t)
            ts.append(int(t))
        out[a] = ts
    return meta, out


def cmd_audit(role, copy):
    bad = n = 0
    for f in sorted((RAW / role / f"arrays_{copy}").glob("*.npz")):
        z = np.load(f)
        meta, out = recompute(z)
        stored = z["chosen"]
        for i, a in enumerate(meta["arms"]):
            n += 1
            csv_f = RAW / role / f"{copy}_{a}" / f"{meta['pid']}_s{meta['split']}.csv"
            with csv_f.open() as fh:
                row = next(csv.DictReader(fh))
            ok = out[a] == stored[i].tolist() == json.loads(row["best_json"])
            if not ok:
                bad += 1
                print(f"MISMATCH {f.name} {a}: replay {out[a]} stored {stored[i].tolist()} csv {row['best_json']}")
        if meta["base"] != out["ES_BASE"]:
            bad += 1
            print(f"MISMATCH {f.name} base {meta['base']} vs {out['ES_BASE']}")
    print(f"AUDIT_PASS {n} arm-splits" if bad == 0 else f"AUDIT_FAIL {bad}/{n}")
    return bad


if __name__ == "__main__":
    a = sys.argv
    role = a[a.index("--role") + 1] if "--role" in a else "suite"
    copy = a[a.index("--copy") + 1] if "--copy" in a else "LOG"
    if a[1] == "audit":
        sys.exit(cmd_audit(role, copy))
