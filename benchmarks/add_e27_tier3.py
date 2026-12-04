"""E27 stage-2 set, tier 3 (owner, 2026-12-02).

`select_e27_set.py` left the 501-1000 row stratum nearly empty (binary 0/6, regression 0/6,
multiclass 1/3). The owner allowed filling it from E26's confirmation set (`e26_set.json`):
- only that stratum, and only up to the quota;
- datasets already in E27's set (by fingerprint n, p, k) are skipped;
- if E26 has more than the room left, a random order with seed 27 picks.

Writes `e27_set.json` in place, marking added rows `tier_used = 3`. Idempotent.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from select_e27_set import QUOTA, SEED

HERE = Path(__file__).resolve().parent
STRATUM = "501-1000"


def main() -> None:
    p27 = HERE / "e27_set.json"
    d27 = json.loads(p27.read_text())
    d26 = json.loads((HERE / "e26_set.json").read_text())
    chosen = [c for c in d27["chosen"] if c["row"].get("tier_used") != 3]
    fps = {tuple(c["row"]["fp"]) for c in chosen}
    rng = random.Random(SEED)
    added = []
    for kind in QUOTA:
        have = sum(1 for c in chosen if c["kind"] == kind and c["row"]["stratum"] == STRATUM)
        pool = [c for c in d26["chosen"] if c["kind"] == kind and c["row"]["stratum"] == STRATUM
                and tuple(c["row"]["fp"]) not in fps]
        rng.shuffle(pool)
        for c in pool[: max(0, QUOTA[kind][STRATUM] - have)]:
            row = {**c["row"], "tier_used": 3}
            added.append({**c, "src": f"{row['source']} tier 3 (E26 confirmation)", "row": row})
    chosen += added
    for i, c in enumerate(chosen):
        c["idx"] = i
        c["row"]["idx"] = i
    d27["chosen"] = chosen
    d27["quotas"] = {f"{k} {s}": f"{sum(1 for c in chosen if c['kind'] == k and c['row']['stratum'] == s)}/{q}"
                     for k in QUOTA for s, q in QUOTA[k].items()}
    p27.write_text(json.dumps(d27, indent=1, default=str))
    print(f"added {len(added)}: " + ", ".join(f"{c['kind']}:{c['name']}" for c in added))
    print(f"{len(chosen)} chosen; quotas: {d27['quotas']}")


if __name__ == "__main__":
    main()
