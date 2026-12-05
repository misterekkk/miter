"""Build ug_suite.json: the problems of the frozen miter-dev v1 suite (miter_dev_v1.json here, sha256
d66a8478..., role "suite") that are binary or multiclass and whose outer training pool has <= 1,000 rows:
subsampled problems with n_train <= 1000, natural problems (3-fold outer) with n_src <= 1500. Fixed rule, no
outcome used. The chosen problems keep their pid, entry and protocol; role becomes "sbsm".

    python build_ug_suite.py            # writes ug_suite.json and prints the table
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = json.loads((HERE / "miter_dev_v1.json").read_text())
out = []
for p in src["problems"]:
    if p["role"] != "suite" or p["kind"] not in ("clf", "mc"):
        continue
    pool = p["n_train"] if p["form"] == "sub" else (2 * p["n_src"] + 2) // 3
    if (p["form"] == "sub" and p["n_train"] <= 1000) or (p["form"] == "natural" and p["n_src"] <= 1500):
        q = dict(p)
        q["role"] = "sbsm"
        out.append(q)
        print(p["pid"], p["kind"], p["form"], pool, p["name"])
(HERE / "ug_suite.json").write_text(json.dumps({"problems": out}, indent=1, sort_keys=True) + "\n")
print(len(out), "problems")
