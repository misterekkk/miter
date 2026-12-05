"""Build lvl_suite.json from the frozen miter-dev v1 suite (miter_dev_v1.json here, sha256 d66a8478..., role
"suite"): the binary and multiclass problems whose outer training pool has
- <= 1,000 rows -> role "sbsm" (primary; the same 33 problems as UGAIN's ug_suite.json): subsampled problems with
  n_train <= 1000, natural problems (3-fold outer) with n_src <= 1500;
- 1,001-5,000 rows -> role "mid" (secondary check): subsampled n_train in (1000, 5000], natural pool
  round(2 n_src / 3) in (1000, 5000].
Fixed rule, no outcome used. The chosen problems keep their pid, entry and protocol.

    python build_lvl_suite.py            # writes lvl_suite.json and prints the table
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
    small = (p["form"] == "sub" and p["n_train"] <= 1000) or (p["form"] == "natural" and p["n_src"] <= 1500)
    if small or pool <= 5000:
        q = dict(p)
        q["role"] = "sbsm" if small else "mid"
        out.append(q)
        print(q["role"], p["pid"], p["kind"], p["form"], pool, p["name"])
(HERE / "lvl_suite.json").write_text(json.dumps({"problems": out}, indent=1, sort_keys=True) + "\n")
print(len(out), "problems:", sum(q["role"] == "sbsm" for q in out), "sbsm,", sum(q["role"] == "mid" for q in out), "mid")
