# ruff: noqa  (experiment script, kept as run)
"""Task K: miter-dev v1 (unchanged, same pids) + extra K = 3 problems (role 'xk3', pids from 200).

Extra K = 3 problems: every K = 3 dataset of the miter-dev inventory (E24a-E28 pools) that is not in
v1's suite; natural form (3-fold outer, seed = pid, as v1); Interest_Rate (25,000 rows) gives only
subsampled problems (500 / 1,000 / 3,000 train rows, 3 draws, test cap 20k) as v1's 'sub' form.
Written once; its sha256 is recorded in notes/mc_one_system/PREREG.md.
"""
import hashlib, json, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
DEV = Path(os.environ["MITER_DEV_DIR"])  # exp/miter-dev benchmarks/miter_dev (entries.json, inventory.csv)
v1 = json.loads((HERE / "miter_dev_v1.json").read_text())
entries = {e["name"]: e for e in json.loads((DEV / "entries.json").read_text())}
import csv
inv = [r for r in csv.DictReader(open(DEV / "inventory.csv")) if r["kind"] == "mc" and r["k"] == "3"]
in_suite = {p["name"] for p in v1["problems"]}
extra, pid = [], 200
for r in sorted(inv, key=lambda r: r["name"].lower()):
    if r["name"] in in_suite:
        continue
    n = int(r["n"])
    b = "<=1k" if n <= 1000 else ("1k-10k" if n <= 10000 else ">10k")
    if n < 13000:  # as v1: a source used for subsampled problems is not also a natural one
      extra.append({"role": "xk3", "form": "natural", "name": r["name"], "kind": "mc", "n_src": n, "bin": b,
                  "outer_folds": 3, "entry": entries[r["name"]], "pid": pid}); pid += 1
    else:
        for s in (500, 1000, 3000):
            extra.append({"role": "xk3", "form": "sub", "name": r["name"], "kind": "mc", "n_src": n, "n_train": s,
                          "n_test_cap": 20000, "draws": 3, "entry": entries[r["name"]], "pid": pid}); pid += 1
out = dict(v1); out["version"] = "miter-dev v1 + task K extra K=3 (mc1)"; out["problems"] = v1["problems"] + extra
txt = json.dumps(out, indent=1, sort_keys=True)
(HERE / "mc1_suite.json").write_text(txt)
print(hashlib.sha256(txt.encode()).hexdigest())
for e in extra: print(e["pid"], e["name"], e["form"], e["n_src"], e.get("n_train", ""))
