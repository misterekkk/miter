"""Task K: the problems on which SH_CAP30K is judged (fixed before the run).

A K >= 4 suite problem is 'capped' when, in miter-dev's BASE run (raw/suite/BASE/<pid>_s<k>.csv of
exp/miter-dev; column `trees` = median best iteration of the split's children), the median over its
splits of `trees` is >= 99% of the runner's cap (10,000).

    DEV_RAW=<miter_dev raw dir> MC1_SUITE=mc1_suite.json python capped_set.py
"""
import glob
import json
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
suite = json.loads((HERE / os.environ.get("MC1_SUITE", "mc1_suite.json")).read_text())
k4 = {p["pid"]: p["name"] for p in suite["problems"]
      if p["role"] == "suite" and p["kind"] == "mc" and int(p["entry"]["row"].get("k") or 0) >= 4}
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(os.environ["DEV_RAW"], "suite", "BASE", "*.csv"))])
med = df[df.pid.isin(list(k4))].groupby("pid").trees.median()
capped = sorted(int(p) for p in med.index if med[p] >= 0.99 * 10000)
for p in sorted(k4):
    print(p, k4[p], med.get(p), "CAPPED" if p in capped else "")
print("CAPPED", ",".join(map(str, capped)))
