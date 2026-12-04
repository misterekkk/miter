"""Dry-run check: the miter-dev jobs of a job file == the (arm, role, pid) pool.py would still run.

    python compare_pool.py JOBFILE /path/to/q/pool.py
pool.py is imported (read only; its main() is not called).
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from bsched import build, classify, load  # noqa: E402

cfg = load(sys.argv[1])
jobs = [j for j in build(cfg) if j.run == "dev"]
cls = classify(jobs)
mine = {}
for state in ("pending", "running"):
    for j in cls["dev"][state]:
        arm_role, pid = j.group, int(j.id.split("/")[-1].split("-")[0])
        mine[(arm_role.rsplit("-", 1)[0], arm_role.rsplit("-", 1)[1], pid)] = state
spec = importlib.util.spec_from_file_location("pool", sys.argv[2])
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
theirs = {(a, r, p["pid"]) for a, r in pool.ARMS for p in pool.SUITE["problems"] if p["role"] == r and pool.missing(a, r, p)}
print(f"pool.py would run {len(theirs)}; scheduler pending+running {len(mine)}")
print("only pool.py:", sorted(theirs - set(mine))[:10])
print("only scheduler:", sorted(set(mine) - theirs)[:10])
