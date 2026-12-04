"""One scheduler for benchmark runs.

    python bsched.py list   JOBFILE          # dry run: what would run (nothing is started)
    python bsched.py run    JOBFILE [-w N]   # run (restartable: done / failed jobs are skipped)
    python bsched.py status JOBFILE          # counts per run, running jobs, ETA

JOBFILE (JSON; YAML if PyYAML is importable):
    {"state_dir": "...", "workers": 5, "mem_budget_mb": 12000, "min_free_pct": 30,
     "class_limits": {"autogluon": 2}, "vars": {"S": "/path"},
     "runs": [{"adapter": "miter_dev", "python": "${S}/venv/bin/python", "repo": "...", "arms": ["CB"], ...}]}
`${NAME}` is expanded from "vars", then the environment. Adapters: see adapters.py.
Exclusive timing: give a run `"rclass": "timing"`; its jobs run alone (see core.Scheduler._fill).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preflight  # noqa: E402
from adapters import ADAPTERS  # noqa: E402

from core import Scheduler, ps_commands, running_elsewhere  # noqa: E402


def load(path):
    text = Path(path).read_text()
    if str(path).endswith((".yml", ".yaml")):
        import yaml
        cfg = yaml.safe_load(text)
    else:
        cfg = json.loads(text)
    vs = {**os.environ, "SCHED_DIR": str(Path(__file__).resolve().parent),
          **{k: str(v) for k, v in cfg.get("vars", {}).items()}}

    def ex(o):
        if isinstance(o, str):
            return re.sub(r"\$\{(\w+)\}", lambda m: vs.get(m.group(1), m.group(0)), o)
        if isinstance(o, list):
            return [ex(x) for x in o]
        if isinstance(o, dict):
            return {k: ex(v) for k, v in o.items()}
        return o

    return ex(cfg)


def build(cfg):
    jobs = []
    for spec in cfg["runs"]:
        jobs += ADAPTERS[spec["adapter"]](spec)
    ids = [j.id for j in jobs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"duplicate job ids: {sorted(dup)[:5]}")
    return jobs


def classify(jobs, ps_lines=None):
    ps_lines = ps_commands() if ps_lines is None else ps_lines
    out = defaultdict(lambda: defaultdict(list))
    for j in jobs:
        s = "done" if j.is_done() else "failed" if j.is_failed() else "running" if running_elsewhere(j, ps_lines) else "pending"
        out[j.run][s].append(j)
    return out


def events(state):
    p = Path(state) / "events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def eta(cls, ev, workers):
    """Seconds left: pending jobs priced by the mean wall of finished DONE jobs of the same (run, group)
    in the events log, else by their expected_s; divided by the number of workers."""
    walls = defaultdict(list)
    for e in ev:
        if e["status"] == "DONE":
            walls[(e["run"], e["group"])].append(e["wall"])
    tot = 0.0
    for d in cls.values():
        for j in d["pending"]:
            w = walls.get((j.run, j.group))
            tot += sum(w) / len(w) if w else j.expected_s
    return tot / max(workers, 1)


def cmd_list(cfg, jobs, limit):
    cls = classify(jobs)
    pend = sorted([j for d in cls.values() for j in d["pending"]], key=lambda j: (-j.priority, -j.expected_s, j.id))
    print(f"{len(jobs)} jobs: " + ", ".join(f"{r}: " + " ".join(f"{k} {len(v)}" for k, v in d.items()) for r, d in cls.items()))
    print(f"order of the {len(pend)} pending jobs (priority, expected s, cap MB, class, id):")
    for j in pend[:limit]:
        print(f"  {j.priority:5.0f} {j.expected_s:7.0f}s {j.mem_mb:5d} {j.rclass:10s} {j.id}")
    if len(pend) > limit:
        print(f"  ... {len(pend) - limit} more")
    for d in cls.values():
        for j in d["running"]:
            print(f"  running elsewhere (deferred): {j.id}")


def cmd_status(cfg, jobs):
    state = cfg["state_dir"]
    cls = classify(jobs)
    ev = events(state)
    print(f"{time.strftime('%H:%M')}  state {state}")
    for r, d in cls.items():
        n = sum(len(v) for v in d.values())
        done_ev = [e for e in ev if e["run"] == r and e["status"] == "DONE"]
        mean = sum(e["wall"] for e in done_ev) / len(done_ev) if done_ev else float("nan")
        print(f"  {r}: {n} jobs, done {len(d['done'])}, failed {len(d['failed'])}, running {len(d['running'])}, "
              f"pending {len(d['pending'])}; this scheduler finished {len(done_ev)}, mean {mean:.0f}s")
    left = eta(cls, ev, cfg.get("workers", 4))
    print(f"  ETA about {left / 3600:.1f} h ({cfg.get('workers', 4)} workers)")
    for d in cls.values():
        for j in d["running"]:
            print(f"  running: {j.id}")
    fm = [e for e in ev if e["status"] in ("FAIL_MEM", "FAIL")]
    print(f"  events: {len(ev)}, FAIL_MEM {sum(e['status'] == 'FAIL_MEM' for e in ev)}, FAIL {sum(e['status'] == 'FAIL' for e in ev)}")
    for e in fm[-5:]:
        print(f"    {e['status']} {e['id']} {e['wall']:.0f}s peak {e['peak_mb']} MB")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "status"])
    ap.add_argument("jobfile")
    ap.add_argument("-w", "--workers", type=int)
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args(argv)
    cfg = load(a.jobfile)
    if a.workers:
        cfg["workers"] = a.workers
    jobs = build(cfg)
    if a.cmd == "list":
        cmd_list(cfg, jobs, a.limit)
    elif a.cmd == "status":
        cmd_status(cfg, jobs)
    else:
        Scheduler(jobs, cfg["state_dir"], workers=cfg.get("workers", 4), mem_budget_mb=cfg.get("mem_budget_mb", 12000),
                  min_free_pct=cfg.get("min_free_pct", 30), class_limits=cfg.get("class_limits"),
                  preflight_fn=lambda: preflight.check(cfg.get("preflight"))).run()


if __name__ == "__main__":
    main()
