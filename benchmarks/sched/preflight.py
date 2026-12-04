"""Pre-flight check for exclusive `timing` jobs: is the machine quiet enough to time anything?

`check(cfg)` returns None (go) or a reason string (wait). Two tests, both must pass:
  1. no known benchmark process runs (command-line substrings, `patterns`);
  2. the whole machine is idle: CPU idle >= `min_idle_pct` over a 1 s `top` sample (our own jobs do not
     run at that moment: a timing job is started only when nothing else of ours runs).
cfg (job file key "preflight"): {"patterns": [...], "min_idle_pct": 85, "enabled": true}.
Probes are injectable for the tests.
"""
from __future__ import annotations

import os
import re
import subprocess

DEFAULT_PATTERNS = ["q/pool.py", "run_dev.py", "run_tabarena", "run_ba_tuned", "calib.py",
                    "autogluon", "catboost_ablation", "bench_exp_", "bench_m", "pytest", "cmake --build",
                    "ninja", "clang++", "c++ "]


def idle_pct():
    o = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"], capture_output=True, text=True).stdout
    m = re.findall(r"CPU usage:.*?([\d.]+)% idle", o)
    return float(m[-1]) if m else 0.0


def ps_commands():
    return subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout.splitlines()


def check(cfg=None, ps_fn=ps_commands, idle_fn=idle_pct, me=None):
    cfg = cfg or {}
    if not cfg.get("enabled", True):
        return None
    me = str(os.getpid() if me is None else me)
    pats = cfg.get("patterns", DEFAULT_PATTERNS)
    for line in ps_fn():
        pid, _, cmd = line.strip().partition(" ")
        if pid == me or "preflight" in cmd:
            continue
        for p in pats:
            if p in cmd and "grep" not in cmd and "tail -" not in cmd:
                return f"benchmark process running: {cmd.strip()[:120]}"
    idle = idle_fn()
    if idle < cfg.get("min_idle_pct", 85):
        return f"machine busy: CPU idle {idle:.0f}% < {cfg.get('min_idle_pct', 85)}%"
    return None
