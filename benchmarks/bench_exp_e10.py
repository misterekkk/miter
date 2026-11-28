"""E10: CatBoost-style noise in split selection (results/exp_e10_random_strength_prereg.md).

Runs with bench_exp_e8.py (arm RS1 on sets conf and heldout; D0 there is E8's). This file applies
the E10 rules to those results.

Usage:
    .venv/bin/python benchmarks/bench_exp_e8.py run --set conf --arms RS1 --shard 0 --nshards 3
    .venv/bin/python benchmarks/bench_exp_e10.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_e8 import RAW_DIR  # noqa: E402
from bench_exp_e9 import cmd_summarize  # noqa: E402

if __name__ == "__main__":
    for set_name in ("conf", "heldout"):
        cmd_summarize("RS1", "D0", RAW_DIR / set_name, f"E10 [{set_name}]")
