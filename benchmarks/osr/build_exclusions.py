"""OSR: build the list of datasets that are NOT fresh (PREREG §3.1), once, before the selection.

    python build_exclusions.py OUT.json

Sources (all read-only):
  1. every JSON file named *seen*, *_set*, *suite*, *manifest*, *selection* in benchmarks/ of every local git branch
     (E7..E29 sets and seen lists, miter-dev, depth-patience C / C_L, binning, maxt, ugain, mc suites, ...);
     keys named rejected / suite_log / mc_skipped / log are skipped (those datasets were looked at, never run);
  2. the miter-dev inventory CSV (exp/miter-dev benchmarks/miter_dev/inventory.csv);
  3. TabArena (curated + v0.1) and BeyondArena metadata CSVs ($TABARENA_META, the tabarena package dir) and
     notes/BEYONDARENA_DATASETS.csv;
  4. the 32 held-out datasets of E2 (benchmarks/results/exp_speedups_e2_summary.md), E20's dev/confirmation
     sets (e20_seen.json on exp/e21-oblique-speed is in 1.);
  5. families fixed by hand in this file: the speed set (airlines, higgs, covertype, nyc-taxi, pm10) and the
     DP large set C_L (albert, Buzzinsocialmedia, Yolanda, hls4ml).
Output: {"dids": [...], "names": [...normalised...], "families": [...], "sources": [...]}.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SKIP_KEYS = {"rejected", "suite_log", "mc_skipped", "log", "rejections", "skipped"}
NAME_KEYS = {"name", "dataset", "dataset_name", "openml_dataset_name", "names"}
DID_KEYS = {"did", "dids", "openml_id", "dataset_id", "data_id"}
FILE_RE = re.compile(r"(seen|_set|suite|manifest|selection)[^/]*\.json$", re.I)
HAND_FAMILIES = ["airline", "higgs", "covertype", "covtype", "taxi", "pm10",
                 "albert", "buzzinsocialmedia", "yolanda", "hls4ml"]
DEFAULT_TABARENA_META = ("/Users/kacperpiotrowski/Studia/Projekt/histree/research/.venv_tabarena/lib/python3.12/"
                         "site-packages/tabarena/benchmark/task/metadata")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def family(name: str) -> str:
    """First token of the name (split on - _ . space), digits removed (E19b's rule)."""
    return re.sub(r"\d+", "", re.split(r"[-_. ]", str(name).lower())[0]) or str(name).lower()


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout


def walk(o, dids: set, names: set, key=None):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in SKIP_KEYS:
                continue
            if k == "datasets" and isinstance(v, dict):  # manifests keyed by dataset name
                names.update(v.keys())
            walk(v, dids, names, k)
    elif isinstance(o, list):
        for v in o:
            walk(v, dids, names, key)
    elif key in DID_KEYS and isinstance(o, (int, str)) and str(o).isdigit():
        dids.add(int(o))
    elif key in NAME_KEYS and isinstance(o, str) and o:
        names.add(o)


def main(out: str) -> None:
    dids: set[int] = set()
    names: set[str] = set()
    sources: list[str] = []
    seen_paths: set[str] = set()
    for b in git("for-each-ref", "--format=%(refname:short)", "refs/heads").split():
        for p in git("ls-tree", "-r", "--name-only", b, "benchmarks").splitlines():
            if not FILE_RE.search(p):
                continue
            try:
                txt = git("show", f"{b}:{p}")
                obj = json.loads(txt)
            except Exception:  # noqa: BLE001 (not JSON / unreadable: skipped, listed)
                sources.append(f"UNREADABLE {b}:{p}")
                continue
            key = (p, hash(txt))
            if key in seen_paths:
                continue
            seen_paths.add(key)
            n0 = len(dids) + len(names)
            walk(obj, dids, names)
            sources.append(f"{b}:{p} (+{len(dids) + len(names) - n0})")
    inv = git("show", "exp/miter-dev:benchmarks/miter_dev/inventory.csv")
    for r in csv.DictReader(io.StringIO(inv)):
        names.add(r["name"])
    sources.append("exp/miter-dev:benchmarks/miter_dev/inventory.csv")
    meta = Path(os.environ.get("TABARENA_META", DEFAULT_TABARENA_META))
    for f in [meta / "data/curated_tabarena_dataset_metadata.csv", meta / "sources/data/TabArena-v0.1_tasks_metadata.csv",
              meta / "sources/data/BeyondArena_tasks_metadata.csv", Path(os.environ.get("MITER_MAIN_REPO", "/Users/kacperpiotrowski/Studia/Projekt/miter")) / "notes/BEYONDARENA_DATASETS.csv"]:
        if not f.exists():
            sys.exit(f"missing {f}")
        for r in csv.DictReader(f.open()):
            for c in ("dataset_name", "openml_dataset_name", "name"):
                if r.get(c):
                    names.add(r[c])
            for c in ("dataset_id", "openml_dataset_id", "did", "tid_dataset"):
                if r.get(c, "").isdigit():
                    dids.add(int(r[c]))
        sources.append(str(f))
    e2 = (REPO / "benchmarks/results/exp_speedups_e2_summary.md").read_text()
    part = e2.split("## Per dataset")[1].split("## Verdict")[0]
    for line in part.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 3 and cells[0] not in ("dataset", "---"):
            names.add(cells[0])
    sources.append("benchmarks/results/exp_speedups_e2_summary.md (32 held-out datasets)")
    fams = sorted({family(n) for n in names if len(family(n)) >= 3} | set(HAND_FAMILIES))
    res = dict(dids=sorted(dids), names=sorted({norm(n) for n in names if norm(n)}), families=fams,
               hand_families=HAND_FAMILIES, sources=sources)
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{len(res['dids'])} dids, {len(res['names'])} names, {len(fams)} families, {len(sources)} sources")


if __name__ == "__main__":
    main(sys.argv[1])
