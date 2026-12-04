"""Summarize speed set S runs into markdown.

    python summarize.py RAWDIR [RAWDIR ...] [--out FILE] [--ref miter]

Reads every *.json (one run each) under the given dirs. Cell = median over seeds. Tables: fit time ratio
miter / library by n (per thread count; last column the geometric mean over datasets), predict-time ratio,
error difference (miter - library; relative in % of the library's error), trees (miter / library), 1 -> 4
thread speed-up per method, seeds seen, and the load average the runs saw (S is for a quiet machine only).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
from collections import defaultdict

LIBS = ("lgb", "cb", "xgb")


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.json")):
            for line in open(f):
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def cells(rows, key):
    c = defaultdict(list)
    for r in rows:
        c[(r["dataset"], r["n_rows"], r["threads"], r["method"])].append(r[key])
    return {k: st.median(v) for k, v in c.items()}


def gmean(xs):
    xs = [x for x in xs if x and x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def fmt(x, p=2):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{p}f}"


def table(title, rows, key, ref, how, threads, digits=2):
    """how: 'ratio' (ref / lib), 'diff' (ref - lib), 'rel' (100 (ref - lib) / lib)."""
    c = cells(rows, key)
    ds = sorted({k[0] for k in c})
    sizes = sorted({k[1] for k in c if k[2] == threads})
    out = [f"\n### {title}, {threads} thread{'s' if threads > 1 else ''}\n"]
    head = ["dataset", "n", *[f"{ref}/{lib}" if how == "ratio" else f"{ref}-{lib}" for lib in LIBS]]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    agg = defaultdict(lambda: defaultdict(list))
    for d in ds:
        for n in sizes:
            r = c.get((d, n, threads, ref))
            if r is None:
                continue
            cell = []
            for lib in LIBS:
                v = c.get((d, n, threads, lib))
                if v is None:
                    cell.append("-")
                    continue
                x = r / v if how == "ratio" else r - v if how == "diff" else 100 * (r - v) / v
                agg[n][lib].append(x)
                cell.append(fmt(x, digits))
            out.append(f"| {d} | {n} | " + " | ".join(cell) + " |")
    out.append("")
    out.append("| size class | " + " | ".join(f"{ref}/{lib}" if how == "ratio" else f"{ref}-{lib}" for lib in LIBS) + " |")
    out.append("|" + "---|" * (len(LIBS) + 1))
    for n in sorted(agg):
        f = gmean if how == "ratio" else st.median
        out.append(f"| n={n} ({'geo-mean' if how == 'ratio' else 'median'} over datasets) | "
                   + " | ".join(fmt(f(agg[n][lib]), digits) for lib in LIBS) + " |")
    return out


def speedups(rows):
    c = cells(rows, "fit_wall")
    out = ["\n### Fit time, 1 -> 4 threads (t1 / t4, median over seeds; geo-mean over datasets)\n",
           "| n | miter | lgb | cb | xgb |", "|---|---|---|---|---|"]
    for n in sorted({k[1] for k in c if k[2] == 1}):
        cell = []
        for m in ("miter", *LIBS):
            xs = [c[(d, n, 1, m)] / c[(d, n, 4, m)] for d in sorted({k[0] for k in c})
                  if (d, n, 1, m) in c and (d, n, 4, m) in c]
            cell.append(fmt(gmean(xs)))
        out.append(f"| {n} | " + " | ".join(cell) + " |")
    return out


def summarize(rows, ref="miter"):
    if not rows:
        return "no runs\n"
    out = [f"# Speed set S: {len(rows)} runs\n"]
    vers = defaultdict(set)
    for r in rows:
        for k, v in r.get("versions", {}).items():
            vers[k].add(v)
    out.append("versions: " + ", ".join(f"{k} {'/'.join(sorted(v))}" for k, v in sorted(vers.items())))
    la = [r.get("load_avg", 0) for r in rows]
    out.append(f"load average at the end of each run: median {st.median(la):.1f}, max {max(la):.1f} "
               "(S counts only quiet-machine runs)")
    seeds = defaultdict(set)
    for r in rows:
        seeds[(r["method"], r["threads"], r["n_rows"])].add(r["seed"])
    out.append(f"seeds per (method, threads, n): min {min(map(len, seeds.values()))}, max {max(map(len, seeds.values()))}")
    for t in sorted({r["threads"] for r in rows}, reverse=True):
        out += table("Fit time ratio (wall)", rows, "fit_wall", ref, "ratio", t)
        out += table("Predict time ratio (wall)", rows, "pred_wall", ref, "ratio", t)
        out += table("Test error difference, relative %", rows, "err", ref, "rel", t, 1)
        out += table("Trees (best iteration) ratio", rows, "trees", ref, "ratio", t)
    out += speedups(rows)
    peak = max(r["rss_peak_mb"] for r in rows)
    out.append(f"\npeak RSS over all runs: {peak:.0f} MB")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--ref", default="miter")
    a = ap.parse_args(argv)
    md = summarize(load(a.dirs), a.ref)
    if a.out:
        open(a.out, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
