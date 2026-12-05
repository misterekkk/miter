"""Task MAXT decision summary (PREREG.md here = notes/maxt/PREREG.md, section 7; a copy of exp/ugain
summarize_ug.py with MAXT's arms and diagnostics). Prints one PASS / FAIL line per
rule for each (candidate, task type), the reference arms, and per-problem tables.

    python summarize_maxt.py RAW_DIR AA_DIR
      RAW_DIR = MX_RAW of the run (reads RAW_DIR/sbsm/<ARM>/*.csv)
      AA_DIR  = the existing miter-dev A/A raws (notes/miter_dev/raw/suite, arms BASE and BASE_AA)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATES = ["MAXT1_SF", "MAXT2_SF", "PSEL", "MAXT1_SF_PSEL"]
TYPES = {"clf": "binary", "mc": "multiclass"}
NEAR_ZERO = 0.01  # BASE error below this: excluded from rules 1-2 (relative error unstable), reported
ALPHA = 0.05
TIME_CAP = 1.35
HARM_SLACK = 2
B, SEED = 10_000, 0


def load(raw: Path, pattern: str = "*/*.csv") -> pd.DataFrame:
    fs = list(raw.glob(pattern))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def per_problem(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    full = df.groupby(["pid", "arm"]).split.count().unstack()
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).cpu_secs.sum().unstack()
    e = e.where(full >= 3)  # a problem counts for an arm only with all 3 outer splits
    t = t.where(full >= 3)
    return e, t, df.groupby("pid")[["name", "kind", "form", "n_train"]].first()


def boot_p(rel: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(rel), size=(B, len(rel)))
    med = np.median(rel[idx], axis=1)
    p = (np.sum(med >= 0.0) + 1) / (B + 1)
    lo, hi = np.percentile(med, [5, 95])
    return float(p), float(lo), float(hi)


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=lambda k: pvals[k])
    out, m, stop = {}, len(pvals), False
    for i, k in enumerate(order):
        thr = ALPHA / (m - i)
        ok = (not stop) and pvals[k] <= thr
        stop = stop or not ok
        out[k] = (ok, thr)
    return out


def main() -> None:
    raw, aa_dir = Path(sys.argv[1]) / "sbsm", Path(sys.argv[2])
    df = load(raw)
    df = df[~df.pid.isin([39, 71])]  # AMENDMENT_1: darwin, movement_libras excluded (round cap, ES bug)
    e, t, meta = per_problem(df)
    meta["stratum"] = np.where(meta.n_train <= 500, "<=500", "501-1000")  # n_train = outer pool rows

    aa_b = load(aa_dir / "BASE", "*.csv").groupby("pid").err.mean()
    aa_a = load(aa_dir / "BASE_AA", "*.csv").groupby("pid").err.mean()
    aa = pd.DataFrame({"b": aa_b, "a": aa_a}).reindex(meta.index)
    aa["rel"] = aa.a / aa.b - 1
    aa["kind"] = meta.kind
    aa = aa[aa.b >= NEAR_ZERO]

    print(f"problems: {len(meta)} ({meta.kind.value_counts().to_dict()}); arms {list(e.columns)}")
    nz = e["BASE"] < NEAR_ZERO
    print(f"near-zero (BASE err < {NEAR_ZERO}), excluded from rules 1-2: {list(meta.name[nz])}")

    results, pvals = {}, {}
    for kind, label in TYPES.items():
        scope = meta.index[(meta.kind == kind) & ~nz.reindex(meta.index, fill_value=True)]
        a = aa[aa.kind == kind]
        band = float(np.percentile(np.abs(a.rel), 95)) if len(a) else float("nan")
        aaharm = int((a.rel > band).sum())
        print(f"\n== {label}: {len(scope)} problems in the rule scope; A/A band {100 * band:.2f}% "
              f"(existing raws, {len(a)} problems), AAharm {aaharm}")
        for c in CANDIDATES:
            if c not in e:
                continue
            rel = (e.loc[scope, c] / e.loc[scope, "BASE"] - 1).dropna()
            if len(rel) == 0:
                continue
            p, lo, hi = boot_p(rel.to_numpy())
            harm = int((rel > band).sum())
            allk = meta.index[meta.kind == kind]
            tr = float(t.loc[allk, c].sum() / t.loc[allk, "BASE"].sum())
            results[(c, kind)] = dict(n=len(rel), med=float(rel.median()), lo=lo, hi=hi, p=p, harm=harm,
                                      aaharm=aaharm, worst=float(rel.max()), better=int((rel < 0).sum()),
                                      time=tr, band=band)
            pvals[(c, kind)] = p
    hz = holm(pvals)
    print("\n== decision (Holm over the candidate x type tests, alpha 0.05)")
    passed = []
    for (c, kind), r in results.items():
        ok1, thr = hz[(c, kind)]
        ok1 = ok1 and r["med"] < 0
        ok2 = r["harm"] <= r["aaharm"] + HARM_SLACK
        ok3 = r["time"] <= TIME_CAP
        allok = ok1 and ok2 and ok3
        if allok:
            passed.append((r["med"], c, kind))
        print(f"{c:14s} {TYPES[kind]:10s} n={r['n']:2d} median {100 * r['med']:+.2f}% "
              f"[90% CI {100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] better {r['better']}/{r['n']} "
              f"worst {100 * r['worst']:+.2f}%")
        print(f"   R1 effect: p={r['p']:.4f} vs Holm {thr:.4f} and median < 0 -> {'PASS' if ok1 else 'FAIL'}")
        print(f"   R2 harm: {r['harm']} > band vs AAharm {r['aaharm']} + {HARM_SLACK} -> {'PASS' if ok2 else 'FAIL'}")
        print(f"   R3 time: CPU x{r['time']:.2f} vs {TIME_CAP} -> {'PASS' if ok3 else 'FAIL'}")
        print(f"   => {'PASS' if allok else 'FAIL'}")
    for kind, label in TYPES.items():
        win = sorted(x for x in passed if x[2] == kind)
        print(f"{label}: {'taken: ' + win[0][1] if win else 'no candidate passes'}")

    print("\n== reference arms (not decided on), binary problems in scope")
    scope = meta.index[(meta.kind == "clf") & ~nz.reindex(meta.index, fill_value=True)]
    for a, ref in [("NOH3", "BASE"), ("MAXT1_SF_NOH3", "BASE"), ("MAXT1_SF_NOH3", "NOH3"),
                   ("MAXT1_SF_NOH3", "MAXT1_SF")]:
        if a in e and ref in e:
            rel = (e.loc[scope, a] / e.loc[scope, ref] - 1).dropna()
            if len(rel):
                tr = t.loc[scope, a].sum() / t.loc[scope, ref].sum()
                print(f"{a:15s} vs {ref:10s}: median {100 * rel.median():+.2f}%, better {int((rel < 0).sum())}/"
                      f"{len(rel)}, worst {100 * rel.max():+.2f}%, CPU x{tr:.2f}")

    print("\n== per stratum (median rel vs BASE, rule scope)")
    for c in [x for x in e.columns if x != "BASE"]:
        for (kind, st), g in meta[~nz.reindex(meta.index, fill_value=True)].groupby(["kind", "stratum"]):
            rel = (e.loc[g.index, c] / e.loc[g.index, "BASE"] - 1).dropna()
            if len(rel):
                print(f"{c:15s} {TYPES[kind]:10s} {st:9s} n={len(rel):2d} median {100 * rel.median():+.2f}%")

    print("\n== per problem: error, rel vs BASE (%), mean tree depth (median over children)")
    dep = df.groupby(["pid", "arm"]).depth.median().unstack()
    tab = meta[["name", "kind", "n_train"]].copy()
    for c in e.columns:
        tab[c] = e[c].round(5)
        if c != "BASE":
            tab["rel_" + c] = (100 * (e[c] / e["BASE"] - 1)).round(2)
        tab["dep_" + c] = dep[c].round(2) if c in dep else np.nan
    print(tab.to_string())
    print("\nCPU seconds per arm (all problems):\n", t.sum().round(0).to_string())

    print("\n== mechanism per arm (median over problems of the per-split medians over children)")
    mech = df.groupby("arm")[["depth", "d0", "lt6"]].median().round(3)
    if "cal_secs" in df:
        cal = df.groupby("arm").cal_secs.sum()
        mech["cal_share"] = (cal / df.groupby("arm").cpu_secs.sum()).round(4)
    print(mech.to_string())
    print("\n== per type: mean tree depth / empty-tree share / share < depth 6 (median over problems)")
    for kind, label in TYPES.items():
        g = df[df.kind == kind].groupby(["pid", "arm"])[["depth", "d0", "lt6"]].median()
        print(label, "\n", g.groupby("arm").median().round(3).to_string())
    tcols = [c for c in df.columns if c.startswith("tau_d") or c.startswith("raw_d")]
    if tcols:
        print("\n== SFLIP calibration per problem (MAXT1_SF; median over splits): tau_d in nu units, raw_d in gain")
        g = df[df.arm == "MAXT1_SF"].groupby("pid")[tcols].median().round(2)
        print(pd.concat([meta[["name", "kind"]], g], axis=1, join="inner").to_string())
    if "trees_sum" in df:
        n_tr = df.groupby("arm").trees_sum.sum()
        print("\nCPU ms per tree (best iterations, all problems):\n",
              (1000 * df.groupby("arm").cpu_secs.sum() / n_tr).round(3).to_string())
        print("\nchildren within 300 rounds of the 10,000-round cap:\n",
              df.groupby("arm").capped.sum().to_string())


if __name__ == "__main__":
    main()
