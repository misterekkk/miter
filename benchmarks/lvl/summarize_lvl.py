"""Task LVL decision summary (PREREG.md here = notes/lvl/PREREG.md, section 7). Prints one PASS / FAIL line per
rule for each primary (candidate, task type), the reference arms, the per-level vs per-tree comparisons, the
secondary 1,001-5,000-row check, and per-problem tables.

    python summarize_lvl.py RAW_DIR AA_DIR
      RAW_DIR = LVL_RAW of the run (reads RAW_DIR/sbsm/<ARM>/*.csv and RAW_DIR/mid/<ARM>/*.csv)
      AA_DIR  = the existing miter-dev A/A raws (notes/miter_dev/raw/suite, arms BASE and BASE_AA)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# The primary tests (Holm over these 4): the uniform per-level sample on both types, and CatBoost's bootstrap of
# each type (MVS for binary, Bayesian for multiclass) redrawn per level.
PRIMARY = [("LVL08", "clf"), ("LVL08_MVS", "clf"), ("LVL08", "mc"), ("BAYES_LVL", "mc")]
CANDIDATES = ["LVL08", "LVL08_MVS", "BAYES_LVL"]
REFERENCES = ["LVL_TREE08", "MVS_TREE08", "BAYES_TREE"]
TWINS = [("LVL08", "LVL_TREE08"), ("LVL08_MVS", "MVS_TREE08"), ("BAYES_LVL", "BAYES_TREE")]
MID_MEDIAN_CAP = 0.0025  # secondary check: median rel <= +0.25% on the 1,001-5,000-row problems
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


def aa_band(aa_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    aa_b = load(aa_dir / "BASE", "*.csv").groupby("pid").err.mean()
    aa_a = load(aa_dir / "BASE_AA", "*.csv").groupby("pid").err.mean()
    aa = pd.DataFrame({"b": aa_b, "a": aa_a}).reindex(meta.index)
    aa["rel"] = aa.a / aa.b - 1
    aa["kind"] = meta.kind
    return aa[aa.b >= NEAR_ZERO]


def band_of(aa: pd.DataFrame, kind: str) -> tuple[float, int, int]:
    a = aa[aa.kind == kind]
    band = float(np.percentile(np.abs(a.rel), 95)) if len(a) else float("nan")
    return band, int((a.rel > band).sum()), len(a)


def stats(e: pd.DataFrame, t: pd.DataFrame, scope, allk, c: str, ref: str, band: float) -> dict | None:
    if c not in e or ref not in e:
        return None
    rel = (e.loc[scope, c] / e.loc[scope, ref] - 1).dropna()
    if len(rel) == 0:
        return None
    p, lo, hi = boot_p(rel.to_numpy())
    tr = float(t.loc[allk, c].sum() / t.loc[allk, ref].sum())
    return dict(n=len(rel), med=float(rel.median()), lo=lo, hi=hi, p=p, harm=int((rel > band).sum()),
                worst=float(rel.max()), better=int((rel < 0).sum()), time=tr)


def line(c: str, kind: str, r: dict, ref: str = "BASE") -> str:
    return (f"{c:15s} vs {ref:10s} {TYPES[kind]:10s} n={r['n']:2d} median {100 * r['med']:+.2f}% "
            f"[90% CI {100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] p={r['p']:.4f} better {r['better']}/{r['n']} "
            f"worst {100 * r['worst']:+.2f}% harm {r['harm']} CPU x{r['time']:.2f}")


def main() -> None:
    raw, aa_dir = Path(sys.argv[1]), Path(sys.argv[2])
    df = load(raw / "sbsm")
    e, t, meta = per_problem(df)
    meta["stratum"] = np.where(meta.n_train <= 500, "<=500", "501-1000")  # n_train = outer pool rows
    aa = aa_band(aa_dir, meta)

    print(f"sbsm problems: {len(meta)} ({meta.kind.value_counts().to_dict()}); arms {list(e.columns)}")
    nz = e["BASE"] < NEAR_ZERO
    print(f"near-zero (BASE err < {NEAR_ZERO}), excluded from rules 1-2: {list(meta.name[nz])}")

    results, pvals, bands = {}, {}, {}
    for kind, label in TYPES.items():
        scope = meta.index[(meta.kind == kind) & ~nz.reindex(meta.index, fill_value=True)]
        band, aaharm, n_aa = band_of(aa, kind)
        bands[kind] = band
        print(f"\n== {label}: {len(scope)} problems in the rule scope; A/A band {100 * band:.2f}% "
              f"(existing raws, {n_aa} problems), AAharm {aaharm}")
        allk = meta.index[meta.kind == kind]
        for c in CANDIDATES + REFERENCES:
            r = stats(e, t, scope, allk, c, "BASE", band)
            if r is None:
                continue
            r["aaharm"] = aaharm
            results[(c, kind)] = r
            tag = "PRIMARY" if (c, kind) in PRIMARY else "reference"
            print(f"  [{tag}] " + line(c, kind, r))
            if (c, kind) in PRIMARY:
                pvals[(c, kind)] = r["p"]
    hz = holm(pvals)
    print(f"\n== decision: the {len(PRIMARY)} primary tests (Holm, alpha {ALPHA})")
    passed = []
    for c, kind in PRIMARY:
        if (c, kind) not in results:
            print(f"{c} {TYPES[kind]}: no data")
            continue
        r = results[(c, kind)]
        ok1, thr = hz[(c, kind)]
        ok1 = ok1 and r["med"] < 0
        ok2 = r["harm"] <= r["aaharm"] + HARM_SLACK
        ok3 = r["time"] <= TIME_CAP
        allok = ok1 and ok2 and ok3
        if allok:
            passed.append((r["med"], c, kind))
        print(line(c, kind, r))
        print(f"   R1 effect: p={r['p']:.4f} vs Holm {thr:.4f} and median < 0 -> {'PASS' if ok1 else 'FAIL'}")
        print(f"   R2 harm: {r['harm']} > band vs AAharm {r['aaharm']} + {HARM_SLACK} -> {'PASS' if ok2 else 'FAIL'}")
        print(f"   R3 time: CPU x{r['time']:.2f} vs {TIME_CAP} -> {'PASS' if ok3 else 'FAIL'}")
        print(f"   => {'PASS' if allok else 'FAIL'}")
    for kind, label in TYPES.items():
        win = sorted(x for x in passed if x[2] == kind)
        print(f"{label}: {'taken: ' + win[0][1] if win else 'no candidate passes'}")

    print("\n== per level vs per tree (reference, not decided on): candidate vs its per-tree twin, rule scope")
    for kind in TYPES:
        scope = meta.index[(meta.kind == kind) & ~nz.reindex(meta.index, fill_value=True)]
        allk = meta.index[meta.kind == kind]
        for c, twin in TWINS:
            r = stats(e, t, scope, allk, c, twin, bands[kind])
            if r is not None:
                print("  " + line(c, kind, r, twin))

    print("\n== H3 references (binary problems in scope)")
    scope = meta.index[(meta.kind == "clf") & ~nz.reindex(meta.index, fill_value=True)]
    allk = meta.index[meta.kind == "clf"]
    for a, ref in [("NOH3", "BASE"), ("LVL08_MVS_NOH3", "BASE"), ("LVL08_MVS_NOH3", "NOH3"),
                   ("LVL08_MVS_NOH3", "LVL08_MVS")]:
        r = stats(e, t, scope, allk, a, ref, bands["clf"])
        if r is not None:
            print("  " + line(a, "clf", r, ref))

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
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print(tab.to_string())
    print("\nCPU seconds per arm (all sbsm problems):\n", t.sum().round(0).to_string())
    if "trees_sum" in df:
        n_tr = df.groupby("arm").trees_sum.sum()
        print("\nCPU ms per tree (best iterations, all problems):\n",
              (1000 * df.groupby("arm").cpu_secs.sum() / n_tr).round(3).to_string())
        print("\nchildren within 300 rounds of the 10,000-round cap:\n", df.groupby("arm").capped.sum().to_string())

    # Secondary: 1,001-5,000-row problems (role mid). Not part of the dev decision: it sets the scope of a
    # confirmatory prereg (<= 1,000 rows only, or <= 5,000 rows).
    dm = load(raw / "mid")
    if len(dm):
        em, tm, mm = per_problem(dm)
        aam = aa_band(aa_dir, mm)
        nzm = em["BASE"] < NEAR_ZERO
        print(f"\n== secondary (mid, pool 1,001-5,000 rows): {len(mm)} problems; near-zero {list(mm.name[nzm])}")
        for kind, label in TYPES.items():
            scope = mm.index[(mm.kind == kind) & ~nzm.reindex(mm.index, fill_value=True)]
            allk = mm.index[mm.kind == kind]
            band, aaharm, n_aa = band_of(aam, kind)
            print(f"  {label}: {len(scope)} in scope, A/A band {100 * band:.2f}% ({n_aa} problems), AAharm {aaharm}")
            for c in CANDIDATES:
                r = stats(em, tm, scope, allk, c, "BASE", band)
                if r is None:
                    continue
                ok = r["med"] <= MID_MEDIAN_CAP and r["harm"] <= aaharm + HARM_SLACK
                print("  " + line(c, kind, r) + f" -> secondary {'PASS' if ok else 'FAIL'}")
        tabm = mm[["name", "kind", "n_train"]].copy()
        for c in em.columns:
            if c != "BASE":
                tabm["rel_" + c] = (100 * (em[c] / em["BASE"] - 1)).round(2)
        print("  per problem rel vs BASE (%):\n" + tabm.to_string())


if __name__ == "__main__":
    main()
