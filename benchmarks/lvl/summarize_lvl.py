"""Task LVL decision summary (PREREG.md here = notes/lvl/PREREG.md, section 7). Prints one PASS / FAIL line per
rule for each primary (candidate, task type), the reference arms, the per-level vs per-tree comparisons, the
secondary 1,001-5,000-row check, and per-problem tables.

    python summarize_lvl.py RAW_DIR AA_DIR
      RAW_DIR = LVL_RAW of the run (reads RAW_DIR/sbsm/<ARM>/*.csv and RAW_DIR/mid/<ARM>/*.csv)
      AA_DIR  = the existing miter-dev A/A raws (notes/miter_dev/raw/suite, arms BASE and BASE_AA)

AMENDMENT_1 (notes/lvl/AMENDMENT_1.md, analysis only; audit PIPE #2, #6, #7). The expected problems come from the
frozen suite (LVL_SUITE, default lvl_suite.json here; roles sbsm and mid). For arm C vs reference R on type T:
- a problem counts as finished for an arm only with all 3 outer splits (unchanged); an unreadable, empty or
  truncated CSV counts as absent and is listed;
- R finished, C not finished, C has a FAIL_MEM / FAIL marker (<pid>.failmem / <pid>.fail) -> rel = +inf (a harm;
  inside the rule scope it also enters the median and the bootstrap; on a near-zero problem it is counted as a harm);
- R finished, C not finished, no marker (exception, watchdog kill, not run yet) -> INCOMPLETE; a type-T problem where
  BASE is neither finished nor marked -> INCOMPLETE too; BASE marked failed and not finished -> left out, listed;
- R3 time: CPU of C / CPU of R summed over the type-T problems that BOTH arms finished (paired);
- Holm couples the 4 primary tests: if any primary is INCOMPLETE, the whole decision is INCOMPLETE (no verdict);
  the secondary (mid) check of a candidate with missing mid problems prints INCOMPLETE.
"""

from __future__ import annotations

import json
import os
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
HERE = Path(__file__).resolve().parent
NEED = ("err", "cpu_secs", "split", "pid", "arm")


def load(raw: Path, pattern: str = "*/*.csv", bad: list | None = None) -> pd.DataFrame:
    """All result CSVs; a file that cannot be read, has no row or a missing err / cpu value is skipped (listed in bad)."""
    rows = []
    for f in sorted(raw.glob(pattern)):
        try:
            d = pd.read_csv(f)
            ok = len(d) > 0 and all(c in d for c in NEED) and not d[list(NEED)].isna().any().any()
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            rows.append(d)
        elif bad is not None:
            bad.append(str(f))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=list(NEED))


def markers(raw: Path) -> set:
    """(arm, pid) with a FAIL_MEM (<pid>.failmem) or FAIL (<pid>.fail) marker."""
    return {(f.parent.name, int(f.name.split(".")[0])) for f in raw.glob("*/*")
            if f.suffix in (".failmem", ".fail") and f.name.split(".")[0].isdigit()}


def suite_meta(role: str) -> pd.DataFrame:
    suite = json.loads(Path(os.environ.get("LVL_SUITE", HERE / "lvl_suite.json")).read_text())
    return pd.DataFrame([dict(pid=p["pid"], name=p["name"], kind=p["kind"], form=p["form"])
                         for p in suite["problems"] if p["role"] == role]).set_index("pid")


def per_problem(df: pd.DataFrame, role: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """e, t per (pid, arm) (NaN unless all 3 splits) and meta; with role, meta = the suite's problems of that role."""
    full = df.groupby(["pid", "arm"]).split.count().unstack()
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).cpu_secs.sum().unstack()
    e = e.where(full >= 3)  # a problem counts for an arm only with all 3 outer splits
    t = t.where(full >= 3)
    if role is None:
        return e, t, df.groupby("pid")[["name", "kind", "form", "n_train"]].first()
    meta = suite_meta(role)
    n_tr = df.groupby("pid").n_train.first() if "n_train" in df else pd.Series(dtype=float)
    meta["n_train"] = n_tr.reindex(meta.index)  # outer pool rows (from the results)
    return e.reindex(meta.index), t.reindex(meta.index), meta


def paired(e: pd.DataFrame, t: pd.DataFrame, mk: set, c: str, ref: str, pids) -> dict:
    """Arm c vs ref on pids: rel (finite where both finished, +inf where c failed with a marker and ref finished),
    lists of failed / missing problems and of problems where ref failed, and the paired CPU ratio."""
    ec = e[c] if c in e else pd.Series(np.nan, index=e.index)
    er = e[ref] if ref in e else pd.Series(np.nan, index=e.index)
    rel, fail, miss, ref_fail = {}, [], [], []
    for p in pids:
        a, b = ec.get(p, np.nan), er.get(p, np.nan)
        if pd.isna(b):
            (ref_fail if (ref, p) in mk else miss).append(p)
        elif pd.notna(a):
            rel[p] = a / b - 1
        elif (c, p) in mk:
            rel[p] = np.inf
            fail.append(p)
        else:
            miss.append(p)
    both = [p for p in rel if np.isfinite(rel[p])]
    tc = t[c].reindex(both).sum() if c in t else 0.0
    tr = t[ref].reindex(both).sum() if ref in t else 0.0
    return dict(rel=pd.Series(rel, dtype=float), fail=fail, miss=miss, ref_fail=ref_fail, n_both=len(both),
                time=float(tc / tr) if tr > 0 else float("nan"))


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


def stats(e: pd.DataFrame, t: pd.DataFrame, scope, allk, c: str, ref: str, band: float, mk: set = frozenset(),
          required: bool = False) -> dict | None:
    """AMENDMENT_1: rel over the scope with +inf for c's marked failures; a marked failure on a near-zero problem
    counts as a harm; missing results (no marker) -> inc; CPU ratio paired over allk. required = a decided arm:
    computed (INCOMPLETE) even when the arm has no result at all."""
    if not required and (c not in e or ref not in e or e[c].isna().all()):
        return None
    ps = paired(e, t, mk, c, ref, allk)
    rel = ps["rel"].reindex([p for p in scope if p in ps["rel"].index])
    nz_fail = [p for p in ps["fail"] if p not in set(scope)]
    if len(rel):
        p, lo, hi = boot_p(rel.to_numpy())
    else:
        p, lo, hi = 1.0, float("nan"), float("nan")
    return dict(n=len(rel), med=float(rel.median()) if len(rel) else float("nan"), lo=lo, hi=hi, p=p,
                harm=int((rel > band).sum()) + len(nz_fail), worst=float(rel.max()) if len(rel) else float("nan"),
                better=int((rel < 0).sum()), time=ps["time"], n_time=ps["n_both"], fail=ps["fail"], miss=ps["miss"],
                ref_fail=ps["ref_fail"], inc=bool(ps["miss"]), rel=rel)


def line(c: str, kind: str, r: dict, ref: str = "BASE") -> str:
    return (f"{c:15s} vs {ref:10s} {TYPES[kind]:10s} n={r['n']:2d} median {100 * r['med']:+.2f}% "
            f"[90% CI {100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] p={r['p']:.4f} better {r['better']}/{r['n']} "
            f"worst {100 * r['worst']:+.2f}% harm {r['harm']} CPU x{r['time']:.2f} (paired, {r['n_time']})"
            + (f" failed(+inf) {r['fail']}" if r["fail"] else "") + (f" MISSING {r['miss']}" if r["miss"] else "")
            + (f" {ref}-failed {r['ref_fail']}" if r["ref_fail"] else ""))


def main() -> None:
    raw, aa_dir = Path(sys.argv[1]), Path(sys.argv[2])
    bad: list[str] = []
    df = load(raw / "sbsm", bad=bad)
    mk = markers(raw / "sbsm")
    e, t, meta = per_problem(df, "sbsm")
    meta["stratum"] = np.where(meta.n_train <= 500, "<=500", "501-1000")  # n_train = outer pool rows
    aa = aa_band(aa_dir, meta)

    print(f"sbsm problems: {len(meta)} in the suite ({meta.kind.value_counts().to_dict()}); arms with results "
          f"{[c for c in e.columns if e[c].notna().any()]}")
    print(f"markers (FAIL_MEM / FAIL): {sorted(mk)}; unreadable / empty / truncated CSVs: {bad}")
    base_e = e["BASE"] if "BASE" in e else pd.Series(np.nan, index=meta.index)
    nz = base_e < NEAR_ZERO
    print(f"near-zero (BASE err < {NEAR_ZERO}), excluded from rules 1-2: {list(meta.name[nz])}")

    results, pvals, bands, incomplete = {}, {}, {}, []
    for kind, label in TYPES.items():
        scope = meta.index[(meta.kind == kind) & base_e.notna() & ~nz]
        band, aaharm, n_aa = band_of(aa, kind)
        bands[kind] = band
        print(f"\n== {label}: {len(scope)} problems in the rule scope; A/A band {100 * band:.2f}% "
              f"(existing raws, {n_aa} problems), AAharm {aaharm}")
        allk = meta.index[meta.kind == kind]
        for c in CANDIDATES + REFERENCES:
            r = stats(e, t, scope, allk, c, "BASE", band, mk, required=(c, kind) in PRIMARY)
            if r is None:
                continue
            r["aaharm"] = aaharm
            results[(c, kind)] = r
            tag = "PRIMARY" if (c, kind) in PRIMARY else "reference"
            print(f"  [{tag}] " + line(c, kind, r))
            if (c, kind) in PRIMARY:
                pvals[(c, kind)] = r["p"]
                if r["inc"]:
                    incomplete.append((c, kind))
    hz = holm(pvals)
    print(f"\n== decision: the {len(PRIMARY)} primary tests (Holm, alpha {ALPHA})")
    if incomplete:
        print(f"INCOMPLETE (no verdict): {incomplete} have problems without a result or marker; the lines below "
              "are provisional")
    passed = []
    for c, kind in PRIMARY:
        r = results[(c, kind)]
        ok1, thr = hz[(c, kind)]
        ok1 = ok1 and r["med"] < 0
        ok2 = r["harm"] <= r["aaharm"] + HARM_SLACK
        ok3 = r["time"] <= TIME_CAP
        allok = ok1 and ok2 and ok3 and not incomplete
        if allok:
            passed.append((r["med"], c, kind))
        print(line(c, kind, r))
        print(f"   R1 effect: p={r['p']:.4f} vs Holm {thr:.4f} and median < 0 -> {'PASS' if ok1 else 'FAIL'}")
        print(f"   R2 harm: {r['harm']} > band vs AAharm {r['aaharm']} + {HARM_SLACK} -> {'PASS' if ok2 else 'FAIL'}")
        print(f"   R3 time: CPU x{r['time']:.2f} (paired, {r['n_time']} problems) vs {TIME_CAP} -> "
              f"{'PASS' if ok3 else 'FAIL'}")
        print(f"   => {'INCOMPLETE' if incomplete else 'PASS' if allok else 'FAIL'}")
    for kind, label in TYPES.items():
        win = sorted(x for x in passed if x[2] == kind)
        print(f"{label}: {'INCOMPLETE (no verdict)' if incomplete else 'taken: ' + win[0][1] if win else 'no candidate passes'}")

    print("\n== per level vs per tree (reference, not decided on): candidate vs its per-tree twin, rule scope")
    for kind in TYPES:
        scope = meta.index[(meta.kind == kind) & base_e.notna() & ~nz]
        allk = meta.index[meta.kind == kind]
        for c, twin in TWINS:
            r = stats(e, t, scope, allk, c, twin, bands[kind], mk)
            if r is not None:
                print("  " + line(c, kind, r, twin))

    print("\n== H3 references (binary problems in scope)")
    scope = meta.index[(meta.kind == "clf") & base_e.notna() & ~nz]
    allk = meta.index[meta.kind == "clf"]
    for a, ref in [("NOH3", "BASE"), ("LVL08_MVS_NOH3", "BASE"), ("LVL08_MVS_NOH3", "NOH3"),
                   ("LVL08_MVS_NOH3", "LVL08_MVS")]:
        r = stats(e, t, scope, allk, a, ref, bands["clf"], mk)
        if r is not None:
            print("  " + line(a, "clf", r, ref))

    print("\n== per stratum (median rel vs BASE, rule scope; +inf = failed with marker)")
    for c in [x for x in e.columns if x != "BASE"]:
        for (kind, st), g in meta[base_e.notna() & ~nz].groupby(["kind", "stratum"]):
            rel = paired(e, t, mk, c, "BASE", g.index)["rel"]
            if len(rel):
                print(f"{c:15s} {TYPES[kind]:10s} {st:9s} n={len(rel):2d} median {100 * rel.median():+.2f}%")

    print("\n== per problem: error, rel vs BASE (%), mean tree depth (median over children)")
    dep = df.groupby(["pid", "arm"]).depth.median().unstack() if "depth" in df else pd.DataFrame()
    tab = meta[["name", "kind", "n_train"]].copy()
    for c in e.columns:
        tab[c] = e[c].round(5)
        if c != "BASE":
            tab["rel_" + c] = (100 * (e[c] / base_e - 1)).round(2)
        tab["dep_" + c] = dep[c].reindex(meta.index).round(2) if c in dep else np.nan
    with pd.option_context("display.width", 250, "display.max_columns", 80):
        print(tab.to_string())
    print("\nCPU seconds per arm (all sbsm problems each arm finished; not paired):\n", t.sum().round(0).to_string())
    if "trees_sum" in df:
        n_tr = df.groupby("arm").trees_sum.sum()
        print("\nCPU ms per tree (best iterations, all problems):\n",
              (1000 * df.groupby("arm").cpu_secs.sum() / n_tr).round(3).to_string())
        print("\nchildren within 300 rounds of the 10,000-round cap:\n", df.groupby("arm").capped.sum().to_string())

    # Secondary: 1,001-5,000-row problems (role mid). Not part of the dev decision: it sets the scope of a
    # confirmatory prereg (<= 1,000 rows only, or <= 5,000 rows).
    badm: list[str] = []
    dm = load(raw / "mid", bad=badm)
    if len(dm):
        mkm = markers(raw / "mid")
        em, tm, mm = per_problem(dm, "mid")
        aam = aa_band(aa_dir, mm)
        bm = em["BASE"] if "BASE" in em else pd.Series(np.nan, index=mm.index)
        nzm = bm < NEAR_ZERO
        print(f"\n== secondary (mid, pool 1,001-5,000 rows): {len(mm)} problems; near-zero {list(mm.name[nzm])}; "
              f"markers {sorted(mkm)}; unreadable CSVs {badm}")
        for kind, label in TYPES.items():
            scope = mm.index[(mm.kind == kind) & bm.notna() & ~nzm]
            allk = mm.index[mm.kind == kind]
            band, aaharm, n_aa = band_of(aam, kind)
            print(f"  {label}: {len(scope)} in scope, A/A band {100 * band:.2f}% ({n_aa} problems), AAharm {aaharm}")
            for c in CANDIDATES:
                r = stats(em, tm, scope, allk, c, "BASE", band, mkm, required=(c, kind) in PRIMARY)
                if r is None:
                    continue
                ok = r["med"] <= MID_MEDIAN_CAP and r["harm"] <= aaharm + HARM_SLACK
                print("  " + line(c, kind, r) + f" -> secondary {'INCOMPLETE' if r['inc'] else 'PASS' if ok else 'FAIL'}")
        tabm = mm[["name", "kind", "n_train"]].copy()
        for c in em.columns:
            if c != "BASE":
                tabm["rel_" + c] = (100 * (em[c] / bm - 1)).round(2)
        print("  per problem rel vs BASE (%):\n" + tabm.to_string())


if __name__ == "__main__":
    main()
