"""Task MAXT decision summary (PREREG.md here = notes/maxt/PREREG.md, section 7; a copy of exp/ugain
summarize_ug.py with MAXT's arms and diagnostics). Prints one PASS / FAIL line per
rule for each (candidate, task type), the reference arms, and per-problem tables.

    python summarize_maxt.py RAW_DIR AA_DIR
      RAW_DIR = MX_RAW of the run (reads RAW_DIR/sbsm/<ARM>/*.csv and the <pid>.failmem / <pid>.fail markers)
      AA_DIR  = the existing miter-dev A/A raws (notes/miter_dev/raw/suite, arms BASE and BASE_AA)

AMENDMENT_1: pids 39 (darwin) and 71 (movement_libras) are excluded everywhere (results, markers, expected set).
AMENDMENT_2 (notes/maxt/AMENDMENT_2.md, analysis only; audit PIPE #2, #6, #7; the rule of UG AMENDMENT_1). The
expected problems come from the frozen suite (MX_SUITE, default mx_suite.json here, role sbsm) minus AMENDMENT_1's
two. Per (candidate C, type T):
- a problem counts as finished for an arm only with all 3 outer splits (unchanged); an unreadable, empty or
  truncated CSV counts as absent and is listed;
- BASE finished, C not finished, C has a FAIL_MEM / FAIL marker -> rel = +inf (a harm; inside the rule scope it also
  enters the median and the bootstrap; on a near-zero problem it is counted as a harm and listed);
- BASE finished, C not finished, no marker (exception without marker, watchdog kill, not run yet) -> (C, T) is
  INCOMPLETE; a type-T problem where BASE is neither finished nor marked -> every (C, T) of that type is INCOMPLETE;
- BASE marked failed and not finished -> the problem leaves the scope and is listed;
- R3 time: CPU of C / CPU of BASE summed over the type-T problems that BOTH arms finished (paired);
- Holm couples the 8 candidate x type tests: if any (C, T) is INCOMPLETE, the whole decision is INCOMPLETE (no verdict).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CANDIDATES = ["MAXT1_SF", "MAXT2_SF", "PSEL", "MAXT1_SF_PSEL"]
EXCLUDED = {39, 71}  # AMENDMENT_1: darwin, movement_libras (round cap, ES bug)
TYPES = {"clf": "binary", "mc": "multiclass"}
NEAR_ZERO = 0.01  # BASE error below this: excluded from rules 1-2 (relative error unstable), reported
ALPHA = 0.05
TIME_CAP = 1.35
HARM_SLACK = 2
B, SEED = 10_000, 0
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


def per_problem(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    full = df.groupby(["pid", "arm"]).split.count().unstack()
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).cpu_secs.sum().unstack()
    e = e.where(full >= 3)  # a problem counts for an arm only with all 3 outer splits
    t = t.where(full >= 3)
    return e, t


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


def main() -> None:
    raw, aa_dir = Path(sys.argv[1]) / "sbsm", Path(sys.argv[2])
    suite = json.loads(Path(os.environ.get("MX_SUITE", HERE / "mx_suite.json")).read_text())
    probs = [p for p in suite["problems"] if p["role"] == "sbsm" and p["pid"] not in EXCLUDED]
    bad: list[str] = []
    df = load(raw, bad=bad)
    df = df[~df.pid.isin(EXCLUDED)]  # AMENDMENT_1
    mk = {(a, p) for a, p in markers(raw) if p not in EXCLUDED}
    e, t = per_problem(df)
    meta = pd.DataFrame([dict(pid=p["pid"], name=p["name"], kind=p["kind"], form=p["form"]) for p in probs]).set_index("pid")
    n_tr = df.groupby("pid").n_train.first() if "n_train" in df else pd.Series(dtype=float)
    meta["n_train"] = n_tr.reindex(meta.index)  # n_train = outer pool rows (from the results)
    meta["stratum"] = np.where(meta.n_train <= 500, "<=500", "501-1000")
    e, t = e.reindex(meta.index), t.reindex(meta.index)

    aa_b = load(aa_dir / "BASE", "*.csv").groupby("pid").err.mean()
    aa_a = load(aa_dir / "BASE_AA", "*.csv").groupby("pid").err.mean()
    aa = pd.DataFrame({"b": aa_b, "a": aa_a}).reindex(meta.index)
    aa["rel"] = aa.a / aa.b - 1
    aa["kind"] = meta.kind
    aa = aa[aa.b >= NEAR_ZERO]

    print(f"problems: {len(meta)} in the suite ({meta.kind.value_counts().to_dict()}); arms with results "
          f"{[c for c in e.columns if e[c].notna().any()]}")
    print(f"markers (FAIL_MEM / FAIL): {sorted(mk)}; unreadable / empty / truncated CSVs: {bad}")
    base_e = e["BASE"] if "BASE" in e else pd.Series(np.nan, index=meta.index)
    nz = base_e < NEAR_ZERO
    print(f"near-zero (BASE err < {NEAR_ZERO}), excluded from rules 1-2: {list(meta.name[nz])}")

    results, pvals, incomplete = {}, {}, []
    for kind, label in TYPES.items():
        allk = meta.index[meta.kind == kind]
        scope = meta.index[(meta.kind == kind) & base_e.notna() & ~nz]
        nzk = meta.index[(meta.kind == kind) & nz]
        a = aa[aa.kind == kind]
        band = float(np.percentile(np.abs(a.rel), 95)) if len(a) else float("nan")
        aaharm = int((a.rel > band).sum())
        print(f"\n== {label}: {len(scope)} problems in the rule scope; A/A band {100 * band:.2f}% "
              f"(existing raws, {len(a)} problems), AAharm {aaharm}")
        for c in CANDIDATES:
            ps = paired(e, t, mk, c, "BASE", allk)
            r_sc = ps["rel"].reindex([p for p in scope if p in ps["rel"].index])
            nz_fail = [p for p in ps["fail"] if p in nzk]
            inc = bool(ps["miss"])
            if inc:
                incomplete.append((c, kind))
            if len(r_sc):
                p, lo, hi = boot_p(r_sc.to_numpy())
            else:
                p, lo, hi = 1.0, float("nan"), float("nan")
            harm = int((r_sc > band).sum()) + len(nz_fail)
            results[(c, kind)] = dict(n=len(r_sc), med=float(r_sc.median()) if len(r_sc) else float("nan"), lo=lo,
                                      hi=hi, p=p, harm=harm, aaharm=aaharm,
                                      worst=float(r_sc.max()) if len(r_sc) else float("nan"),
                                      better=int((r_sc < 0).sum()), time=ps["time"], band=band, fail=ps["fail"],
                                      miss=ps["miss"], base_fail=ps["ref_fail"], n_time=ps["n_both"], inc=inc)
            pvals[(c, kind)] = p
    hz = holm(pvals)
    print("\n== decision (Holm over the candidate x type tests, alpha 0.05)")
    if incomplete:
        print(f"INCOMPLETE (no verdict): {incomplete} have problems without a result or marker; the lines below "
              "are provisional")
    passed = []
    for (c, kind), r in results.items():
        ok1, thr = hz[(c, kind)]
        ok1 = ok1 and r["med"] < 0
        ok2 = r["harm"] <= r["aaharm"] + HARM_SLACK
        ok3 = r["time"] <= TIME_CAP
        allok = ok1 and ok2 and ok3 and not incomplete
        if allok:
            passed.append((r["med"], c, kind))
        print(f"{c:14s} {TYPES[kind]:10s} n={r['n']:2d} median {100 * r['med']:+.2f}% "
              f"[90% CI {100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] better {r['better']}/{r['n']} "
              f"worst {100 * r['worst']:+.2f}%")
        print(f"   failed with marker (rel +inf): {r['fail']}; missing (no result, no marker): {r['miss']}; "
              f"BASE failed (left out): {r['base_fail']}")
        print(f"   R1 effect: p={r['p']:.4f} vs Holm {thr:.4f} and median < 0 -> {'PASS' if ok1 else 'FAIL'}")
        print(f"   R2 harm: {r['harm']} > band vs AAharm {r['aaharm']} + {HARM_SLACK} -> {'PASS' if ok2 else 'FAIL'}")
        print(f"   R3 time: CPU x{r['time']:.2f} (paired, {r['n_time']} problems) vs {TIME_CAP} -> "
              f"{'PASS' if ok3 else 'FAIL'}")
        print(f"   => {'INCOMPLETE' if incomplete else 'PASS' if allok else 'FAIL'}")
    for kind, label in TYPES.items():
        win = sorted(x for x in passed if x[2] == kind)
        print(f"{label}: {'INCOMPLETE (no verdict)' if incomplete else 'taken: ' + win[0][1] if win else 'no candidate passes'}")

    print("\n== reference arms (not decided on), binary problems in scope")
    scope = meta.index[(meta.kind == "clf") & base_e.notna() & ~nz]
    for a, ref in [("NOH3", "BASE"), ("MAXT1_SF_NOH3", "BASE"), ("MAXT1_SF_NOH3", "NOH3"),
                   ("MAXT1_SF_NOH3", "MAXT1_SF")]:
        if a in e and ref in e:
            ps = paired(e, t, mk, a, ref, scope)
            rel = ps["rel"]
            if len(rel):
                print(f"{a:15s} vs {ref:10s}: median {100 * rel.median():+.2f}%, better {int((rel < 0).sum())}/"
                      f"{len(rel)}, worst {100 * rel.max():+.2f}%, CPU x{ps['time']:.2f} (paired); failed "
                      f"{ps['fail']}, missing {ps['miss']}")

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
    print(tab.to_string())
    print("\nCPU seconds per arm (all problems each arm finished; not paired):\n", t.sum().round(0).to_string())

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
