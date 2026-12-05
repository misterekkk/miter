# ruff: noqa  (experiment script, kept as run)
"""mc2: analysis fixed by PREREG_2.md (read-only; never trains).

    MITER_DEV_RAW=$S/mc2_raw python mc2_summarize.py            # verdicts
    MITER_DEV_RAW=$S/mc2_raw python mc2_summarize.py --stage2   # only: which stage-2 arm to run

Per problem: err = mean log loss over its outer splits; rel = 100 (arm / BASE - 1), BASE = shared
trees for every K. A problem counts only when both arms finished all its splits.
Band = 95th percentile of |rel(BASE_AA)| over the 34 problems. Rules per arm (scope in SCOPE):
  R1 effect: median rel < 0 and the one-sided bootstrap p (10,000 resamples of the scope's problems,
     seed 0; p = (#medians >= 0 + 1) / 10,001) rejected by Holm at alpha 0.05 over the 5 hypotheses
     SH_HW, SH_ORTHO, SH_FH, SH_TB, SH_FH_X (an arm not run counts as p = 1);
  R2 harm: #scope problems with rel > band <= #scope problems with rel(BASE_AA) > band + 2;
  R3 time: sum secs arm / sum secs BASE over the scope <= 1.35.
Capped problems are reported separately (scoring arms are judged without them).

AMENDMENT (notes/mc_one_system/AMENDMENT_2_1.md, analysis only; audit PIPE #2, #6, #7). Finished = all the
problem's outer splits (from MC1_SUITE, default mc1_suite.json here) for that arm. Per arm and scope problem:
- BASE finished, arm not finished, arm has a FAIL_MEM / FAIL marker (<pid>.failmem / <pid>.fail) -> rel = +inf
  (in the median, the bootstrap and the harm count);
- BASE finished, arm not finished, no marker (exception, watchdog kill, not run yet) -> the arm is INCOMPLETE;
  BASE neither finished nor marked -> INCOMPLETE; BASE marked failed -> the problem is left out and listed;
  BASE_AA missing (no marker) on any of the 34 problems -> the band is INCOMPLETE;
- R3 time: secs of the arm / secs of BASE over the scope problems that BOTH finished (paired);
- Holm couples the 5 hypotheses: if any run hypothesis is INCOMPLETE, the whole decision is INCOMPLETE (no verdict);
- --stage2 decides on the same rel (+inf for marked failures); if SH_HW, SH_ORTHO or SH_FH is INCOMPLETE it prints
  NONE on stdout (the launcher then skips stage 2) and "STAGE2_INCOMPLETE ..." on stderr: the final summary is then
  INCOMPLETE, and stage 2 must be re-decided after stage 1 is complete;
- unreadable, empty or truncated CSVs count as absent and are listed.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ["MITER_DEV_RAW"])
K3 = [70, 72, 75] + list(range(200, 212))
K4 = list(range(14, 23)) + [69, 71, 73, 74] + list(range(76, 82))
CAPPED = [200, 206, 207, 208, 71, 76, 79]  # K=3: mc1 BASE capfrac >= 20%; K>=4: capped_set.py
K_GT16 = [14, 15, 16]  # kr-vs-k, K = 18: SH_FH falls back to the diagonal step (bit-identical)
ALL = K3 + K4
UNCAPPED = [p for p in ALL if p not in CAPPED]
SCOPE = {
    "SH_HW": UNCAPPED,
    "SH_ORTHO": UNCAPPED,
    "SH_FH": [p for p in UNCAPPED if p not in K_GT16],
    "SH_TB": ALL,
}
STAGE2 = {"SH_HW": "SH_FH_HW", "SH_ORTHO": "SH_FH_ORTHO"}
ALPHA, HYP = 0.05, ["SH_HW", "SH_ORTHO", "SH_FH", "SH_TB", "SH_FH_X"]


NEED = ("err", "secs", "split", "pid", "arm", "kind")
BAD: list[str] = []


def load() -> pd.DataFrame:
    fs = sorted(glob.glob(str(RAW / "suite" / "*" / "*.csv")) + glob.glob(str(RAW / "xk3" / "*" / "*.csv")))
    rows = []
    for f in fs:
        try:
            d = pd.read_csv(f)
            ok = len(d) > 0 and all(c in d for c in NEED) and not d[list(NEED)].isna().any().any()
        except Exception:  # noqa: BLE001
            ok = False
        if ok:
            rows.append(d)
        else:
            BAD.append(f)
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=list(NEED) + ["at_cap", "children", "name", "n_train"])
    return df[df.kind == "mc"]


def markers() -> set:
    """(arm, pid) with a FAIL_MEM (<pid>.failmem) or FAIL (<pid>.fail) marker, roles suite and xk3."""
    out = set()
    for role in ("suite", "xk3"):
        for f in (RAW / role).glob("*/*"):
            stem = f.name.split(".")[0]
            if f.suffix in (".failmem", ".fail") and stem.isdigit():
                out.add((f.parent.name, int(stem)))
    return out


def n_splits() -> dict[int, int]:
    suite = json.loads((HERE / os.environ.get("MC1_SUITE", "mc1_suite.json")).read_text())
    return {p["pid"]: p.get("outer_folds", p.get("draws", 3)) for p in suite["problems"]
            if p["role"] in ("suite", "xk3") and p["kind"] == "mc"}


def boot(x: np.ndarray, n: int = 10000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    m = np.median(rng.choice(x, (n, len(x))), axis=1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95)), (int((m >= 0).sum()) + 1) / (n + 1)


def holm(ps: dict[str, float]) -> dict[str, bool]:
    order = sorted(ps, key=ps.get)
    out, k, go = {}, len(ps), True
    for i, h in enumerate(order):
        go = go and ps[h] <= ALPHA / (k - i)
        out[h] = go
    return out


def main() -> None:
    df = load()
    mk = markers()
    need = n_splits()
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).secs.sum().unstack()
    ns = df.groupby(["pid", "arm"]).split.count().unstack()
    cap = df.groupby(["pid", "arm"]).at_cap.sum().unstack()
    kids = df.groupby(["pid", "arm"]).children.sum().unstack()
    meta = df.groupby("pid")[["name", "n_train"]].first()
    # finished = all outer splits of the problem; else NaN
    fin = ns.apply(lambda col: col == pd.Series(need).reindex(col.index)) if len(ns) else ns
    e, t = e.where(fin), t.where(fin)
    miss_info: dict[str, dict] = {}

    def rel(arm: str, scope: list[int], ref: str = "BASE") -> pd.Series:
        """rel % on scope: finite where both finished, +inf where arm failed with a marker and ref finished;
        missing / failed / ref-failed problems recorded in miss_info[arm]."""
        ea = e[arm] if arm in e else pd.Series(np.nan, index=e.index, dtype=float)
        eb = e[ref] if ref in e else pd.Series(np.nan, index=e.index, dtype=float)
        out, fail, miss, bfail = {}, [], [], []
        for p in scope:
            a, b = ea.get(p, np.nan), eb.get(p, np.nan)
            if pd.isna(b):
                (bfail if (ref, p) in mk else miss).append(p)
            elif pd.notna(a):
                out[p] = 100 * (a / b - 1)
            elif (arm, p) in mk:
                out[p] = np.inf
                fail.append(p)
            else:
                miss.append(p)
        miss_info[arm] = dict(fail=fail, miss=miss, base_fail=bfail)
        return pd.Series(out, dtype=float)

    def time_ratio(arm: str, r: pd.Series, ref: str = "BASE") -> float:
        both = [p for p in r.index if np.isfinite(r[p])]
        den = t[ref].reindex(both).sum() if ref in t else 0.0
        return float(t[arm].reindex(both).sum() / den) if arm in t and den > 0 else float("nan")

    aa = rel("BASE_AA", ALL)
    aa_inc = bool(miss_info["BASE_AA"]["miss"])
    aa_f = aa[np.isfinite(aa)]
    band = float(np.percentile(aa_f.abs(), 95)) if len(aa_f) else float("nan")
    stats, inc = {}, {}
    for a in ["SH_HW", "SH_ORTHO", "SH_FH", "SH_TB"]:
        r = rel(a, SCOPE[a])
        inc[a] = bool(miss_info[a]["miss"])
        stats[a] = (r, *boot(r.values)) if len(r) else None
    # stage 2: SH_FH + the better of HW / ORTHO (lower median on its scope), when both medians < 0
    cand = [a for a in ("SH_HW", "SH_ORTHO") if stats[a] is not None and stats[a][0].median() < 0]
    fh_ok = stats["SH_FH"] is not None and stats["SH_FH"][0].median() < 0
    x = min(cand, key=lambda a: stats[a][0].median()) if cand and fh_ok else None
    s1_inc = [a for a in ("SH_HW", "SH_ORTHO", "SH_FH") if inc[a]]
    if "--stage2" in sys.argv:
        if s1_inc:
            print(f"STAGE2_INCOMPLETE stage-1 arms with missing problems: "
                  f"{ {a: miss_info[a]['miss'] for a in s1_inc} }", file=sys.stderr)
        print("NONE" if s1_inc else STAGE2[x] if x else "NONE")
        return
    print(f"markers (FAIL_MEM / FAIL): {sorted(mk)}; unreadable / empty / truncated CSVs: {BAD}")
    print(f"A/A: {len(aa)} problems, median {aa.median():+.3f}%, band (p95 |rel|) {band:.3f}%"
          + (f"; BASE_AA INCOMPLETE, missing {miss_info['BASE_AA']['miss']}" if aa_inc else "")
          + (f"; BASE_AA failed {miss_info['BASE_AA']['fail']}" if miss_info["BASE_AA"]["fail"] else ""))
    if s1_inc:
        print(f"stage 2: INCOMPLETE (stage-1 arms {s1_inc} have missing problems; re-decide after they finish)")
    if x and not s1_inc:
        a2 = STAGE2[x]
        r = rel(a2, SCOPE["SH_FH"])
        inc["SH_FH_X"] = bool(miss_info[a2]["miss"])
        stats["SH_FH_X"] = (r, *boot(r.values)) if len(r) else None
        print(f"stage 2 arm: {a2}" + (f" INCOMPLETE, missing {miss_info[a2]['miss']}" if inc["SH_FH_X"] else ""))
    else:
        stats["SH_FH_X"] = None
        inc["SH_FH_X"] = bool(s1_inc)  # stage 2 cannot be decided before stage 1 is complete
        if not s1_inc:
            print("stage 2: not run (needs SH_FH median < 0 and HW or ORTHO median < 0)")
    incomplete = [h for h in HYP if inc.get(h)] + (["BASE_AA (band)"] if aa_inc else [])
    if incomplete:
        print(f"\nINCOMPLETE (no verdict): {incomplete} have problems without a result or marker; the lines below "
              "are provisional")
    ps = {h: (stats[h][3] if stats[h] is not None else 1.0) for h in HYP}
    hz = holm(ps)
    arm_of = {**{a: a for a in HYP[:4]}, "SH_FH_X": STAGE2[x] if x else None}
    passed = {}
    for h in HYP:
        a = arm_of[h]
        if stats[h] is None:
            print(f"\n{h}: not run -> FAIL" + (" (INCOMPLETE)" if inc.get(h) else ""))
            continue
        r, lo, hi, p = stats[h]
        sc = list(r.index)
        harm = int((r > band).sum())
        aa_h = int((aa.reindex(sc).dropna() > band).sum())
        tr = time_ratio(a, r)
        r1 = r.median() < 0 and hz[h]
        r2 = harm <= aa_h + 2
        r3 = tr <= 1.35
        ok = r1 and r2 and r3 and not incomplete
        if ok:
            passed[h] = r.median()
        mi = miss_info[a]
        print(f"\n{h} ({a}): {len(r)} problems, median {r.median():+.3f}%, CI90 [{lo:+.3f}, {hi:+.3f}], "
              f"one-sided p {p:.4f}, Holm {'reject' if hz[h] else 'keep'}; better {int((r < 0).sum())}/{len(r)}")
        print(f"  failed with marker (rel +inf): {mi['fail']}; missing (no result, no marker): {mi['miss']}; "
              f"BASE failed (left out): {mi['base_fail']}")
        print(f"  R1 effect {'PASS' if r1 else 'fail'}; R2 harm {harm} <= {aa_h}+2 {'PASS' if r2 else 'fail'}; "
              f"R3 time {tr:.3f}x (paired, {int(np.isfinite(r).sum())} problems) {'PASS' if r3 else 'fail'}; "
              f"VERDICT {'INCOMPLETE' if incomplete else 'PASS' if ok else 'FAIL'}")
        for nm, s in (("K=3", [p_ for p_ in sc if p_ in K3]), ("K>=4", [p_ for p_ in sc if p_ in K4])):
            rs = r.reindex(s).dropna()
            if len(rs):
                print(f"  {nm}: {len(rs)} problems, median {rs.median():+.3f}%, better {int((rs < 0).sum())}/{len(rs)}")
        rc = rel(a, CAPPED)
        miss_info[a] = mi
        print(f"  capped (reported): " + ", ".join(f"{p_} {v:+.2f}%" for p_, v in rc.items())
              + (f"; >+5%: {[p_ for p_, v in rc.items() if v > 5]}" if (rc > 5).any() else ""))
    if passed:
        best = min(passed, key=passed.get)
        if best == "SH_FH_X":
            single = [h for h in passed if h in ("SH_FH", x)]
            sb = min((passed[h] for h in single), default=None)
            if sb is not None and not passed[best] < sb - 0.25:
                best = min(single, key=passed.get)
        print(f"\nWINNER (lowest median among passes; combo needs > 0.25 pt over its best single): {best}")
        a = arm_of[best]
        if a in e and "BASE_PC" in e:
            r = rel(a, K3, ref="BASE_PC")
            lo, hi, _ = boot(r.values)
            tr = time_ratio(a, r, ref="BASE_PC")
            mi = miss_info[a]
            print(f"K=3 adoption check (mc1 SH_ALL rule) {a} vs BASE_PC: median {r.median():+.3f}%, CI90 hi {hi:+.3f} "
                  f"(<= +0.5), harm {int((r > band).sum())}, time {tr:.2f}x (<= 1.0; paired)"
                  + (f"; INCOMPLETE, missing {mi['miss']}" if mi["miss"] else "")
                  + (f"; failed (+inf) {mi['fail']}" if mi["fail"] else "")
                  + (f"; BASE_PC failed {mi['base_fail']}" if mi["base_fail"] else ""))
    elif incomplete:
        print("\nINCOMPLETE (no verdict): no winner is named until every run hypothesis is complete.")
    else:
        print("\nNo arm passes: today's shared algorithm stays.")
    # reported: per-problem table
    arms = [c for c in ["BASE_PC", "SH_HW", "SH_ORTHO", "SH_FH", "SH_TB", "SH_FH_HW", "SH_FH_ORTHO", "BASE_AA"] if c in e]
    tab = meta.reindex(ALL).assign(capped=[p_ in CAPPED for p_ in ALL], base=e.BASE.reindex(ALL).round(5))
    for a in arms:
        tab[a] = (100 * (e[a] / e.BASE - 1)).reindex(ALL).round(2)
    tab["base_atcap"] = (cap.BASE / kids.BASE).reindex(ALL).round(2)
    print("\nrel % vs BASE per problem:\n" + tab.to_string())
    print("\ntime ratio vs BASE (paired: problems both finished):\n" + pd.Series(
        {a: t[a][t[a].notna() & t.BASE.notna()].sum() / t.BASE[t[a].notna() & t.BASE.notna()].sum() for a in arms},
        dtype=float).round(3).to_string())


if __name__ == "__main__":
    main()
