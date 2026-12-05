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


def load() -> pd.DataFrame:
    fs = glob.glob(str(RAW / "suite" / "*" / "*.csv")) + glob.glob(str(RAW / "xk3" / "*" / "*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return df[df.kind == "mc"]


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
    e = df.groupby(["pid", "arm"]).err.mean().unstack()
    t = df.groupby(["pid", "arm"]).secs.sum().unstack()
    ns = df.groupby(["pid", "arm"]).split.count().unstack()
    cap = df.groupby(["pid", "arm"]).at_cap.sum().unstack()
    kids = df.groupby(["pid", "arm"]).children.sum().unstack()
    meta = df.groupby("pid")[["name", "n_train"]].first()

    def rel(arm: str, scope: list[int]) -> pd.Series:
        if arm not in e:
            return pd.Series(dtype=float)
        r = (100 * (e[arm] / e.BASE - 1)).reindex(scope)
        ok = (ns[arm] == ns.BASE).reindex(scope).fillna(False).astype(bool)
        return r[ok].dropna()

    aa = rel("BASE_AA", ALL)
    band = float(np.percentile(aa.abs(), 95))
    stats = {}
    for a in ["SH_HW", "SH_ORTHO", "SH_FH", "SH_TB"]:
        r = rel(a, SCOPE[a])
        stats[a] = (r, *boot(r.values)) if len(r) else None
    # stage 2: SH_FH + the better of HW / ORTHO (lower median on its scope), when both medians < 0
    cand = [a for a in ("SH_HW", "SH_ORTHO") if stats[a] is not None and stats[a][0].median() < 0]
    fh_ok = stats["SH_FH"] is not None and stats["SH_FH"][0].median() < 0
    x = min(cand, key=lambda a: stats[a][0].median()) if cand and fh_ok else None
    if "--stage2" in sys.argv:
        print(STAGE2[x] if x else "NONE")
        return
    print(f"A/A: {len(aa)} problems, median {aa.median():+.3f}%, band (p95 |rel|) {band:.3f}%")
    if x:
        a2 = STAGE2[x]
        r = rel(a2, SCOPE["SH_FH"])
        stats["SH_FH_X"] = (r, *boot(r.values)) if len(r) == len(SCOPE["SH_FH"]) else None
        print(f"stage 2 arm: {a2}" + ("" if stats["SH_FH_X"] else " (incomplete or not run: p = 1)"))
    else:
        stats["SH_FH_X"] = None
        print("stage 2: not run (needs SH_FH median < 0 and HW or ORTHO median < 0)")
    ps = {h: (stats[h][3] if stats[h] is not None else 1.0) for h in HYP}
    hz = holm(ps)
    arm_of = {**{a: a for a in HYP[:4]}, "SH_FH_X": STAGE2[x] if x else None}
    passed = {}
    for h in HYP:
        a = arm_of[h]
        if stats[h] is None:
            print(f"\n{h}: not run / incomplete -> FAIL")
            continue
        r, lo, hi, p = stats[h]
        sc = list(r.index)
        harm = int((r > band).sum())
        aa_h = int((aa.reindex(sc).dropna() > band).sum())
        tr = t[a].reindex(sc).sum() / t.BASE.reindex(sc).sum()
        r1 = r.median() < 0 and hz[h]
        r2 = harm <= aa_h + 2
        r3 = tr <= 1.35
        ok = r1 and r2 and r3
        if ok:
            passed[h] = r.median()
        print(f"\n{h} ({a}): {len(r)} problems, median {r.median():+.3f}%, CI90 [{lo:+.3f}, {hi:+.3f}], "
              f"one-sided p {p:.4f}, Holm {'reject' if hz[h] else 'keep'}; better {int((r < 0).sum())}/{len(r)}")
        print(f"  R1 effect {'PASS' if r1 else 'fail'}; R2 harm {harm} <= {aa_h}+2 {'PASS' if r2 else 'fail'}; "
              f"R3 time {tr:.3f}x {'PASS' if r3 else 'fail'}; VERDICT {'PASS' if ok else 'FAIL'}")
        for nm, s in (("K=3", [p_ for p_ in sc if p_ in K3]), ("K>=4", [p_ for p_ in sc if p_ in K4])):
            rs = r.reindex(s).dropna()
            if len(rs):
                print(f"  {nm}: {len(rs)} problems, median {rs.median():+.3f}%, better {int((rs < 0).sum())}/{len(rs)}")
        rc = rel(a, CAPPED)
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
            r = (100 * (e[a] / e.BASE_PC - 1)).reindex(K3).dropna()
            lo, hi, _ = boot(r.values)
            tr = t[a].reindex(r.index).sum() / t.BASE_PC.reindex(r.index).sum()
            print(f"K=3 adoption check (mc1 SH_ALL rule) {a} vs BASE_PC: median {r.median():+.3f}%, CI90 hi {hi:+.3f} "
                  f"(<= +0.5), harm {int((r > band).sum())}, time {tr:.2f}x (<= 1.0)")
    else:
        print("\nNo arm passes: today's shared algorithm stays.")
    # reported: per-problem table
    arms = [c for c in ["BASE_PC", "SH_HW", "SH_ORTHO", "SH_FH", "SH_TB", "SH_FH_HW", "SH_FH_ORTHO", "BASE_AA"] if c in e]
    tab = meta.reindex(ALL).assign(capped=[p_ in CAPPED for p_ in ALL], base=e.BASE.reindex(ALL).round(5))
    for a in arms:
        tab[a] = (100 * (e[a] / e.BASE - 1)).reindex(ALL).round(2)
    tab["base_atcap"] = (cap.BASE / kids.BASE).reindex(ALL).round(2)
    print("\nrel % vs BASE per problem:\n" + tab.to_string())
    print("\ntime ratio vs BASE (all problems):\n" + (t[arms].sum() / t.BASE.sum()).round(3).to_string())


if __name__ == "__main__":
    main()
