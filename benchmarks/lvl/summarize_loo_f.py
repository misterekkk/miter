"""LOO_F decision summary (PREREG_LOO_F.md here = notes/lvl/PREREG_LOO_F.md, section 5). Same raws as LVL.

    python summarize_loo_f.py RAW_DIR AA_DIR

AMENDMENT_1 (notes/lvl/AMENDMENT_1.md, analysis only): as summarize_lvl.py. Expected problems from the suite; a
problem where BASE finished and LOO_F has a FAIL_MEM / FAIL marker counts rel = +inf (a harm; in the median when in
scope); a missing result without a marker -> INCOMPLETE (no verdict for either type, Holm couples them); the CPU
ratio is paired (problems both arms finished); unreadable / empty / truncated CSVs count as absent and are listed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from summarize_lvl import (
    HARM_SLACK,
    NEAR_ZERO,
    TYPES,
    aa_band,
    band_of,
    boot_p,
    holm,
    load,
    markers,
    paired,
    per_problem,
)

ARM = "LOO_F"
ALPHA = 0.05
PROMOTE_MEDIAN = -0.01  # owner bar: default-change proposal only if median <= -1% ...
BLOWUP = 0.10  # ... and no all-categorical problem worse than +10%
# The set has no all-categorical problem (checked from the cached data before the run, PREREG_LOO_F §2), so the
# owner's blow-up bar is applied to the categorical-majority problems (>= 50% categorical columns), sbsm and mid:
# regime_alimentaire 16/19, CKD 15/28, cylinder-bands 19/37, Internet-Advertisements 1555/1558, Skin_Cancer 20/25.
ALL_CAT_PIDS: list[int] = [42, 43, 46, 51, 54]


def report(raw: Path, aa_dir: Path, role: str, decide: bool) -> None:
    bad: list[str] = []
    df = load(raw / role, bad=bad)
    if not len(df) or ARM not in set(df.arm):
        print(f"{role}: no {ARM} results" + (" -> INCOMPLETE (no verdict)" if decide else ""))
        return
    mk = markers(raw / role)
    e, t, meta = per_problem(df, role)
    aa = aa_band(aa_dir, meta)
    base_e = e["BASE"] if "BASE" in e else pd.Series(np.nan, index=meta.index)
    nz = base_e < NEAR_ZERO
    print(f"\n== {role}: {len(meta)} problems in the suite; near-zero {list(meta.name[nz])}; markers {sorted(mk)}; "
          f"unreadable CSVs {bad}")
    res, pvals, incomplete = {}, {}, []
    for kind, label in TYPES.items():
        scope = meta.index[(meta.kind == kind) & base_e.notna() & ~nz]
        allk = meta.index[meta.kind == kind]
        ps = paired(e, t, mk, ARM, "BASE", allk)
        rel = ps["rel"].reindex([p for p in scope if p in ps["rel"].index])
        nz_fail = [p for p in ps["fail"] if p not in set(scope)]
        if ps["miss"]:
            incomplete.append(kind)
        if not len(rel):
            print(f"{label:10s} no problem in scope; missing {ps['miss']}")
            continue
        band, aaharm, n_aa = band_of(aa, kind)
        p, lo, hi = boot_p(rel.to_numpy())
        tr = ps["time"]
        harm = int((rel > band).sum()) + len(nz_fail)
        res[kind] = dict(rel=rel, p=p, lo=lo, hi=hi, band=band, aaharm=aaharm, time=tr, harm=harm)
        pvals[kind] = p
        print(f"{label:10s} n={len(rel):2d} median {100 * rel.median():+.2f}% [90% CI {100 * lo:+.2f}, {100 * hi:+.2f}] "
              f"p={p:.4f} better {int((rel < 0).sum())}/{len(rel)} worst {100 * rel.max():+.2f}% "
              f"harm {harm} (band {100 * band:.2f}%, AAharm {aaharm}) CPU x{tr:.2f} (paired, {ps['n_both']}); "
              f"failed(+inf) {ps['fail']}; missing {ps['miss']}; BASE failed {ps['ref_fail']}")
    if decide:
        hz = holm(pvals)
        print(f"\n== decision (Holm over the {len(pvals)} types, alpha {ALPHA})")
        if incomplete:
            print(f"INCOMPLETE (no verdict): {incomplete} have problems without a result or marker; the lines below "
                  "are provisional")
        for kind, r in res.items():
            ok1 = hz[kind][0] and r["rel"].median() < 0
            ok2 = r["harm"] <= r["aaharm"] + HARM_SLACK
            print(f"{TYPES[kind]}: R1 effect p={r['p']:.4f} vs {hz[kind][1]:.4f} -> {'PASS' if ok1 else 'FAIL'}; "
                  f"R2 harm -> {'PASS' if ok2 else 'FAIL'}; => "
                  f"{'INCOMPLETE' if incomplete else 'PASS' if ok1 and ok2 else 'FAIL'}")
            allrel = e[ARM] / base_e - 1  # any type: the bar is about categorical-heavy data
            allrel[[p for p in meta.index if (ARM, p) in mk and pd.isna(e[ARM].get(p)) and pd.notna(base_e.get(p))]] = np.inf
            mid = load(raw / "mid")
            if len(mid) and ARM in set(mid.arm):
                em = per_problem(mid, "mid")[0]
                mkm = markers(raw / "mid")
                rm = em[ARM] / em["BASE"] - 1
                rm[[p for p in em.index if (ARM, p) in mkm and pd.isna(em[ARM].get(p)) and pd.notna(em["BASE"].get(p))]] = np.inf
                allrel = pd.concat([allrel, rm])
            cat = allrel.reindex([p for p in ALL_CAT_PIDS if p in allrel.index]).dropna()
            blow = cat[cat > BLOWUP]
            promote = ok1 and ok2 and r["rel"].median() <= PROMOTE_MEDIAN and blow.empty and not incomplete
            print(f"   owner bar: median {100 * r['rel'].median():+.2f}% <= -1%, categorical-majority worst "
                  f"{100 * cat.max() if len(cat) else float('nan'):+.2f}% ({len(cat)} problems), blow-ups "
                  f"{list(blow.index)} -> {'PROMOTE (default-change proposal)' if promote else 'no promotion'}")
    tab = meta[["name", "kind", "n_train"]].copy()
    tab["BASE"] = base_e.round(5)
    tab[ARM] = e[ARM].round(5)
    tab["rel%"] = (100 * (e[ARM] / base_e - 1)).round(2)
    tab["cat_major"] = tab.index.isin(ALL_CAT_PIDS)
    tab["cpu_ratio"] = (t[ARM] / t["BASE"]).round(2) if "BASE" in t else np.nan
    print(tab.to_string())
    both = [p for p in meta.index if pd.notna(e[ARM].get(p)) and pd.notna(base_e.get(p))]
    print(f"CPU seconds over the {len(both)} problems both finished: BASE {t['BASE'].reindex(both).sum():.0f}, "
          f"{ARM} {t[ARM].reindex(both).sum():.0f}")


def main() -> None:
    raw, aa_dir = Path(sys.argv[1]), Path(sys.argv[2])
    report(raw, aa_dir, "sbsm", decide=True)
    report(raw, aa_dir, "mid", decide=False)


if __name__ == "__main__":
    np.seterr(all="ignore")
    pd.set_option("display.width", 200)
    main()
