"""LOO_F decision summary (PREREG_LOO_F.md here = notes/lvl/PREREG_LOO_F.md, section 5). Same raws as LVL.

    python summarize_loo_f.py RAW_DIR AA_DIR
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
    df = load(raw / role)
    if not len(df) or ARM not in set(df.arm):
        print(f"{role}: no {ARM} results")
        return
    e, t, meta = per_problem(df)
    aa = aa_band(aa_dir, meta)
    nz = e["BASE"] < NEAR_ZERO
    print(f"\n== {role}: {len(meta)} problems; near-zero {list(meta.name[nz])}")
    res, pvals = {}, {}
    for kind, label in TYPES.items():
        scope = meta.index[(meta.kind == kind) & ~nz.reindex(meta.index, fill_value=True)]
        allk = meta.index[meta.kind == kind]
        rel = (e.loc[scope, ARM] / e.loc[scope, "BASE"] - 1).dropna()
        if not len(rel):
            continue
        band, aaharm, n_aa = band_of(aa, kind)
        p, lo, hi = boot_p(rel.to_numpy())
        tr = float(t.loc[allk, ARM].sum() / t.loc[allk, "BASE"].sum())
        res[kind] = dict(rel=rel, p=p, lo=lo, hi=hi, band=band, aaharm=aaharm, time=tr)
        pvals[kind] = p
        print(f"{label:10s} n={len(rel):2d} median {100 * rel.median():+.2f}% [90% CI {100 * lo:+.2f}, {100 * hi:+.2f}] "
              f"p={p:.4f} better {int((rel < 0).sum())}/{len(rel)} worst {100 * rel.max():+.2f}% "
              f"harm {int((rel > band).sum())} (band {100 * band:.2f}%, AAharm {aaharm}) CPU x{tr:.2f}")
    if decide:
        hz = holm(pvals)
        print(f"\n== decision (Holm over the {len(pvals)} types, alpha {ALPHA})")
        for kind, r in res.items():
            ok1 = hz[kind][0] and r["rel"].median() < 0
            ok2 = int((r["rel"] > r["band"]).sum()) <= r["aaharm"] + HARM_SLACK
            print(f"{TYPES[kind]}: R1 effect p={r['p']:.4f} vs {hz[kind][1]:.4f} -> {'PASS' if ok1 else 'FAIL'}; "
                  f"R2 harm -> {'PASS' if ok2 else 'FAIL'}; => {'PASS' if ok1 and ok2 else 'FAIL'}")
            allrel = e[ARM] / e["BASE"] - 1  # any type: the bar is about categorical-heavy data
            mid = load(raw / "mid")
            if len(mid) and ARM in set(mid.arm):
                em = per_problem(mid)[0]
                allrel = pd.concat([allrel, em[ARM] / em["BASE"] - 1])
            cat = allrel.reindex([p for p in ALL_CAT_PIDS if p in allrel.index]).dropna()
            blow = cat[cat > BLOWUP]
            promote = ok1 and ok2 and r["rel"].median() <= PROMOTE_MEDIAN and blow.empty
            print(f"   owner bar: median {100 * r['rel'].median():+.2f}% <= -1%, categorical-majority worst "
                  f"{100 * cat.max() if len(cat) else float('nan'):+.2f}% ({len(cat)} problems), blow-ups "
                  f"{list(blow.index)} -> {'PROMOTE (default-change proposal)' if promote else 'no promotion'}")
    tab = meta[["name", "kind", "n_train"]].copy()
    tab["BASE"] = e["BASE"].round(5)
    tab[ARM] = e[ARM].round(5)
    tab["rel%"] = (100 * (e[ARM] / e["BASE"] - 1)).round(2)
    tab["cat_major"] = tab.index.isin(ALL_CAT_PIDS)
    tab["cpu_ratio"] = (t[ARM] / t["BASE"]).round(2)
    print(tab.to_string())
    print(f"CPU seconds: BASE {t['BASE'].sum():.0f}, {ARM} {t[ARM].sum():.0f}")


def main() -> None:
    raw, aa_dir = Path(sys.argv[1]), Path(sys.argv[2])
    report(raw, aa_dir, "sbsm", decide=True)
    report(raw, aa_dir, "mid", decide=False)


if __name__ == "__main__":
    np.seterr(all="ignore")
    pd.set_option("display.width", 200)
    main()
