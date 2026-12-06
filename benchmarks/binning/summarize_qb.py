"""Task QB summary (PREREG.md section 5-6).

    QB_RAW=... QB_SUITE=... python summarize_qb.py [--aa-raw DIR] [--desc desc.csv]

--aa-raw: a miter-dev raw/suite dir with BASE and BASE_AA (the pool run) for the D band; default: this raw's own
BASE_AA if present. --desc: per-problem descriptors (written by `python summarize_qb.py describe OUT.csv`).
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
RAW = Path(os.environ.get("QB_RAW", HERE / "raw"))
SUITE = json.loads(Path(os.environ.get("QB_SUITE", HERE / "qb_suite.json")).read_text())


def load(role: str) -> pd.DataFrame:
    fs = glob.glob(str(RAW / role / "*" / "*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def band(raw_suite: Path, pids) -> float:
    def m(a):
        return pd.concat([pd.read_csv(f) for f in glob.glob(str(raw_suite / a / "*.csv"))]).groupby("pid").err.mean()
    r = (100 * (m("BASE_AA") / m("BASE") - 1)).dropna()
    r = r[r.index.isin(pids)]
    return float(r.abs().quantile(0.95)), r


def boot_ci(x, it=10000, q=(5, 95), seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), (it, len(x)))], axis=1)
    return np.percentile(meds, q)


def size_bin(n):
    return "<=1k" if n <= 1000 else ("1k-10k" if n <= 10000 else ">10k")


def describe(out: str) -> None:
    """Per-problem label-free descriptors on the first outer split's training rows (run_qb's loader/splits)."""
    sys.path.insert(0, str(HERE))
    import run_qb as r
    from qb_rule import describe_frame, row_scale_spread
    rows = []
    for p in SUITE["problems"]:
        try:
            X, y, kind = r._load(p["entry"])
        except Exception as ex:  # noqa: BLE001
            print("ERR", p["pid"], p["name"], ex, flush=True)
            continue
        pool, _ = r._outer(p, X, y, kind)[0]
        Xt = X.iloc[np.asarray(pool)]
        d = describe_frame(Xt)
        d64 = d[d.ndist >= 64] if len(d) else d
        rows.append(dict(pid=p["pid"], role=p["role"], n_num=len(d), n_num64=len(d64),
                         share_switch=float(d.switch.mean()) if len(d) else 0.0,
                         med_h64=float(d64.h64.median()) if len(d64) else np.nan,
                         min_h64=float(d64.h64.min()) if len(d64) else np.nan,
                         med_skew=float(d["skew"].abs().median()) if len(d) else np.nan,
                         med_tail=float(d["tail"].median()) if len(d) else np.nan,
                         row_scale=row_scale_spread(Xt)))
        print(json.dumps(rows[-1]), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main(argv) -> None:
    aa_raw = Path(argv[argv.index("--aa-raw") + 1]) if "--aa-raw" in argv else None
    desc = pd.read_csv(argv[argv.index("--desc") + 1]).set_index("pid") if "--desc" in argv else None
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    for role in ("suite", "hv"):
        df = load(role)
        if df.empty:
            continue
        e = df.groupby(["pid", "arm"]).err.mean().unstack()
        t = df.groupby(["pid", "arm"]).secs.sum().unstack()
        n_s = df.groupby(["pid", "arm"]).split.count().unstack()
        meta = df.groupby("pid")[["name", "kind", "form", "n_train"]].first()
        cop = (df[df.arm == "QB"].groupby("pid").copied.min() if "copied" in df and "QB" in set(df.arm)
               else pd.Series(dtype=float))
        nq = df[df.arm == "QB"].groupby("pid").nq.median() if "QB" in set(df.arm) else pd.Series(dtype=float)
        if "BASE" not in e:
            continue
        full = n_s.eq(n_s.max(axis=1), axis=0)
        print(f"\n===== role {role}: {len(e)} problems; arms {list(e.columns)}")
        if role == "suite" and aa_raw is not None:
            bd, _ = band(aa_raw, e.index)
        elif "BASE_AA" in e:
            r = (100 * (e.BASE_AA / e.BASE - 1)).dropna()
            bd = float(r.abs().quantile(0.95))
        else:
            bd = np.nan
        print(f"A/A band (95th pct |rel|): {bd:.2f}%")
        tab = meta.copy()
        tab["bin"] = [size_bin(n) for n in tab.n_train]
        for a in e.columns:
            if a == "BASE":
                continue
            tab[a] = 100 * (e[a] / e.BASE - 1)
        tab["QB_copied"] = cop.reindex(tab.index) if "QB" in e else np.nan
        tab["QB_nq"] = nq.reindex(tab.index)
        if desc is not None:
            tab = tab.join(desc.drop(columns=["role"], errors="ignore"))
        print(tab.round(3).to_string())
        print("\ntotal seconds per arm:\n", t.sum().round(0).to_string())
        for a in [c for c in e.columns if c != "BASE"]:
            ok = full[a] & full["BASE"]
            rel = tab.loc[ok, a].dropna()
            ch = rel[tab.loc[rel.index, "QB_copied"].fillna(0) == 0] if a.startswith("QB") else rel
            if len(ch) == 0:
                continue
            lo, hi = boot_ci(ch)
            print(f"{a:11s} vs BASE: changed {len(ch)}/{len(rel)} median {ch.median():+.2f}% CI90 [{lo:+.2f}, {hi:+.2f}] "
                  f"better {int((ch < 0).sum())} worse {int((ch > 0).sum())} >band {int((ch > bd).sum())} "
                  f">band+1 {int((ch > bd + 1).sum())} worst {ch.max():+.2f}% ({tab.loc[ch.idxmax(), 'name']}) "
                  f"time {t.loc[ok, a].sum() / t.loc[ok, 'BASE'].sum():.2f}x")
        if role == "suite" and {"QB", "QUANT"} <= set(e.columns):
            ok = full.QB & full.QUANT & full.BASE
            w = tab[ok & (tab.QUANT < -bd)]
            print(f"\nDECISION (PREREG 5) band {bd:.2f}%:")
            ch = tab[ok & (tab.QB_copied.fillna(0) == 0)].QB.dropna()
            print(f" 1 median QB (changed) {ch.median():+.3f}% <= 0: {ch.median() <= 0}")
            print(f" 2 no problem > band+1 ({bd + 1:.2f}%): worst {ch.max():+.2f}% -> {bool((ch <= bd + 1).all())}")
            print(f" 3 QUANT winners (>{bd:.2f}% better): {len(w)}; median QUANT {w.QUANT.median():+.2f}% "
                  f"QB {w.QB.median():+.2f}% -> {bool(w.QB.median() <= 0.5 * w.QUANT.median()) if len(w) else 'n/a'}; "
                  f"hill-valley QB {tab.QB.get(49, np.nan):+.1f}% (<= -50%: {tab.QB.get(49, 0) <= -50})")
            tt = t.loc[ok, "QB"].sum() / t.loc[ok, "BASE"].sum()
            print(f" 4 time QB/BASE {tt:.2f}x <= 1.35: {tt <= 1.35}")
            if "OBL_QBINS" in e:  # AMENDMENT_1: the same four rules, over all problems (it changes every oblique fit)
                ok2 = full.OBL_QBINS & full.BASE & full.QUANT
                o = tab[ok2].OBL_QBINS.dropna()
                w2 = tab[ok2 & (tab.QUANT < -bd)]
                t2 = t.loc[ok2, "OBL_QBINS"].sum() / t.loc[ok2, "BASE"].sum()
                print(f" OBL_QBINS (AMENDMENT_1): n {len(o)} median {o.median():+.3f}% (<=0: {o.median() <= 0}); "
                      f"worst {o.max():+.2f}% (<= {bd + 1:.2f}: {bool((o <= bd + 1).all())}); QUANT winners median "
                      f"{w2.OBL_QBINS.median():+.2f}% vs QUANT {w2.QUANT.median():+.2f}%; hill-valley "
                      f"{tab.OBL_QBINS.get(49, np.nan):+.1f}%; time {t2:.2f}x")
            for key, g in tab[ok].groupby(["kind", "bin", "form"]):
                print(f"   bucket {key}: n {len(g)} QUANT med {g.QUANT.median():+.2f}% QB med {g.QB.median():+.2f}% "
                      f"QB changed {int((g.QB_copied.fillna(0) == 0).sum())}")
        if desc is not None and "QUANT" in tab:
            print("\nSpearman with QUANT gain (rel %):")
            for c in ["share_switch", "med_h64", "min_h64", "med_skew", "med_tail", "row_scale"]:
                if c in tab:
                    print(f"  {c}: {tab[[c, 'QUANT']].dropna().corr(method='spearman').iloc[0, 1]:+.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "describe":
        describe(sys.argv[2])
    else:
        main(sys.argv)
