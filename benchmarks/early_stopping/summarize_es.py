"""ES summary (PREREG §7-§8): decision rules for the primaries, v3 reported statistics, diagnostics.

    ES_RAW=... python summarize_es.py --role suite [--ref notes/miter_dev/raw/suite] [--out summary.md]

Reads RAW/<role>/LOG_<ARM>/*.csv (all arms decided at run time), RAW/<role>/AAF_ES_BASE/*.csv (A/A with redrawn
bag folds) and the reference pool CSVs (CB, LGB, XGB) for rule 2.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import es_rules as R  # noqa: E402
import report_stats as RS  # noqa: E402

RAW = Path(os.environ.get("ES_RAW", HERE / "raw"))
PRIMARIES = ["ES_MCS50", "ES_FIX100"]
ALPHA = 0.05
NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}
B = 10000


def load(role, name):
    d = RAW / role / name
    fs = sorted(d.glob("*.csv")) if d.exists() else []
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def per_problem(df):
    return df.groupby("pid").agg(err=("err", "mean"), oof=("oof_err", "mean"), kind=("kind", "first"),
                                 name=("name", "first"), n_fit=("n_fit", "median"), nsplit=("split", "nunique"),
                                 n_gated=("n_gated", "sum"), le5=("trees_le5", "sum"), trunc=("trunc", "sum"),
                                 trees_gated=("trees_gated", "median"), n_test=("n_test", "median"),
                                 n_train=("n_train", "median"))


def boot_p(rel, seed=0):
    """One-sided bootstrap p for median < 0: share of bootstrap medians >= 0; and the 90% CI."""
    rng = np.random.default_rng(seed)
    meds = np.median(rel[rng.integers(0, len(rel), (B, len(rel)))], axis=1)
    return float(np.mean(meds >= 0)), (float(np.quantile(meds, 0.05)), float(np.quantile(meds, 0.95)))


def elo(errs: pd.DataFrame, anchor="CB"):
    """Bradley-Terry Elo from per-problem errors (columns = methods), ties 0.5, anchored at anchor = 1000."""
    cols = list(errs.columns)
    k = len(cols)
    w = np.zeros((k, k))
    for _, r in errs.iterrows():
        for i in range(k):
            for j in range(k):
                if i != j:
                    w[i, j] += 1.0 if r.iloc[i] < r.iloc[j] else 0.5 if r.iloc[i] == r.iloc[j] else 0.0
    s = np.ones(k)
    for _ in range(2000):  # MM algorithm (Hunter 2004), with a tiny prior win against each method
        num = w.sum(1) + 0.01
        den = np.array([sum((w[i, j] + w[j, i] + 0.02) / (s[i] + s[j]) for j in range(k) if j != i) for i in range(k)])
        s = num / den
        s /= np.exp(np.mean(np.log(s)))
    e = 400 * np.log10(s)
    return dict(zip(cols, e - e[cols.index(anchor)] + 1000, strict=True))


def main():
    a = sys.argv
    role = a[a.index("--role") + 1] if "--role" in a else "suite"
    ref_dir = Path(a[a.index("--ref") + 1]) if "--ref" in a else None
    L = []
    P = {arm: per_problem(load(role, f"LOG_{arm}")) for arm in R.ARMS}
    base = P["ES_BASE"]
    aa = per_problem(load(role, "AAF_ES_BASE")) if (RAW / role / "AAF_ES_BASE").exists() else None
    raw_base = load(role, "LOG_ES_BASE")
    # scope: problems run (estimated n_fit < 5k), all splits present, at least one gated child, BASE not near-zero
    complete = base[base.nsplit == base.nsplit.max()]
    gated = complete[complete.n_gated > 0]
    nz = gated[[e < NEAR_ZERO[k] for e, k in zip(gated.err, gated.kind, strict=True)]]
    scope = gated.drop(nz.index)
    L.append(f"# ES summary ({role})\n")
    L.append(f"problems with results {len(base)}, complete {len(complete)}, with gated children {len(gated)}, "
             f"near-zero left out {len(nz)} ({', '.join(nz.name)}), in scope N = {len(scope)} "
             f"(binary {sum(scope.kind == 'clf')}, multiclass {sum(scope.kind == 'mc')}, regression {sum(scope.kind == 'reg')})\n")
    # rule 4: problems without gated children must be identical in every arm
    ungated = complete[complete.n_gated == 0].index
    r4 = all(np.array_equal(P[arm].loc[ungated, "err"].values, base.loc[ungated, "err"].values) for arm in R.ARMS)
    L.append(f"rule 4 (no change outside the gate, {len(ungated)} problems): {'PASS' if r4 else 'FAIL'}\n")

    def rel_of(arm, idx=scope.index):
        return (100 * (P[arm].loc[idx, "err"] / base.loc[idx, "err"] - 1)).values

    # A/A band per type (fold-redrawn), and AAharm
    band, aaharm = {}, 0
    if aa is not None:
        rel_aa = 100 * (aa.loc[scope.index, "err"] / base.loc[scope.index, "err"] - 1)
        for kd in ("clf", "mc", "reg"):
            m = scope.kind == kd
            if m.any():
                band[kd] = float(np.quantile(np.abs(rel_aa[m]), 0.95))
                aaharm += int(np.sum(rel_aa[m] > band[kd]))
        L.append("A/A (redrawn bag folds) band per type: " + ", ".join(f"{k} {v:.2f}%" for k, v in band.items())
                 + f"; AAharm {aaharm}; A/A median {np.median(rel_aa):+.3f}%\n")
    else:
        L.append("A/A (AAF) missing: rule 3 cannot be evaluated -> no adoption\n")

    # NB per-problem scale (v3 §1.2)
    def nb_harm(name_csv):
        df = load(role, name_csv).set_index(["pid", "split"])
        b = raw_base.set_index(["pid", "split"])
        cnt = 0
        for pid in scope.index:
            d = 100 * (df.loc[pid, "err"] / b.loc[pid, "err"] - 1)
            sc = RS.nb_scale(d.values, scope.loc[pid, "n_test"], scope.loc[pid, "n_train"])
            rel_p = 100 * (df.loc[pid, "err"].mean() / b.loc[pid, "err"].mean() - 1)
            cnt += bool(sc > 0 and rel_p / sc > 1.645)
        return cnt

    nb_aa = nb_harm("AAF_ES_BASE") if aa is not None else None
    # reference pool for rule 2
    ref = {}
    if ref_dir is not None:
        for lib in ("CB", "LGB", "XGB"):
            fs = sorted((ref_dir / lib).glob("*.csv"))
            if fs:
                df = pd.concat([pd.read_csv(f) for f in fs])
                g = df.groupby("pid").agg(err=("err", "mean"), ns=("split", "nunique"))
                ref[lib] = g[g.ns == 3].err
    bins = {"<1k": scope.n_fit < 1000, "1k-5k": scope.n_fit >= 1000}

    def elo_ok(arm):
        if len(ref) < 3:
            return None, "reference pool missing"
        idx = scope.index.intersection(ref["CB"].index).intersection(ref["LGB"].index).intersection(ref["XGB"].index)
        out, ok = [], True
        for bn, msk in [("all", pd.Series(True, index=scope.index))] + list(bins.items()):
            ii = idx.intersection(scope.index[msk.values])
            if len(ii) < 3:
                continue
            e_arm = elo(pd.DataFrame({"X": P[arm].loc[ii, "err"], **{k: v.loc[ii] for k, v in ref.items()}}))["X"]
            e_b = elo(pd.DataFrame({"X": base.loc[ii, "err"], **{k: v.loc[ii] for k, v in ref.items()}}))["X"]
            ok &= e_arm >= e_b - 1e-9
            out.append(f"{bn} {e_arm:.0f} vs BASE {e_b:.0f} (N {len(ii)})")
        return (ok, "; ".join(out)) if out else (None, "fewer than 3 problems with reference results")

    # primaries: Holm over the bootstrap p of the median
    res = {}
    for arm in R.ARMS[1:]:
        rel = rel_of(arm)
        p, ci = boot_p(rel)
        harm = sum(int(np.sum(rel[(scope.kind == kd).values] > band[kd])) for kd in band) if band else None
        e_ok, e_txt = elo_ok(arm)
        res[arm] = dict(rel=rel, p=p, ci=ci, harm=harm, elo_ok=e_ok, elo=e_txt, st=RS.summarize(rel))
    order = sorted(PRIMARIES, key=lambda x: res[x]["p"])
    holm, still = {}, True
    for i, arm in enumerate(order):
        thr = ALPHA / (len(order) - i)
        holm[arm] = still and res[arm]["p"] < thr and np.median(res[arm]["rel"]) < 0
        still = holm[arm]
    L.append("\n## Decision (primaries, METHODOLOGY_v2 §4; Holm over 2 on the one-sided bootstrap p of the median)\n")
    L.append("| arm | N | median rel % | 90% CI | boot p | rule 1 (Holm) | harm / AAharm+2 | rule 3 | Elo (rule 2) | rule 4 | verdict |")
    L.append("|---|---:|---:|---|---:|---|---|---|---|---|---|")
    for arm in PRIMARIES:
        r = res[arm]
        r3 = r["harm"] is not None and r["harm"] <= aaharm + 2
        r2 = r["elo_ok"] is True
        v = "PASS" if (holm[arm] and r3 and r2 and r4) else "FAIL"
        L.append(f"| {arm} | {len(r['rel'])} | {np.median(r['rel']):+.3f} | [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                 f"{r['p']:.4f} | {'pass' if holm[arm] else 'fail'} | {r['harm']} / {aaharm + 2} | "
                 f"{'pass' if r3 else 'fail'} | {'pass' if r2 else 'fail' if r['elo_ok'] is False else 'n/a'}: {r['elo']} | "
                 f"{'pass' if r4 else 'fail'} | **{v}** |")
    L.append("\nRule 5 (time): replay arms add no fitting; ES_MCS / ES_BAGT would add per-row grid evaluation in a "
             f"library (logging overhead here: {raw_base.secs_log.sum() / max(raw_base.secs_union.sum(), 1e-9):.2f}x of the fit time, "
             "an upper bound).\n")
    L.append("\n## All arms: v2 numbers, v3 reported statistics, diagnostics\n")
    L.append("| arm | median rel % [90% CI] | HL [90% Wilcoxon] | Wilcoxon p< | P(better >0.5%) / P(ROPE) / P(worse) | harm | NB-harm | children <=5 trees (BASE) | median T gated (BASE) | trunc | OOF-test optimism vs BASE |")
    L.append("|---|---|---|---:|---|---:|---:|---|---|---:|---:|")
    opt_b = float(np.mean(base.loc[scope.index, "oof"] - base.loc[scope.index, "err"]))
    for arm in R.ARMS[1:]:
        r, s = res[arm], res[arm]["st"]
        pa = P[arm].loc[scope.index]
        opt = float(np.mean(pa.oof - pa.err)) - opt_b
        L.append(f"| {arm} | {s['median']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {s['hl']:+.3f} "
                 f"[{s['wci_lo']:+.3f}, {s['wci_hi']:+.3f}] | {s['p_wilcoxon_less']:.3g} | {s['p_better_rope']:.2f} / "
                 f"{s['p_equiv_rope']:.2f} / {s['p_worse_rope']:.2f} | {r['harm']} | {nb_harm('LOG_' + arm)} (A/A {nb_aa}) | "
                 f"{int(pa.le5.sum())} ({int(base.loc[scope.index, 'le5'].sum())}) | {pa.trees_gated.median():.0f} "
                 f"({base.loc[scope.index, 'trees_gated'].median():.0f}) | {int(pa.trunc.sum())} | {opt:+.4f} |")
    L.append("\n## Per task type and size bin (median rel %, N)\n")
    for arm in R.ARMS[1:]:
        cells = []
        for kd in ("clf", "mc", "reg"):
            m = (scope.kind == kd).values
            if m.any():
                cells.append(f"{kd} {np.median(res[arm]['rel'][m]):+.2f} ({m.sum()})")
        for bn, msk in bins.items():
            if msk.any():
                cells.append(f"{bn} {np.median(res[arm]['rel'][msk.values]):+.2f} ({int(msk.sum())})")
        L.append(f"- {arm}: " + ", ".join(cells))
    cand = [x for x in R.ARMS[1:]]
    perf = np.stack([res[x]["rel"] for x in cand], 1)
    nb = 8 if len(scope) >= 16 else 4
    if len(scope) >= 2 * nb:
        pbo = RS.pbo_cscv(perf, n_blocks=nb)
        L.append(f"\nPBO (CSCV, {nb} blocks, {pbo['n_splits']} splits) of picking the best of the {len(cand)} ES rules "
                 f"on this set: {pbo['pbo']:.2f} (v3 §4; reported, not a rule)\n")
    else:
        L.append(f"\nPBO not computed: {len(scope)} problems in scope\n")
    vmax = raw_base.vl_check.max()
    L.append(f"Check: max |mean per-row grid loss - val_loss_| over classification children = {vmax:.2e} "
             f"(must be < 1e-6).\n")
    text = "\n".join(L)
    print(text)
    if "--out" in a:
        Path(a[a.index("--out") + 1]).write_text(text + "\n")
    return 0 if not math.isnan(vmax) else 1


if __name__ == "__main__":
    sys.exit(main())
