"""E26: CatBoost's small-data mechanisms in miter (MITER_EXP_E26 tokens R, R1, Z, U), decided per
task type (pre-registered in results/exp_e26_cb_mech_prereg.md).

Stage `dev` (seen data, picks the candidates): `e26_dev_set.json`, built by `build-dev` from E25's
dev and confirmation sets (binary, regression) and E24a's stage-1 set (multiclass).
- Classification: `BASE`, the 2^3 factorial of R, Z, U, and `R1` (reference).
- Regression: `BASE`, the 2^2 factorial of R and Z, and `R1`. U does not change regression (the
  hessians are already the sample weights).
Stage `conf` (fresh data): `BASE` and each type's candidate from `e26_candidates.json` (written by
`summarize --stage dev`), on `e26_set.json`.

Protocol (E25 / E24a): 5 folds, early stopping 50 on the validation split, one thread, 3 model
seeds per fold (random_state = 10 * fold + seed, the same for every arm). Each (dataset, fold,
arm) runs in its own process with MITER_EXP_E26 set for its arm and checked on entry. One `run`
process keeps a shared queue of (dataset, fold) jobs, largest first, for its workers.
Errors: binary 1 - AUC, multiclass log-loss, regression RMSE / std(y).

    python bench_exp_e26.py build-dev
    python bench_exp_e26.py run --stage dev --workers 4
    python bench_exp_e26.py summarize --stage dev
    python bench_exp_e26.py run --stage conf --workers 4
    python bench_exp_e26.py summarize --stage conf
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_external_holdout import _split_cv, eval_metrics  # noqa: E402

RAW = Path(os.environ.get("MITER_E26_RAW", HERE / "results" / "raw" / "exp_e26"))
SEEDS = (0, 1, 2)
NEAR_ZERO = {"clf": 0.005, "reg": 0.01, "mc": 0.05}
SMALL_N = 1000  # datasets of at most this many rows are "small"
GATE_N_TRAIN = 10_000  # fallback: mechanisms only below this many training rows
KEEP_SMALL_MEDIAN = -0.3  # % (dev pick, rule 3)
KEEP_SMALL_BETTER = 0.55
LARGE_NO_HARM = 0.25  # % (dev pick and conf rule 3)
WORST = 5.0  # % (conf rule 4)
ABOVE3_MAX = 2
TIME_MAX = 1.35
FACTORS = ("R", "Z", "U")
CELLS = {  # arm name -> switch value; the 2^3 factorial plus R1
    "BASE": "", "R": "R", "Z": "Z", "U": "U", "RZ": "R,Z", "RU": "R,U", "ZU": "Z,U",
    "RZU": "R,Z,U", "R1": "R1",
}
DEV_ARMS = {"clf": list(CELLS), "mc": list(CELLS), "reg": ["BASE", "R", "Z", "RZ", "R1"]}
DEV_FACTORS = {"clf": FACTORS, "mc": FACTORS, "reg": ("R", "Z")}  # U is a no-op on regression (h = weight)
FIELDS = ["stage", "idx", "dataset", "kind", "n", "n_train", "fold", "seed", "arm", "switch", "err",
          "trees", "secs"]


# ---------------------------------------------------------------------------------------------
# sets and loading


def cmd_build_dev() -> None:
    rows = []
    for fname in ("e25_dev_set.json", "e25_set.json"):
        for r in json.loads((HERE / fname).read_text())["chosen"]:
            rows.append({"name": r["name"].strip(), "kind": r["kind"], "loader": "e25", "src": fname,
                         "row": r})
    for r in json.loads((HERE / "e24a_set.json").read_text())["chosen"]:
        rows.append({"name": r["name"].strip(), "kind": "mc", "loader": "e24a", "src": "e24a_set.json",
                     "row": r})
    for i, r in enumerate(rows):
        r["idx"] = i
    (HERE / "e26_dev_set.json").write_text(json.dumps({"chosen": rows}, indent=1))
    kinds = pd.Series([r["kind"] for r in rows]).value_counts().to_dict()
    print(f"e26_dev_set.json: {len(rows)} datasets {kinds}")


def _set(stage: str) -> list[dict]:
    name = "e26_dev_set.json" if stage == "dev" else "e26_set.json"
    path = Path(os.environ.get("MITER_E26_SET", HERE / name))  # override: smoke tests
    return json.loads(path.read_text())["chosen"]


def _load(entry: dict):
    """(X, y, kind) with E25's / E24a's loaders, unchanged."""
    row, loader = entry["row"], entry["loader"]
    if loader == "e25":
        if row.get("loader") == "e22":
            from e22_loader import load_e22_task_dataset

            X, y, _, kind, _ = load_e22_task_dataset(row["task_kind"], row["did"], row["target"],
                                                     max_rows=25_000, max_features=200)
        else:
            from bench_exp_external_holdout import load_dataset

            X, y, _, _, _ = load_dataset(row["kind"], row["did"])
            kind = row["kind"]
        assert kind == entry["kind"], (kind, entry["kind"])
        return X, y, kind
    if loader == "e24a":
        from e24a_sources import load

        X, y, _, _ = load(row)
        return X, y, "mc"
    if loader == "e26":
        from e26_sources import load  # fresh sets (stage conf)

        X, y, kind = load(row)
        assert kind == entry["kind"], (kind, entry["kind"])
        return X, y, kind
    raise ValueError(f"unknown loader {loader}")


def _err(kind: str, y: np.ndarray, pred: np.ndarray) -> float:
    met, auc = eval_metrics(kind, y, pred)
    return 1.0 - auc if kind == "clf" else met


def _csv(stage: str, arm: str, idx: int, fold: int, seed: int) -> Path:
    return RAW / stage / f"{arm}_{idx}_f{fold}_s{seed}.csv"


def _arms(stage: str, kind: str) -> dict[str, str]:
    """arm name -> switch value for one dataset of this kind."""
    if stage == "dev":
        return {a: CELLS[a] for a in DEV_ARMS[kind]}
    cand = json.loads((HERE / "e26_candidates.json").read_text())
    c = cand.get(kind)
    return {"BASE": ""} | ({f"C_{kind}": c} if c else {})


# ---------------------------------------------------------------------------------------------
# run


def cmd_fit(stage: str, idx: int, fold: int, arm: str, switch: str) -> None:
    if os.environ.get("MITER_EXP_E26", "") != switch:
        raise RuntimeError(f"MITER_EXP_E26 must be {switch!r} for {arm}")
    import miter

    entry = next(e for e in _set(stage) if e["idx"] == idx)
    X, y, kind = _load(entry)
    a, b, te = _split_cv("reg" if kind == "reg" else "clf", X, y)[fold]
    for seed in SEEDS:
        out = _csv(stage, arm, idx, fold, seed)
        if out.exists():
            continue
        t0 = time.perf_counter()
        cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
        m = cls(n_jobs=1, random_state=10 * fold + seed).fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])])
        if kind == "reg":
            pred = m.predict(X.iloc[te])
        elif kind == "clf":
            pred = m.predict_proba(X.iloc[te])[:, 1]
        else:
            pred = m.predict_proba(X.iloc[te])
        secs = time.perf_counter() - t0
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerow({"stage": stage, "idx": idx, "dataset": entry["name"], "kind": kind, "n": len(X),
                        "n_train": len(a), "fold": fold, "seed": seed, "arm": arm, "switch": switch,
                        "err": f"{_err(kind, y[te], pred):.12g}", "trees": int(m.best_iteration_),
                        "secs": f"{secs:.6f}"})


def _job(stage: str, idx: int, fold: int, kind: str) -> str:
    """One (dataset, fold): its arms back to back, each fit in its own process."""
    fails = []
    for arm, switch in _arms(stage, kind).items():
        if all(_csv(stage, arm, idx, fold, s).exists() for s in SEEDS):
            continue
        env = {k: v for k, v in os.environ.items() if k != "MITER_EXP_E26"}
        if switch:
            env["MITER_EXP_E26"] = switch
        r = subprocess.run([sys.executable, __file__, "fit", "--stage", stage, "--idx", str(idx),
                            "--fold", str(fold), "--arm", arm, "--switch", switch],
                           env=env, capture_output=True, text=True)
        if r.returncode != 0:
            fails.append(f"{arm}: {r.stderr.strip().splitlines()[-1:]}")
    return "; ".join(fails)


def cmd_run(stage: str, workers: int, kinds: tuple[str, ...] | None = None) -> None:
    """A shared queue: `workers` threads take the next (dataset, fold), largest first (rows x sqrt(features)),
    so no worker idles while another has a backlog. Finished fits are skipped, so a rerun resumes."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sset = {e["idx"]: e for e in _set(stage) if kinds is None or e["kind"] in kinds}
    cost = {i: float(e["row"]["n"]) * float(e["row"]["p"]) ** 0.5 for i, e in sset.items()}
    jobs = sorted(((i, f) for i in sset for f in range(5)), key=lambda j: (-cost[j[0]], j[0], j[1]))
    print(f"{stage}: {len(jobs)} (dataset, fold) jobs on {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, stage, i, f, sset[i]["kind"]): (i, f) for i, f in jobs}
        for done, fut in enumerate(as_completed(futs), 1):
            i, f = futs[fut]
            err = fut.result()
            print(f"{'FAIL' if err else 'DONE'} {i} f{f} ({done}/{len(jobs)}){' ' + err if err else ''}", flush=True)


# ---------------------------------------------------------------------------------------------
# summaries


def _table(stage: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.concat([pd.read_csv(p) for p in (RAW / stage).glob("*.csv")], ignore_index=True)
    e = df.groupby(["dataset", "arm"]).err.mean().unstack()
    cnt = df.groupby(["dataset", "arm"]).err.count().unstack()
    s = df.groupby(["dataset", "arm"]).secs.sum().unstack()
    meta = df.groupby("dataset").agg(kind=("kind", "first"), n=("n", "first"), n_train=("n_train", "max"))
    return e, cnt, s, meta


def _pct(x: pd.Series) -> pd.Series:
    return 100.0 * (np.exp(x) - 1.0)


def cmd_summarize_dev() -> None:
    e, cnt, s, meta = _table("dev")
    print(f"E26 stage 1 (dev): {len(e)} datasets, 5 folds x {len(SEEDS)} seeds; errors relative to BASE, "
          "negative = better")
    incomplete = [d for d in e.index if (cnt.loc[d, DEV_ARMS[meta.kind[d]]] < 5 * len(SEEDS)).any()]
    if incomplete:
        print(f"  INCOMPLETE: {incomplete}")
    cand = {}
    for kind in ("clf", "mc", "reg"):
        arms = DEV_ARMS[kind]
        ds = [d for d in e.index if meta.kind[d] == kind]
        if not ds:
            print(f"\n[{kind}] no datasets")
            continue
        near = [d for d in ds if e.loc[d, arms].max() < NEAR_ZERO[kind]]
        ds = [d for d in ds if d not in near]
        small = [d for d in ds if meta.n[d] <= SMALL_N]
        large = [d for d in ds if meta.n[d] > SMALL_N]
        print(f"\n[{kind}] {len(ds)} datasets ({len(small)} small, {len(large)} large), near zero left out: "
              f"{len(near)}")
        le = np.log(e.loc[ds, arms])
        for a in arms[1:]:
            r = _pct(le[a] - le["BASE"])
            t = s.loc[ds, a].sum() / s.loc[ds, "BASE"].sum()
            print(f"  {a:5s} vs BASE: small median {r[small].median():+.2f}% better "
                  f"{int((r[small] < 0).sum())}/{len(small)}; large median {r[large].median():+.2f}%; time {t:.2f}x")
        kept = []
        for fac in DEV_FACTORS[kind]:
            on = [a for a in arms if a not in ("BASE", "R1") and fac in a]
            off = [a.replace(fac, "") or "BASE" for a in on]
            eff = sum(le[a] - le[b] for a, b in zip(on, off, strict=False)) / len(on)
            r = _pct(eff)
            ok_small = bool(len(small) and r[small].median() < KEEP_SMALL_MEDIAN
                            and (r[small] < 0).mean() >= KEEP_SMALL_BETTER)
            ok_large = bool(not large or r[large].median() <= LARGE_NO_HARM)
            print(f"  main effect {fac}: small median {r[small].median():+.2f}%, better "
                  f"{int((r[small] < 0).sum())}/{len(small)}; large median "
                  f"{r[large].median() if large else float('nan'):+.2f}% -> {'KEEP' if ok_small and ok_large else 'drop'}")
            if ok_small and ok_large:
                kept.append(fac)
        cand[kind] = ",".join(kept)
        print(f"  candidate C_{kind}: {cand[kind] or '(none: this type stops at stage 1)'}")
    out = HERE / "e26_candidates.json"
    out.write_text(json.dumps(cand, indent=1))
    print(f"\nwrote {out.name}: {cand}")


def cmd_summarize_conf() -> None:
    from scipy.stats import wilcoxon

    e, cnt, s, meta = _table("conf")
    cand = json.loads((HERE / "e26_candidates.json").read_text())
    tested = [k for k in ("clf", "mc", "reg") if cand.get(k)]
    res = {}
    for kind in tested:
        a = f"C_{kind}"
        ds = [d for d in e.index if meta.kind[d] == kind]
        complete = bool((cnt.loc[ds, ["BASE", a]] == 5 * len(SEEDS)).all().all())
        near = [d for d in ds if e.loc[d, ["BASE", a]].max() < NEAR_ZERO[kind]]
        ds = [d for d in ds if d not in near]
        rel = 100.0 * (e.loc[ds, a] - e.loc[ds, "BASE"]) / e.loc[ds, "BASE"]
        small = [d for d in ds if meta.n[d] <= SMALL_N]
        large = [d for d in ds if meta.n[d] > SMALL_N]
        rs = rel[small]
        p = float(wilcoxon(rs, alternative="less").pvalue) if len(rs) > 1 and (rs != 0).any() else 1.0
        gated = rel.copy()
        gated[[d for d in ds if meta.n_train[d] >= GATE_N_TRAIN]] = 0.0
        res[kind] = dict(a=a, ds=ds, rel=rel, small=small, large=large, p=p, complete=complete, gated=gated,
                         near=near, t=float(s.loc[ds, a].sum() / s.loc[ds, "BASE"].sum()))
    # Holm over the types tested
    order = sorted(tested, key=lambda k: res[k]["p"])
    m = len(order)
    holm_ok, still = {}, True
    for i, k in enumerate(order):
        still = still and res[k]["p"] < 0.05 / (m - i)
        holm_ok[k] = still
    passed = {}
    for kind in tested:
        r = res[kind]
        rel = r["rel"]
        print(f"\n[{kind}] {r['a']} = {cand[kind]}: {len(r['ds'])} datasets ({len(r['small'])} small, "
              f"{len(r['large'])} large), near zero left out {len(r['near'])}")
        for d in rel.sort_values().index:
            print(f"  {d[:44]:44s} n {meta.n[d]:6d} {e.loc[d, 'BASE']:9.5f} {e.loc[d, r['a']]:9.5f} {rel[d]:+8.2f}%")
        lm = rel[r["large"]].median() if r["large"] else 0.0
        rules = {
            "1 complete": r["complete"],
            f"2 small median < 0 ({rel[r['small']].median():+.3f}%)": rel[r["small"]].median() < 0,
            f"2 small Wilcoxon p {r['p']:.4g} under Holm (m = {m})": holm_ok[kind],
            f"3 large median <= +{LARGE_NO_HARM}% ({lm:+.3f}%)": lm <= LARGE_NO_HARM,
            f"4 worst <= +{WORST}% ({rel.max():+.2f}%)": rel.max() <= WORST,
            f"4 at most {ABOVE3_MAX} above +3% ({int((rel > 3).sum())})": int((rel > 3).sum()) <= ABOVE3_MAX,
            f"5 time <= {TIME_MAX}x ({r['t']:.3f}x)": r["t"] <= TIME_MAX,
        }
        for k_, v in rules.items():
            print(f"  rule {k_}: {'pass' if v else 'FAIL'}")
        verdict = all(rules.values())
        via_fallback = False
        only3 = not verdict and all(v for k_, v in rules.items() if not k_.startswith("3"))
        if only3:
            g = r["gated"]
            glm = g[r["large"]].median() if r["large"] else 0.0
            ok = glm <= LARGE_NO_HARM
            print(f"  fallback (only below {GATE_N_TRAIN} training rows): large median {glm:+.3f}% -> "
                  f"{'PASSES' if ok else 'fails'}")
            verdict = via_fallback = ok
        print(f"  {kind}: {r['a']} {'PASSES' if verdict else 'FAILS'}")
        if verdict:
            passed[kind] = {"switch": cand[kind], "gated": via_fallback}
        for name, grp in (("stratum", meta.n[r["ds"]].map(_stratum)),):
            print(f"  medians by {name}:", {k: round(float(v), 3) for k, v in rel.groupby(grp[rel.index]).median().items()})
    out = HERE / "e26_passed.json"
    out.write_text(json.dumps(passed, indent=1))
    print(f"\nwrote {out.name} (stage 3 runs C for these types): {passed}")


def _stratum(n: int) -> str:
    return "150-500" if n <= 500 else "501-1000" if n <= 1000 else "1001-10k" if n <= 10_000 else ">10k"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build-dev")
    r = sp.add_parser("run")
    r.add_argument("--stage", choices=("dev", "conf"), required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--kinds", help="comma-separated task types to run (default: all); only filters the jobs")
    f = sp.add_parser("fit")
    f.add_argument("--stage", choices=("dev", "conf"), required=True)
    f.add_argument("--idx", type=int, required=True)
    f.add_argument("--fold", type=int, required=True)
    f.add_argument("--arm", required=True)
    f.add_argument("--switch", default="")
    sm = sp.add_parser("summarize")
    sm.add_argument("--stage", choices=("dev", "conf"), required=True)
    a = ap.parse_args()
    if a.cmd == "build-dev":
        cmd_build_dev()
    elif a.cmd == "run":
        cmd_run(a.stage, a.workers, tuple(a.kinds.split(",")) if a.kinds else None)
    elif a.cmd == "fit":
        cmd_fit(a.stage, a.idx, a.fold, a.arm, a.switch)
    elif a.stage == "dev":
        cmd_summarize_dev()
    else:
        cmd_summarize_conf()
