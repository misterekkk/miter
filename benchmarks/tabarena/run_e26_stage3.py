"""E26 stage 3: BeyondArena Lite (115 tasks of at most 100,000 rows) and TabArena lite (51 tasks),
arms `BASE` (MITER_EXP_E26 unset, `main` bit for bit) and `C` (each task type's stage-2 winner), both
run fresh on the same build. Pre-registered in results/exp_e26_cb_mech_prereg.md (section 4).

Which types have a candidate comes from `benchmarks/e26_passed.json`, written by
`bench_exp_e26.py summarize --stage conf`: {"clf": {"switch": "R,Z", "gated": false}, ...}. Only
the types listed there run `C`.

The switch is read once per process, and each type has its own value, so `C` runs once per type,
on that type's tasks only. On every other task `C` is `BASE` (the switch unset is bit-identical to
`main`), so the summary uses the `BASE` row there. A type that passed stage 2 only through the
fallback (`gated`: its mechanisms only below 10,000 training rows) runs `C` on tasks with fewer than
10,000 rows in total; larger tasks count as unchanged. Training rows are fewer than total rows, so
tasks of 10,000 to about 12,500 rows, which the library gate would change, count as unchanged here.

Usage (venv with tabarena + data-foundry + the exp/e26-cb-mech build of miter; set HISTREE_DIR
when running from a worktree, so the TabArena caches resolve):
    python run_e26_stage3.py plan                      # tasks per arm and type
    python run_e26_stage3.py queue --workers 6         # everything: one shared queue, both arms, every type
    (or by hand, one arm and type per process:)
                         python run_e26_stage3.py run --bench ba --arm BASE --shard 0 --nshards 3
    MITER_EXP_E26=R,Z    python run_e26_stage3.py run --bench ba --arm C --kind clf --shard 0 --nshards 2
    (the same with --bench ta)
    python run_e26_stage3.py summarize
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any

import pandas as pd
from miter.tabarena import MiterModel
from tabarena.utils.config_utils import CustomAGConfigGenerator

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("MITER_E26_STAGE3_ROOT", HERE.parent / "results" / "raw" / "exp_e26_stage3"))
PASSED = Path(os.environ.get("MITER_E26_PASSED", HERE.parent / "e26_passed.json"))
BA_MAX_ROWS = 100_000
GATE_ROWS = 10_000
SMALL_N = 1_000
KIND = {"binary": "clf", "multiclass": "mc", "regression": "reg"}
# rules (prereg section 4)
TA_MEDIAN_MAX = 0.25  # % relative error, tasks C changes
TA_WORST_MAX = 5.0
# near zero: relative error is unstable; as in stages 1-2 (binary 1 - AUC, regression is RMSE here,
# not normalised, so no regression cut-off; multiclass log-loss)
NEAR_ZERO = {"clf": 0.005, "mc": 0.05}


# Module-level classes: AutoGluon pickles the fitted model, and a class made with type() at run time
# cannot be found again by name.
class MiterE26BASEModel(MiterModel):
    ag_key = "MITER_E26_BASE"
    ag_name = "MiterE26BASE"


class MiterE26CModel(MiterModel):
    ag_key = "MITER_E26_C"
    ag_name = "MiterE26C"


def _model(arm: str) -> type:
    return {"BASE": MiterE26BASEModel, "C": MiterE26CModel}[arm]


def _spec(arm: str) -> Any:
    cg = CustomAGConfigGenerator(model_cls=_model(arm), name=f"MITER_E26_{arm}", manual_configs=[{}],
                                 search_space_func=lambda num_random_configs=0: [])
    return (cg, 0)


def _passed() -> dict[str, dict]:
    if not PASSED.exists():
        raise SystemExit(f"{PASSED} missing: run `bench_exp_e26.py summarize --stage conf` first")
    return {k: v for k, v in json.loads(PASSED.read_text()).items() if v.get("switch")}


def _ctx(bench: str):
    if bench == "ba":
        from tabarena.contexts import BeyondArenaContext as Ctx
    else:
        import sys

        sys.path.insert(0, str(HERE))
        import analyze_v12_default_candidates  # noqa: F401 (sets the TabArena caches; HISTREE_DIR outside the repo)
        from tabarena.contexts import TabArenaContext as Ctx
    return Ctx


def _meta(bench: str) -> pd.DataFrame:
    tm = _ctx(bench)().task_metadata.drop_duplicates("name").set_index("name")
    if bench == "ba":
        tm = tm[tm.num_instances <= BA_MAX_ROWS]
    tm = tm.assign(kind=tm.problem_type.map(KIND))
    if tm.kind.isna().any():
        raise SystemExit(f"unknown problem types: {sorted(set(tm.problem_type[tm.kind.isna()]))}")
    return tm


def _changed(tm: pd.DataFrame, passed: dict[str, dict]) -> dict[str, list[str]]:
    """Tasks that `C` changes, per type."""
    out = {}
    for kind, v in passed.items():
        sel = tm.kind == kind
        if v.get("gated"):
            sel &= tm.num_instances < GATE_ROWS
        out[kind] = sorted(tm.index[sel])
    return out


def _tasks(bench: str, arm: str, kind: str | None) -> list[str]:
    tm = _meta(bench)
    if arm == "BASE":
        names = list(tm.index)
    else:
        names = _changed(tm, _passed())[kind]
    return sorted(names, key=lambda d: -float(tm.loc[d].num_instances) * float(tm.loc[d].n_features) ** 0.5)


def cmd_plan() -> None:
    passed = _passed()
    print(f"candidates (from {PASSED.name}): {passed}")
    for bench in ("ba", "ta"):
        tm = _meta(bench)
        ch = _changed(tm, passed)
        print(f"\n{bench}: {len(tm)} tasks {tm.kind.value_counts().to_dict()}; BASE runs all")
        for kind, names in ch.items():
            n_small = int((tm.loc[names].num_instances <= SMALL_N).sum())
            print(f"  C {kind} (MITER_EXP_E26={passed[kind]['switch']}"
                  f"{', gated' if passed[kind].get('gated') else ''}): {len(names)} tasks, {n_small} of <= {SMALL_N} rows")


def cmd_run(bench: str, arm: str, kind: str | None, shard: int, nshards: int, only: list[str] | None) -> None:
    if arm == "C":
        passed = _passed()
        if kind not in passed:
            raise SystemExit(f"type {kind!r} has no stage-2 candidate ({sorted(passed)})")
        want = passed[kind]["switch"]
    else:
        if kind is not None:
            raise SystemExit("BASE runs every task; leave --kind out")
        want = ""
    if os.environ.get("MITER_EXP_E26", "") != want:
        raise SystemExit(f"MITER_EXP_E26 must be {want!r} for {arm} {kind or ''}")
    Ctx = _ctx(bench)
    if bench == "ba":
        from tabarena.benchmark.experiment.bundle import (
            BeyondArenaExperimentBundle as Bundle,
        )
    else:
        from tabarena.benchmark.experiment import (
            TabArenaV0pt1ExperimentBundle as Bundle,
        )
    mine = [d for i, d in enumerate(_tasks(bench, arm, kind)) if i % nshards == shard]
    if only:
        mine = [d for d in mine if d in only]
    label = arm if arm == "BASE" else f"C_{kind}"
    print(f"{bench} {label} shard {shard}/{nshards}: {len(mine)} tasks {mine}", flush=True)
    for name in mine:
        if _done(bench, label, name):
            print(f"SKIP {name} (done)", flush=True)
            continue
        t0 = time.time()
        try:
            res = Ctx().build_and_run_jobs(
                Bundle(models=[_spec(arm)]).build_experiments(), expname=str(ROOT / f"{bench}_{label}" / name),
                new_result_prefix="[New] ", build_kwargs={"dataset_names": [name], "split_indices": "lite"},
                debug_mode=True)
            print(f"DONE {name} jobs={len(res)} wall={time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001 (reported; the other tasks go on)
            print(f"FAIL {name} wall={time.time() - t0:.1f}s {type(e).__name__}: {e}", flush=True)


def _done(bench: str, label: str, name: str) -> bool:
    return bool(sorted((ROOT / f"{bench}_{label}" / name).glob("data/*/*/0_0/results.pkl")))


def cmd_queue(benches: list[str], workers: int, only: list[str] | None = None) -> None:
    """A shared queue over both arms and every passed type: `workers` threads each take the next (bench, arm,
    type, task), largest task first, BASE and C of a task next to each other. Each job is a `run --only` process
    with MITER_EXP_E26 set for its arm, so the switch check on entry still holds. Done tasks are skipped."""
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor, as_completed

    passed = _passed()
    jobs = []
    for bench in benches:
        tm = _meta(bench)
        ch = _changed(tm, passed)
        for name in tm.index:
            cost = float(tm.loc[name].num_instances) * float(tm.loc[name].n_features) ** 0.5
            jobs.append((cost, bench, "BASE", None, name))
            jobs += [(cost, bench, "C", k, name) for k, names in ch.items() if name in names]
    if only:
        jobs = [j for j in jobs if j[4] in only]
    jobs.sort(key=lambda j: (-j[0], j[1], j[4], j[2] != "BASE"))
    todo = [j for j in jobs if not _done(j[1], "BASE" if j[2] == "BASE" else f"C_{j[3]}", j[4])]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {workers} workers", flush=True)
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def one(job: tuple) -> str:
        _, bench, arm, kind, name = job
        env = {k: v for k, v in os.environ.items() if k != "MITER_EXP_E26"}
        if arm == "C":
            env["MITER_EXP_E26"] = passed[kind]["switch"]
        label = "BASE" if arm == "BASE" else f"C_{kind}"
        cmd = [sys.executable, "-W", "ignore", __file__, "run", "--bench", bench, "--arm", arm, "--only", name]
        if kind:
            cmd += ["--kind", kind]
        with (logs / f"{bench}_{label}_{name}.log").open("w") as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        return "DONE" if _done(bench, label, name) else "FAIL"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, j): j for j in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            _, bench, arm, kind, name = futs[fut]
            print(f"{fut.result()} {bench} {arm}{'_' + kind if kind else ''} {name} ({n}/{len(todo)})", flush=True)


def _rows(root: Path, label: str) -> pd.DataFrame:
    rows = []
    for task_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        hits = sorted(task_dir.glob("data/*/*/0_0/results.pkl"))
        if not hits:
            continue
        with gzip.open(hits[0]) as f:
            d = pickle.load(f)
        rows.append({"dataset": task_dir.name, "fold": 0, "method": f"[New] {label} (default)",
                     "metric_error": float(d["metric_error"]), "time_train_s": float(d["time_train_s"]),
                     "time_infer_s": float(d["time_infer_s"]), "metric": d["metric"],
                     "problem_type": d["problem_type"], "metric_error_val": float(d["metric_error_val"]),
                     "method_type": "config", "method_subtype": "default", "config_type": f"[New] {label}",
                     "imputed": False, "impute_method": float("nan"), "method_metadata": float("nan"),
                     "ta_name": f"[New] {label}", "ta_suite": f"[New] {label}"})
    return pd.DataFrame(rows, columns=["dataset", "metric_error", "time_train_s"] if not rows else None)


def _arms(bench: str, tm: pd.DataFrame, ch: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(BASE rows, C rows): C is the fresh C row on changed tasks and the BASE row elsewhere."""
    base = _rows(ROOT / f"{bench}_BASE", "MITER_E26")
    c_parts = [_rows(ROOT / f"{bench}_C_{k}", "MITER_E26") for k in ch]
    c_new = pd.concat(c_parts) if c_parts else base.iloc[:0]
    changed = {d for names in ch.values() for d in names}
    c_new = c_new[c_new.dataset.isin(changed)]
    c = pd.concat([base[~base.dataset.isin(changed)], c_new], ignore_index=True)
    return base, c


def _stratum(n: float) -> str:
    return "150-500" if n <= 500 else "501-1000" if n <= 1000 else "1001-10k" if n <= 10_000 else ">10k"


def _paired(base: pd.DataFrame, c: pd.DataFrame, tm: pd.DataFrame, names: list[str], title: str) -> pd.Series:
    b = base.set_index("dataset").metric_error
    g = c.set_index("dataset").metric_error
    both = [d for d in names if d in b.index and d in g.index]
    near = [d for d in both if tm.loc[d].kind in NEAR_ZERO and max(b[d], g[d]) < NEAR_ZERO[tm.loc[d].kind]]
    use = [d for d in both if d not in near]
    rel = 100.0 * (g[use] - b[use]) / b[use]
    print(f"\n{title}: {len(both)} of {len(names)} changed tasks done in both arms, near zero left out "
          f"{len(near)}; C vs BASE relative error (negative = C better)")
    for d in rel.sort_values().index:
        print(f"  {d[:44]:44s} {tm.loc[d].kind:3s} n {int(tm.loc[d].num_instances):6d} {b[d]:9.5f} {g[d]:9.5f} "
              f"{rel[d]:+8.2f}%")
    if len(rel):
        for col, grp in (("type", tm.loc[rel.index].kind), ("stratum", tm.loc[rel.index].num_instances.map(_stratum))):
            print(f"  medians by {col}:", {k: round(float(v), 3) for k, v in rel.groupby(grp).median().items()})
    return rel


def cmd_summarize() -> None:
    passed = _passed()
    print(f"candidates: {passed}")
    rules: dict[str, bool] = {}
    # BeyondArena Lite
    tm = _meta("ba")
    ch = _changed(tm, passed)
    changed = sorted({d for names in ch.values() for d in names})
    base, c = _arms("ba", tm, ch)
    complete = set(base.dataset) == set(tm.index) and set(c.dataset) == set(tm.index)
    rules[f"0 BeyondArena complete (BASE {len(base)}, C {len(c)} of {len(tm)})"] = complete
    rel = _paired(base, c, tm, changed, "BeyondArena Lite")
    small = [d for d in rel.index if tm.loc[d].num_instances <= SMALL_N]
    sm = float(rel[small].median()) if small else float("nan")
    rules[f"1 BeyondArena median < 0 on changed tasks <= {SMALL_N} rows ({sm:+.3f}%, n = {len(small)})"] = bool(
        small and sm < 0)
    from tabarena.contexts import BeyondArenaContext

    ctx = BeyondArenaContext()
    names = sorted(set(base.dataset) & set(c.dataset))  # all 115 when complete (rule 0)
    ref = ctx.load_results(download_results="auto")
    ref = ref[ref["dataset"].isin(names)]
    elo = {}
    for arm, rows in (("BASE", base), ("C", c)):
        lb = ctx.compare(output_dir=str(ROOT / f"cmp_{arm}"), new_results=rows, ta_results=ref, datasets=names,
                         subset="lite", return_results=True, plot=False)[0]
        elo[arm] = float(lb.loc[lb.method.str.contains("MITER_E26"), "elo"].iloc[0])
    print(f"\nBeyondArena all-methods Elo of miter ({len(names)} tasks): BASE {elo['BASE']:.0f}, C {elo['C']:.0f}")
    rules[f"2 BeyondArena Elo C >= BASE ({elo['C']:.0f} vs {elo['BASE']:.0f})"] = elo["C"] >= elo["BASE"]
    # TabArena lite
    tm_t = _meta("ta")
    ch_t = _changed(tm_t, passed)
    changed_t = sorted({d for names in ch_t.values() for d in names})
    base_t, c_t = _arms("ta", tm_t, ch_t)
    complete_t = set(base_t.dataset) == set(tm_t.index) and set(c_t.dataset) == set(tm_t.index)
    rules[f"0 TabArena complete (BASE {len(base_t)}, C {len(c_t)} of {len(tm_t)})"] = complete_t
    rel_t = _paired(base_t, c_t, tm_t, changed_t, "TabArena lite")
    med_t = float(rel_t.median()) if len(rel_t) else 0.0
    worst_t = float(rel_t.max()) if len(rel_t) else 0.0
    rules[f"3 TabArena median <= +{TA_MEDIAN_MAX}% on changed tasks ({med_t:+.3f}%)"] = med_t <= TA_MEDIAN_MAX
    rules[f"3 TabArena worst <= +{TA_WORST_MAX}% ({worst_t:+.2f}%)"] = worst_t <= TA_WORST_MAX
    # time, reported
    for bench, b_, c_, chg in (("BeyondArena", base, c, changed), ("TabArena", base_t, c_t, changed_t)):
        bt = b_[b_.dataset.isin(chg)].time_train_s.sum()
        ct = c_[c_.dataset.isin(chg)].time_train_s.sum()
        print(f"{bench} train time on changed tasks: C / BASE = {ct / bt if bt else float('nan'):.3f}x (reported)")
    print()
    for k, v in rules.items():
        print(f"  rule {k}: {'pass' if v else 'FAIL'}")
    print(f"STAGE 3: C {'PASSES' if all(rules.values()) else 'FAILS'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("plan")
    q = sp.add_parser("queue")
    q.add_argument("--bench", nargs="+", choices=("ba", "ta"), default=["ba", "ta"])
    q.add_argument("--workers", type=int, default=6)
    q.add_argument("--only", nargs="*", help="smoke tests: only these tasks")
    r = sp.add_parser("run")
    r.add_argument("--bench", choices=("ba", "ta"), required=True)
    r.add_argument("--arm", choices=("BASE", "C"), required=True)
    r.add_argument("--kind", choices=("clf", "mc", "reg"))
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--only", nargs="*", help="smoke tests: run only these tasks")
    sp.add_parser("summarize")
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan()
    elif a.cmd == "queue":
        cmd_queue(a.bench, a.workers, a.only)
    elif a.cmd == "run":
        cmd_run(a.bench, a.arm, a.kind, a.shard, a.nshards, a.only)
    else:
        cmd_summarize()
