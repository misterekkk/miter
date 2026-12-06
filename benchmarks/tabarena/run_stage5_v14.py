"""Stage 5 on integ/v14: BeyondArena Lite (115 datasets <= 100k rows, split 0) and TabArena lite
(51 tasks, fold 0), miter default and tuned, with the official bundles and protocols.

Configurations: ``_c1`` = the library defaults (TabArena's default row), then the first N random
configurations of tuning space v14 (``miter.tuning_space.named_configs_miter_v14``, seed 1414,
``leafwise_share`` passed explicitly as 1/5 = the owner's v14 decision; c82d0fc used 1/3, so
relying on the library default would make the names depend on the build). The space is
prefix-stable: N can be raised later and only the new configurations are fitted (results are
cached per configuration name). ``summarize --n-configs K`` summarizes any prefix K <= N.

Protocol (unchanged from v13 / BeyondArena 2026-12-01): ``debug_mode=True`` -> the 8 folds of a
bag are fitted one after another in the task's process. Threads per fold fit and per predict =
MITER_FIT_THREADS (default 1 = the v13 protocol); ``run`` refuses shards x threads > physical cores.
Each task runs in its own process group, killed above MITER_MEM_LIMIT_MB (FAIL_MEM, retried with
``--retry-failmem``). Summaries count unfinished tasks as losses (audit PIPE#5).

Usage (venv from stage5_make_venv.sh; every AutoGluon process through agrun.sh):
    python run_stage5_v14.py env                                   # versions + pandas guard
    python run_stage5_v14.py configs --n-configs 25                # names and digests, no fits
    python run_stage5_v14.py list --arena ba                       # tasks in run order
    python run_stage5_v14.py run --arena ba --n-configs 0 --shard 0 --nshards 3
    python run_stage5_v14.py run --arena ta --n-configs 25 --shard 0 --nshards 3
    python run_stage5_v14.py summarize --arena ta --n-configs 25
    python run_stage5_v14.py smoke --arena ta --task <name>        # 1-tree fit, separate root
"""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage5_common as s5

LEAFWISE_SHARE = Fraction(
    1, 5
)  # owner decision 2026-12-06 (fix/tuning-space 8a98bff); explicit on purpose
SEED = 1414
FAMILY = "MITER_V14"
BA_MAX_ROWS = 100_000
ROOT = Path(
    os.environ.get("MITER_S5_ROOT", HERE.parent / "results" / "raw" / "stage5_v14")
)
SUMMARY_DIR = Path(os.environ.get("MITER_S5_SUMMARY_DIR", HERE.parent / "results"))
NAMED_TASKS = (
    "taiwanese",
    "polish",
    "aps",
    "APSFailure",
)  # reported by name (INTEGRATION_PLAN 5)


def configs(n: int) -> dict[str, dict[str, Any]]:
    from miter.tuning_space import named_configs_miter_v14

    return named_configs_miter_v14(n, seed=SEED, leafwise_share=LEAFWISE_SHARE)


def _arena(arena: str) -> tuple[Any, Any]:
    if arena == "ba":
        from tabarena.benchmark.experiment.bundle import BeyondArenaExperimentBundle
        from tabarena.contexts import BeyondArenaContext

        return BeyondArenaContext, BeyondArenaExperimentBundle
    from tabarena.benchmark.experiment import TabArenaV0pt1ExperimentBundle
    from tabarena.contexts import TabArenaContext

    return TabArenaContext, TabArenaV0pt1ExperimentBundle


def _meta(arena: str) -> Any:
    ctx_cls, _ = _arena(arena)
    return ctx_cls().task_metadata.drop_duplicates("name").set_index("name")


def tasks(arena: str) -> list[str]:
    tm = _meta(arena)
    if arena == "ba":
        return sorted(tm.index[tm.num_instances <= BA_MAX_ROWS])
    return sorted(tm.index)


def ordered(arena: str, names: list[str]) -> list[str]:
    """Largest first (rows x sqrt(features)), so long tasks start early and shards end together."""
    tm = _meta(arena)
    return sorted(
        names,
        key=lambda d: (
            -float(tm.loc[d].num_instances) * float(tm.loc[d].n_features) ** 0.5
        ),
    )


def _model_cls() -> type:
    from stage5_model import MiterV14

    return MiterV14


def _run_task(
    arena: str, name: str, cfgs: dict[str, dict[str, Any]], root: Path
) -> Any:
    ctx_cls, bundle_cls = _arena(arena)
    ctx = ctx_cls()
    spec = s5.fixed_name_spec(_model_cls(), FAMILY, cfgs)
    exps = bundle_cls(models=[spec]).build_experiments()
    ctx.build_and_run_jobs(
        exps,
        expname=str(root / name),
        new_result_prefix="[New] ",
        build_kwargs={"dataset_names": [name], "split_indices": "lite"},
        debug_mode=True,
    )
    return ctx._registered_new_results()


def _tag(n: int) -> str:
    return f"v14n{n}"


def cmd_env() -> None:
    info = s5.check_environment()
    info["physical_cores"] = s5.physical_cores()
    info["fit_threads"] = s5.fit_threads()
    for k, v in sorted(info.items()):
        print(f"{k}: {v}")


def cmd_configs(n: int) -> None:
    cfgs = configs(n)
    n_leaf = sum(1 for s in cfgs if s.startswith("_l"))
    print(
        f"{len(cfgs)} configurations (default + {n}: {n - n_leaf} symmetric, {n_leaf} leaf-wise), "
        f"seed {SEED}, leafwise_share {LEAFWISE_SHARE}, digest {s5.configs_digest(cfgs)}"
    )
    for s, c in cfgs.items():
        print(s, c)


def cmd_list(arena: str) -> None:
    tm = _meta(arena)
    names = ordered(arena, tasks(arena))
    print(len(names), "tasks")
    print(tm.loc[names, ["num_instances", "n_features", "problem_type"]].to_string())


def cmd_run(
    arena: str,
    n: int,
    shard: int,
    nshards: int,
    only: list[str] | None,
    retry_failmem: bool,
) -> None:
    info = s5.check_environment()
    threads = s5.plan_threads(nshards)
    mem_mb = int(os.environ.get("MITER_MEM_LIMIT_MB", "4500"))
    cfgs = configs(n)
    names = only or tasks(arena)
    mine = [d for i, d in enumerate(ordered(arena, names)) if i % nshards == shard]
    root = ROOT / arena
    s5.write_manifest(
        root,
        f"manifest_{_tag(n)}_shard{shard}of{nshards}.json",
        {
            **info,
            "arena": arena,
            "n_configs": n,
            "seed": SEED,
            "leafwise_share": str(LEAFWISE_SHARE),
            "configs_digest": s5.configs_digest(cfgs),
            "fit_threads": threads,
            "nshards": nshards,
            "shard": shard,
            "mem_limit_mb": mem_mb,
            "physical_cores": s5.physical_cores(),
            "tasks": mine,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    print(
        f"[{arena}] shard {shard}/{nshards}: {len(mine)} tasks, {len(cfgs)} configs, {threads} thread(s) per fit, "
        f"cap {mem_mb} MB",
        flush=True,
    )
    # Children inherit these. miter caps its threads at the OpenMP maximum, so OMP_NUM_THREADS is
    # what v13 actually set (=1, notes/time_truth/REPORT.md); the BLAS caps keep numpy/sklearn in
    # AutoGluon's preprocessing from adding threads.
    os.environ["MITER_FIT_THREADS"] = str(threads)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = str(threads)
    s5.run_shard(
        __file__,
        ["--arena", arena, "--n-configs", str(n)],
        mine,
        root,
        _tag(n),
        mem_mb,
        retry_failmem,
    )


def cmd_one(arena: str, name: str, n: int) -> None:
    s5.check_environment()
    s5.set_data_caches()
    _run_task(arena, name, configs(n), ROOT / arena)


def cmd_smoke(arena: str, name: str) -> None:
    """Plumbing check: one 1-tree configuration through the full protocol, in a separate root."""
    s5.check_environment()
    s5.set_data_caches()
    root = ROOT.parent / f"{ROOT.name}_smoke" / arena
    t0 = time.time()
    df = _run_task(arena, name, {"_c1": {"n_estimators": 1}}, root)
    print(
        df[
            ["dataset", "method", "metric_error", "time_train_s", "time_infer_s"]
        ].to_string()
        if df is not None
        else df
    )
    print(f"SMOKE OK {arena} {name} {time.time() - t0:.1f}s threads={s5.fit_threads()}")


def _family_rows(df: Any, k: int) -> Any:
    fam = f"{FAMILY}_N{k}"
    df = df.assign(
        method=df["method"].str.replace(
            f"[New] {FAMILY} (", f"[New] {fam} (", regex=False
        ),
        config_type=f"[New] {fam}",
    )
    keep = [
        f"[New] {fam} ({kind})"
        for kind in (
            ("default",) if k == 0 else ("default", "tuned", "tuned + ensemble")
        )
    ]
    return df[df["method"].isin(keep)], keep


def cmd_summarize(arena: str, k: int) -> None:
    import pandas as pd

    s5.check_environment()
    s5.set_data_caches()
    ctx_cls, _ = _arena(arena)
    names = tasks(arena)
    root = ROOT / arena
    cfgs = configs(k)
    frames, missing = [], []
    for name in names:
        # Only tasks finished with at least k configurations: their first k are cached, so this
        # never trains. Anything else is unfinished and counts as a loss below.
        done_n = [
            int(p.name.removeprefix(".done_v14n"))
            for p in (root / name).glob(".done_v14n*")
        ]
        try:
            df = (
                _run_task(arena, name, cfgs, root)
                if any(n >= k for n in done_n)
                else None
            )
        except Exception as e:  # noqa: BLE001
            print(f"missing {name}: {type(e).__name__}: {e}", flush=True)
            df = None
        if df is None:
            missing.append(name)
        else:
            frames.append(df)
    if not frames:
        raise SystemExit(f"no finished task in {root} for n-configs >= {k}")
    new, methods = _family_rows(pd.concat(frames, ignore_index=True), k)
    ctx = ctx_cls()
    base = ctx.load_results(download_results=False if arena == "ta" else "auto")
    base = base[base["dataset"].isin(names)]
    new, filled = s5.fill_unfinished(new, names, base, methods)
    gb = base[base["method"].str.split(" ").str[0].isin(("GBM", "CAT", "XGB"))]
    out = ROOT / f"{arena}_cmp_{_tag(k)}"
    lines = [
        f"# miter integ/v14 on {'BeyondArena Lite' if arena == 'ba' else 'TabArena lite'}: "
        f"default + {k} configurations (space v14, seed {SEED}, leafwise_share {LEAFWISE_SHARE})",
        "",
        f"{len(names) - len(filled)} of {len(names)} tasks finished; unfinished counted as losses (PIPE#5): "
        f"{', '.join(filled) or 'none'}. Filled rows carry the slowest baseline's times (a penalty), so the "
        "median train/infer columns of miter rows are not real timings when anything was filled.",
        "",
    ]
    per_gb = None
    for tag, ta in (("GBDT only", gb), ("all methods", base)):
        lb, per = ctx.compare(
            output_dir=str(out / tag.replace(" ", "_")),
            new_results=new,
            ta_results=ta,
            datasets=names,
            subset="lite",
            return_results=True,
            plot=False,
            **(
                {"fillna": None, "calibration_method": None}
                if tag == "GBDT only"
                else {}
            ),
        )
        if tag == "GBDT only":
            per_gb = per
        lb = lb.reset_index(drop=True)
        lines += [
            f"## {tag}",
            "",
            "| # | method | elo | rank | winrate | median train s | median infer s |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for i, r in lb.iterrows():
            m = str(r["method"])
            if (
                tag == "GBDT only"
                or "[New]" in m
                or i < 15
                or m.split(" ")[0] in ("GBM", "CAT", "XGB")
            ):
                v = {
                    c: float(r[c]) if c in r and pd.notna(r[c]) else float("nan")
                    for c in (
                        "elo",
                        "rank",
                        "winrate",
                        "median_time_train_s",
                        "median_time_infer_s",
                    )
                }
                lines.append(
                    f"| {i + 1} | {m} | {v['elo']:.0f} | {v['rank']:.1f} | {v['winrate']:.3f} | "
                    f"{v['median_time_train_s']:.1f} | {v['median_time_infer_s']:.2f} |"
                )
        lines.append("")
    piv = per_gb.pivot_table(
        index="dataset", columns="method", values="metric_error", aggfunc="mean"
    )
    lines += [
        "## Paired vs CatBoost (relative error, negative = miter better)",
        "",
        "| miter | vs | n | miter better | median | mean |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in methods:
        for b in ("CAT (default)", "CAT (tuned + ensemble)"):
            if m in piv and b in piv:
                r = (
                    (100 * (piv[m] - piv[b]) / piv[b])
                    .replace([float("inf"), -float("inf")], float("nan"))
                    .dropna()
                )
                lines.append(
                    f"| {m} | {b} | {len(r)} | {int((r < 0).sum())} | {r.median():+.2f}% | {r.mean():+.2f}% |"
                )
    named = [d for d in piv.index if any(t.lower() in d.lower() for t in NAMED_TASKS)]
    if named and "CAT (default)" in piv:
        lines += ["", "## Named tasks (vs CAT default)", ""]
        for d in named:
            cells = [
                f"{m.split('(')[-1].rstrip(')')}: {100 * (piv.loc[d, m] / piv.loc[d, 'CAT (default)'] - 1):+.2f}%"
                for m in methods
                if m in piv
            ]
            lines.append(f"- {d}: " + ", ".join(cells))
    piv.round(6).to_csv(ROOT / f"{arena}_{_tag(k)}_per_task.csv")
    path = SUMMARY_DIR / f"stage5_{arena}_{_tag(k)}_summary.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("env")
    sp.add_parser("selftest")
    c = sp.add_parser("configs")
    c.add_argument("--n-configs", type=int, default=25)
    for name in ("list", "run", "one", "summarize", "smoke"):
        p = sp.add_parser(name)
        p.add_argument("--arena", choices=("ba", "ta"), required=True)
        if name in ("run", "one", "summarize"):
            p.add_argument("--n-configs", type=int, required=True)
        if name in ("one", "smoke"):
            p.add_argument("--task", required=True)
        if name == "run":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--nshards", type=int, default=1)
            p.add_argument("--only", nargs="*")
            p.add_argument("--retry-failmem", action="store_true")
    a = ap.parse_args()
    if a.cmd == "env":
        cmd_env()
    elif a.cmd == "selftest":
        s5.selftest()
    elif a.cmd == "configs":
        cmd_configs(a.n_configs)
    elif a.cmd == "list":
        s5.set_data_caches()
        cmd_list(a.arena)
    elif a.cmd == "run":
        s5.set_data_caches()
        cmd_run(a.arena, a.n_configs, a.shard, a.nshards, a.only, a.retry_failmem)
    elif a.cmd == "one":
        cmd_one(a.arena, a.task, a.n_configs)
    elif a.cmd == "summarize":
        cmd_summarize(a.arena, a.n_configs)
    elif a.cmd == "smoke":
        cmd_smoke(a.arena, a.task)


if __name__ == "__main__":
    main()
