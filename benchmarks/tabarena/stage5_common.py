"""Shared pieces of the stage-5 runners (BeyondArena Lite and TabArena lite on integ/v14).

- ``check_environment``: refuse a pandas version outside AutoGluon's own pin. AutoGluon 1.6's
  ``FillNaFeatureGenerator`` calls ``DataFrame.fillna(..., downcast=False)``, which pandas 3 removed;
  under pandas 3 every task with a text/object column fails in AutoGluon's
  feature pipeline (9 BeyondArena Lite tasks, see notes/stage5_infra/REPORT.md). pandas 3 would also
  change how text columns are typed (``str`` dtype by default), so the protocol must run on the
  pandas AutoGluon supports (2.3.x in the TabArena venv), not on a pandas-3 overlay.
- ``fit_threads`` (used by stage5_model.MiterV14): threads per fold fit and per predict. integ/v14's adapter
  (d0ec778, PIPE#11) gives each sequentially fitted fold all physical cores; with several shards
  that is shards x cores threads. The runners cap it so that shards x threads <= physical cores;
  the default, 1 thread per fold, is the v13 / BeyondArena 2026-12-01 protocol (and TabArena's own:
  8 folds in parallel, 1 CPU each on its 8-vCPU machines).
- ``run_shard``: every task in its own process group with an RSS cap; FAIL_MEM tasks are marked and
  can be retried later alone with a higher cap.
- ``fill_unfinished``: unfinished tasks count as losses in the summaries (audit PIPE#5), never dropped.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PANDAS_PIN_DIST = "autogluon.features"


# ---------------------------------------------------------------------------------------------
# environment


def check_environment() -> dict[str, str]:
    """Versions of the protocol stack; SystemExit if pandas is outside AutoGluon's requirement
    (set MITER_S5_ALLOW_ANY_PANDAS=1 only for load-only diagnostics)."""
    from importlib import metadata

    import pandas as pd

    info = {"python": sys.version.split()[0], "pandas": pd.__version__}
    for dist in (
        "autogluon.features",
        "autogluon.core",
        "tabarena",
        "data-foundry",
        "numpy",
        "miter",
    ):
        try:
            info[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            info[dist] = "missing"
    spec = ""
    try:
        for req in metadata.requires(PANDAS_PIN_DIST) or []:
            name = req.split(";")[0].strip()
            if name.lower().startswith("pandas") and not name[6:7].isalnum():
                spec = name[6:].strip().strip("()")
                break
    except metadata.PackageNotFoundError:
        pass
    info["autogluon_pandas_spec"] = spec
    if spec:
        from packaging.specifiers import SpecifierSet

        if (
            pd.__version__ not in SpecifierSet(spec)
            and os.environ.get("MITER_S5_ALLOW_ANY_PANDAS") != "1"
        ):
            raise SystemExit(
                f"pandas {pd.__version__} is outside AutoGluon's requirement pandas{spec} "
                f"({PANDAS_PIN_DIST} {info['autogluon.features']}). Under pandas 3 AutoGluon's "
                "FillNaFeatureGenerator fails (fillna(downcast=...) was removed) on every task with "
                "missing text values, and text columns change dtype. Use a venv layered on the "
                "TabArena venv (pandas 2.3.x), e.g. benchmarks/tabarena/stage5_make_venv.sh."
            )
    import miter

    info["miter_file"] = str(Path(miter.__file__).resolve())
    try:
        du = json.loads(
            Path(metadata.distribution("miter")._path, "direct_url.json").read_text()
        )  # type: ignore[attr-defined]
        src = du.get("url", "").removeprefix("file://")
        info["miter_source"] = src
        if src and Path(src).exists():
            info["miter_source_head"] = subprocess.run(
                ["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
    except Exception:  # noqa: BLE001 (informational only)
        pass
    return info


def set_data_caches() -> None:
    """Same data caches as the earlier TabArena runners (run_tabarena_ensemble.py), without
    depending on the worktree they run from: the shared pandas-2 OpenML cache of the main checkout."""
    here = Path(__file__).resolve().parent
    # the main checkout (this file may run from a worktree elsewhere)
    common = subprocess.run(
        [
            "git",
            "-C",
            str(here),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    main_root = Path(common).parent if common else here.parents[1]
    histree = Path(os.environ.get("HISTREE_DIR", main_root.parent / "histree"))
    os.environ.setdefault(
        "TABARENA_CACHE", str(histree / "research" / "results" / "tabarena_cache")
    )
    cache = os.environ.get("MITER_OPENML_CACHE")
    if cache is None:
        main = main_root / "benchmarks" / "results" / "raw" / "openml_cache_pandas2"
        local = here.parent / "results" / "raw" / "openml_cache_pandas2"
        cache = str(main if main.exists() else local)
    import openml

    openml.config.set_root_cache_directory(cache)


# ---------------------------------------------------------------------------------------------
# threads


def physical_cores() -> int:
    from miter.tabarena import _physical_cpu_count

    return _physical_cpu_count()


def fit_threads() -> int:
    """Threads per fold fit / predict for this process (set by the shard parent)."""
    return max(1, int(os.environ.get("MITER_FIT_THREADS", "1")))


def plan_threads(nshards: int) -> int:
    """Threads per fit for a launch of ``nshards`` shard processes; exits if shards x threads
    would exceed the physical cores (unless MITER_ALLOW_OVERSUBSCRIBE=1)."""
    t = fit_threads()
    cores = physical_cores()
    if nshards * t > cores and os.environ.get("MITER_ALLOW_OVERSUBSCRIBE") != "1":
        raise SystemExit(
            f"{nshards} shards x {t} threads = {nshards * t} > {cores} physical cores. Lower "
            "MITER_FIT_THREADS or --nshards (or set MITER_ALLOW_OVERSUBSCRIBE=1 knowingly)."
        )
    return t


# ---------------------------------------------------------------------------------------------
# configurations


def fixed_name_spec(
    model_cls: type, family: str, configs: dict[str, dict[str, Any]]
) -> Any:
    """TabArena method spec whose configurations carry fixed name suffixes (``_c1``, ``_s001``...)
    instead of positional ones, so subsets and extensions reuse cached results."""
    from tabarena.utils.config_utils import CustomAGConfigGenerator

    class _FixedNameGenerator(CustomAGConfigGenerator):
        def __init__(self, tagged: list[dict[str, Any]], **kwargs: Any) -> None:
            super().__init__(
                search_space_func=lambda n=0: [], manual_configs=[], **kwargs
            )
            self._tagged = tagged

        def generate_all_configs_lst(
            self, num_random_configs: int, name_id_suffix: str = ""
        ) -> list[dict]:
            return copy.deepcopy(self._tagged)

    tagged = [{**c, "ag_args": {"name_suffix": s}} for s, c in configs.items()]
    return (_FixedNameGenerator(tagged, model_cls=model_cls, name=family), 0)


def configs_digest(configs: dict[str, dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(configs, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------
# shards


def _group_rss_kb(pgid: int) -> int:
    out = subprocess.run(
        ["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True
    ).stdout.split()
    return sum(
        int(r) for g, r in zip(out[::2], out[1::2], strict=True) if int(g) == pgid
    )


def run_shard(
    script: str,
    child_args: list[str],
    names: list[str],
    root: Path,
    tag: str,
    mem_mb: int,
    retry_failmem: bool = False,
) -> None:
    """Run ``script one --task NAME *child_args`` for each name, one process group at a time,
    killed above ``mem_mb`` of RSS (whole group). Markers in ``root/NAME``: ``.done_TAG``,
    ``.failmem_TAG`` (skipped unless retry_failmem), ``.fail_TAG`` (exception; retried next run)."""
    limit = mem_mb * 1000
    for name in names:
        d = root / name
        done, failmem, fail = (
            d / f".done_{tag}",
            d / f".failmem_{tag}",
            d / f".fail_{tag}",
        )
        if done.exists() or (failmem.exists() and not retry_failmem):
            continue
        d.mkdir(parents=True, exist_ok=True)
        for m in (failmem, fail):
            m.unlink(missing_ok=True)
        t0, peak = time.time(), 0
        p = subprocess.Popen(
            [
                sys.executable,
                "-W",
                "ignore",
                script,
                "one",
                "--task",
                name,
                *child_args,
            ],
            start_new_session=True,
        )
        killed = False
        while p.poll() is None:
            peak = max(peak, _group_rss_kb(p.pid))
            if peak > limit:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                failmem.write_text(f"killed at {peak / 1e3:.0f} MB (cap {mem_mb} MB)\n")
                print(
                    f"FAIL_MEM dataset={name} wall={time.time() - t0:.1f}s rss {peak / 1e3:.0f} MB",
                    flush=True,
                )
                killed = True
                break
            time.sleep(1)
        if killed:
            continue
        ok = p.returncode == 0
        (done if ok else fail).write_text(
            f"rc={p.returncode} wall={time.time() - t0:.1f}s peak={peak / 1e3:.0f}MB\n"
        )
        print(
            f"{'DONE' if ok else 'FAIL'} dataset={name} wall={time.time() - t0:.1f}s peak {peak / 1e3:.0f} MB",
            flush=True,
        )


def write_manifest(root: Path, name: str, info: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(
        json.dumps(info, indent=2, sort_keys=True, default=str) + "\n"
    )


# ---------------------------------------------------------------------------------------------
# summaries


def fill_unfinished(
    new: Any, names: list[str], base: Any, methods: list[str]
) -> tuple[Any, list[str]]:
    """Add a row for every (method, task) of ``methods`` x ``names`` that has no result: error =
    the worst baseline error on that task (x 1.000001, so it loses to every baseline), times = the
    slowest baseline's. Returns (frame, list of filled task names). Audit PIPE#5: unfinished tasks
    are losses, never silently dropped."""
    import numpy as np
    import pandas as pd

    rows = []
    filled: set[str] = set()
    for m in methods:
        have = set(new.loc[new["method"] == m, "dataset"])
        tmpl_rows = new[new["method"] == m]
        if len(tmpl_rows) == 0:
            continue
        tmpl = tmpl_rows.iloc[0]
        for d in names:
            if d in have:
                continue
            b = base[base["dataset"] == d]
            if len(b) == 0:
                continue
            r = tmpl.copy()
            r["dataset"] = d
            if "fold" in r:
                r["fold"] = int(b["fold"].iloc[0]) if "fold" in b else 0
            worst = float(np.nanmax(b["metric_error"].to_numpy(dtype=float)))
            r["metric_error"] = worst * 1.000001 + 1e-12
            if "metric_error_val" in r:
                r["metric_error_val"] = r["metric_error"]
            for c in ("time_train_s", "time_infer_s"):
                if c in r and c in b:
                    r[c] = float(np.nanmax(b[c].to_numpy(dtype=float)))
            for c in ("metric", "problem_type", "tid", "task_id", "dataset_id"):
                if c in r and c in b:
                    r[c] = b[c].iloc[0]
            if "imputed" in r:
                r["imputed"] = True
            rows.append(r)
            filled.add(d)
    if rows:
        new = pd.concat([new, pd.DataFrame(rows)], ignore_index=True)
    return new, sorted(filled)


def selftest() -> None:
    """Pure-pandas checks of fill_unfinished (no AutoGluon)."""
    import pandas as pd

    base = pd.DataFrame(
        {
            "dataset": ["a", "a", "b", "b"],
            "fold": 0,
            "method": ["CAT", "GBM", "CAT", "GBM"],
            "metric_error": [0.1, 0.3, 0.2, 0.5],
            "time_train_s": [1.0, 9.0, 2.0, 3.0],
            "time_infer_s": [0.1, 0.2, 0.3, 0.4],
            "metric": ["auc", "auc", "rmse", "rmse"],
            "problem_type": ["binary", "binary", "regression", "regression"],
        }
    )
    new = pd.DataFrame(
        {
            "dataset": ["a"],
            "fold": [0],
            "method": ["M (default)"],
            "metric_error": [0.05],
            "metric_error_val": [0.04],
            "time_train_s": [5.0],
            "time_infer_s": [0.5],
            "metric": ["auc"],
            "problem_type": ["binary"],
            "imputed": [False],
        }
    )
    out, filled = fill_unfinished(new, ["a", "b"], base, ["M (default)"])
    assert filled == ["b"], filled
    rb = out[out["dataset"] == "b"].iloc[0]
    assert (
        rb["metric_error"] > 0.5
        and rb["metric"] == "rmse"
        and rb["problem_type"] == "regression"
    )
    assert rb["time_train_s"] == 3.0 and bool(rb["imputed"]) is True
    assert (
        len(out) == 2
        and float(out.loc[out["dataset"] == "a", "metric_error"].iloc[0]) == 0.05
    )
    print("selftest OK")
