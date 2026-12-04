"""Adapters: a run spec (dict from the job file) -> list of Jobs. Nothing here starts a process.

Common keys of a run spec: `adapter`, `name` (default: the adapter), `python` (interpreter),
`cwd`, `env`, `cap_mb`, `rclass`, `wrap` (prefix command), `priority`.
Paths and `${VAR}` are expanded by the job-file loader.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from core import Job

# Relative cost of one split per arm in miter-dev (CatBoost is the slow one; measured on pool.log
# of 2026-12-04: CB suite jobs 100-3000+ s, the others 40-250 s).
ARM_COST = {"CB": 8.0}


def _wrap(spec):
    return list(spec.get("wrap", []))


def _common(spec, name):
    return dict(run=spec.get("name", name), cwd=str(spec.get("cwd", ".")), env=dict(spec.get("env", {})),
                rclass=spec.get("rclass", "default"), wrap=_wrap(spec), priority=float(spec.get("priority", 0)))


def _measured_secs(raw, role):
    """{(arm, pid): mean seconds per finished split} from the `secs` column of existing split CSVs."""
    import csv
    acc = {}
    for f in (raw / role).glob("*/*_s*.csv"):
        try:
            with f.open() as fh:
                row = next(csv.DictReader(fh))
            acc.setdefault((f.parent.name, int(row["pid"])), []).append(float(row["secs"]))
        except (OSError, KeyError, ValueError, StopIteration):
            continue
    return {k: sum(v) / len(v) for k, v in acc.items()}


def _estimate(arm, pid, measured, formula):
    """Seconds per split: this arm's own measurement, else other arms' scaled by ARM_COST, else the formula."""
    if (arm, pid) in measured:
        return measured[(arm, pid)]
    others = sorted(v * ARM_COST.get(arm, 1.0) / ARM_COST.get(a, 1.0) for (a, p), v in measured.items() if p == pid)
    return others[len(others) // 2] if others else formula


def miter_dev(spec):
    """One job per (arm, role, pid) of miter-dev: `run_dev.py one ARM --role R --pid P`.

    spec: repo (checkout with benchmarks/miter_dev), python, arms: ["CB", ["BASE", "pilot"], ...] (an arm
    alone uses `role`, default "suite"), raw (default: <repo>/benchmarks/miter_dev/raw or MITER_DEV_RAW).
    Done = all split CSVs; failed = <pid>.failmem (as run_dev.py cmd_run and pool.py).
    """
    dev = Path(spec["repo"]) / "benchmarks" / "miter_dev"
    suite = json.loads((dev / "miter_dev_v1.json").read_text())
    raw = Path(spec.get("raw") or spec.get("env", {}).get("MITER_DEV_RAW") or dev / "raw")
    cap = int(spec.get("cap_mb", 3500))
    out, measured = [], {}
    for item in spec["arms"]:
        arm, role = (item, spec.get("role", "suite")) if isinstance(item, str) else item
        for p in suite["problems"]:
            if p["role"] != role:
                continue
            d = raw / role / arm
            n = p.get("outer_folds", p.get("draws", 3))
            k = p["entry"]["row"].get("k", 2) if "row" in p.get("entry", {}) else 2
            formula = ARM_COST.get(arm, 1.0) * (0.3 + p["n_src"] ** 0.5 / 100) * max(1, k) ** 0.5
            est = n * _estimate(arm, p["pid"], measured.setdefault(role, _measured_secs(raw, role)), formula)
            cmd = [spec["python"], "-W", "ignore", str(dev / "run_dev.py"), "one", arm, "--role", role, "--pid", str(p["pid"])]
            out.append(Job(id=f"{spec.get('name', 'miter_dev')}/{arm}-{role}/{p['pid']}-{p['name']}"[:120], cmd=cmd,
                           mem_mb=cap, done=[str(d / f"{p['pid']}_s{s}.csv") for s in range(n)],
                           fail_marker=str(d / f"{p['pid']}.failmem"), expected_s=est, group=f"{arm}-{role}",
                           match=f"run_dev.py one {arm} --role {role} --pid {p['pid']}",
                           **_common(spec, "miter_dev")))
    return out


def _tasks(spec):
    """Task names (and optional expected seconds): `tasks` (list of names or [name, expected_s]),
    `tasks_file` (one "name [expected_s]" per line), `tasks_dir` (its subdirectories) or `tasks_cmd`
    (a command printing such lines; it is run, so only use it when starting a real run)."""
    raw = []
    if "tasks" in spec:
        raw = spec["tasks"]
    elif "tasks_file" in spec:
        raw = Path(spec["tasks_file"]).read_text().splitlines()
    elif "tasks_dir" in spec:
        raw = sorted(p.name for p in Path(spec["tasks_dir"]).iterdir() if p.is_dir())
    elif "tasks_cmd" in spec:
        raw = subprocess.run(spec["tasks_cmd"], capture_output=True, text=True, check=True,
                             cwd=spec.get("cwd", ".")).stdout.splitlines()
    out = []
    for t in raw:
        if isinstance(t, (list, tuple)):
            out.append((str(t[0]), float(t[1]) if len(t) > 1 else 600.0))
        elif t.strip():
            parts = t.split()
            out.append((parts[0], float(parts[1]) if len(parts) > 1 else 600.0))
    skip = set(spec.get("skip", []))
    return [(n, e) for n, e in out if n not in skip]


def ba_tuned(spec):
    """BeyondArena tuned small tasks: `run_ba_tuned_small.py one --task T`.
    spec: script, root (MITER_BA_TUNED_ROOT; <root>/<T>.done and .failmem as cmd_run), python, tasks*.
    `one` writes no marker: the scheduler creates <T>.done on rc 0 (as cmd_run does)."""
    root = Path(spec["root"])
    env = {"MITER_BA_TUNED_ROOT": str(root), **spec.get("env", {})}
    spec = {**spec, "env": env}
    out = []
    for name, est in _tasks(spec):
        out.append(Job(id=f"{spec.get('name', 'ba_tuned')}/{name}", cmd=[spec["python"], "-W", "ignore", spec["script"], "one", "--task", name],
                       mem_mb=int(spec.get("cap_mb", 4500)), done=[str(root / f"{name}.done")], write_done=str(root / f"{name}.done"),
                       fail_marker=str(root / f"{name}.failmem"), expected_s=est, group="ba",
                       match=f"{Path(spec['script']).name} one --task {name}", **{**_common(spec, "ba_tuned"), "rclass": spec.get("rclass", "autogluon")}))
    return out


def tabarena_v13(spec):
    """TabArena v13: `run_tabarena_v13_51.py one --task T`.
    spec: script, exp_root (<exp_root>/<T>/.done_v13 | .failmem_v13), python, tasks*."""
    root = Path(spec["exp_root"])
    out = []
    for name, est in _tasks(spec):
        out.append(Job(id=f"{spec.get('name', 'ta_v13')}/{name}", cmd=[spec["python"], "-W", "ignore", spec["script"], "one", "--task", name],
                       mem_mb=int(spec.get("cap_mb", 4500)), done=[str(root / name / ".done_v13")], write_done=str(root / name / ".done_v13"),
                       fail_marker=str(root / name / ".failmem_v13"), expected_s=est, group="ta",
                       match=f"{Path(spec['script']).name} one --task {name}", **{**_common(spec, "ta_v13"), "rclass": spec.get("rclass", "autogluon")}))
    return out


def calib(spec):
    """Calibration: `calib.py one ARM NAME`; spec: script, out (calib/out), arms ["CAT", "GBM"], tasks*.
    Done = <out>/<ARM>/<NAME>.csv (written by `one`), failed = <NAME>.failmem."""
    out_dir = Path(spec["out"])
    out = []
    for arm in spec["arms"]:
        for name, est in _tasks(spec):
            out.append(Job(id=f"{spec.get('name', 'calib')}/{arm}/{name}", cmd=[spec["python"], "-W", "ignore", spec["script"], "one", arm, name],
                           mem_mb=int(spec.get("cap_mb", 4500)), done=[str(out_dir / arm / f"{name}.csv")],
                           fail_marker=str(out_dir / arm / f"{name}.failmem"), expected_s=est, group=arm,
                           match=f"{Path(spec['script']).name} one {arm} {name}", **{**_common(spec, "calib"), "rclass": spec.get("rclass", "autogluon")}))
    return out


def commands(spec):
    """Generic list of commands. spec: jobs: [{name, cmd (list or shell string), done: [paths], fail_marker,
    mem_mb, expected_s, priority, rclass, cwd, env, match}], defaults taken from the run spec."""
    out = []
    for i, c in enumerate(spec["jobs"]):
        cmd = c["cmd"]
        cmd = ["bash", "-c", cmd] if isinstance(cmd, str) else list(cmd)
        base = _common(spec, "commands")
        for k in ("cwd", "env", "rclass", "priority"):
            if k in c:
                base[k] = c[k]
        name = c.get("name", f"{i}")
        out.append(Job(id=f"{base['run']}/{name}", cmd=cmd, mem_mb=int(c.get("mem_mb", spec.get("cap_mb", 3500))),
                       done=list(c.get("done", [])), fail_marker=c.get("fail_marker"), write_done=c.get("write_done"),
                       expected_s=float(c.get("expected_s", 60)), group=c.get("group", "cmd"), match=c.get("match"),
                       max_s=c.get("max_s"), **base))
    return out


# Rough cost of one S fit per library, from the 200k Higgs smoke fits: used only for the order inside a priority
# tier and as the ETA fallback (bsched status uses the finished jobs' real walls once there are some).
SPEED_COST = {"miter": 1.7, "lgb": 0.15, "xgb": 0.18, "cb": 0.7}  # 1e-3 s of 1-thread CPU per row, higgs 200k smoke


def speed_set(spec):
    """Speed set S (notes/METHODOLOGY_v2.md 3.6): `run_s.py one --dataset D --size N --method M --threads T --seed K`.

    spec: repo (checkout with benchmarks/speed_set), python, data (frozen arrays + manifest.json), out
    (done markers = <out>/<D>_<N>_<M>_t<T>_s<K>.json), methods, datasets (default: all in the manifest),
    plan: [{"threads": 4, "sizes": [10000, 50000, 200000], "seeds": 3}, {"threads": 4, "sizes": ["full"], "seeds": 1}, ...],
    cap_mb (default) and cap_mb_by_size {"full": 9000, "200000": 5000}, expected_s_per_row (dict method -> s per
    training row, from the smoke fits) , rclass (use "timing").
    Order: smallest size first (priority falls with the size rank), then longer jobs first.
    No `failmem` marker: a job killed above its cap is retried on the next start only if the cap was raised
    (its marker is <out>/<name>.failmem, so delete it to retry).
    """
    root = Path(spec["data"])
    man = json.loads((root / "manifest.json").read_text())["datasets"]
    names = spec.get("datasets") or sorted(man)
    out = Path(spec["out"])
    per_row = {**{m: 1e-3 * c for m, c in SPEED_COST.items()}, **spec.get("expected_s_per_row", {})}
    caps = spec.get("cap_mb_by_size", {})
    jobs = []
    for ds in names:
        ent = man[ds]
        for block in spec["plan"]:
            for size in block["sizes"]:
                n = ent["n_pool"] if size == "full" else int(size)
                if size != "full" and n not in ent["sizes"]:
                    continue
                rank = (ent["sizes"].index(n) if n in ent["sizes"] else len(ent["sizes"]) - 1)
                for m in spec["methods"]:
                    for seed in range(int(block["seeds"])):
                        t = int(block["threads"])
                        name = f"{ds}_{size}_{m}_t{t}_s{seed}"
                        est = per_row[m] * n * (1.0 if t == 1 else 0.4)
                        jobs.append(Job(
                            id=f"{spec.get('name', 'speed_set')}/{name}",
                            cmd=[spec["python"], "-W", "ignore", str(Path(spec["repo"]) / "benchmarks/speed_set/run_s.py"), "one",
                                 "--dataset", ds, "--size", str(size), "--method", m, "--threads", str(t), "--seed", str(seed),
                                 "--data", str(root), "--out", str(out)],
                            mem_mb=int(caps.get(str(size), spec.get("cap_mb", 4500))),
                            done=[str(out / f"{name}.json")], fail_marker=str(out / f"{name}.failmem"),
                            expected_s=est, group=f"{m}-{size}-t{t}",
                            match=f"--dataset {ds} --size {size} --method {m} --threads {t} --seed {seed} --data {root} --out {out}",
                            **{**_common(spec, "speed_set"), "rclass": spec.get("rclass", "timing"),
                               "priority": float(spec.get("priority", 0)) + 100 - 10 * rank - (1 if t == 1 else 0)}))
    return jobs


ADAPTERS = {"miter_dev": miter_dev, "ba_tuned": ba_tuned, "tabarena_v13": tabarena_v13, "calib": calib,
            "commands": commands, "speed_set": speed_set}
