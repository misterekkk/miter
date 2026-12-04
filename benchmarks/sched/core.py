"""Job model and scheduler core (stdlib only).

A Job is a command with a memory cap, a "done" check (files that must exist), a "failed" marker
(written when the job is killed above its cap) and scheduling hints. The Scheduler runs jobs in a
pool of workers: each job in its own process group, RSS of the whole group polled every `poll_s`
seconds, SIGTERM then SIGKILL above the cap.
"""
from __future__ import annotations

import glob
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Job:
    id: str                       # unique, "<run>/<group>/<name>"
    run: str                      # which run (job-file entry) it belongs to
    cmd: list[str]
    cwd: str = "."
    env: dict = field(default_factory=dict)
    mem_mb: int = 3500            # RSS cap of the whole process group
    done: list[str] = field(default_factory=list)  # paths / globs; all must exist (>= 1 match each)
    fail_marker: str | None = None  # written when killed above the cap; its presence = "failed, skip"
    write_done: str | None = None   # created by the scheduler on rc == 0 (runners that write no marker)
    expected_s: float = 60.0      # expected wall time (ordering, ETA fallback)
    priority: float = 0.0         # higher first; ties: longer expected_s first
    rclass: str = "default"       # "timing" = exclusive; others may have per-class limits
    group: str = ""               # sub-key for ETA statistics (e.g. the arm)
    match: str | None = None      # command-line tail that identifies the job in `ps` (deferral)
    wrap: list[str] = field(default_factory=list)  # prefix, e.g. ["nice", "-n", "5"]
    max_s: float | None = None    # optional wall limit

    def full_cmd(self):
        return [*self.wrap, *self.cmd]

    def match_key(self):
        return self.match if self.match is not None else " ".join(self.cmd[1:])

    def is_done(self):
        return bool(self.done) and all(glob.glob(p) for p in self.done)

    def is_failed(self):
        return bool(self.fail_marker) and Path(self.fail_marker).exists()


def sort_key(j: Job):
    return (-j.priority, -j.expected_s, j.id)


# ---------------------------------------------------------------- system probes (injectable)

def ps_commands():
    return subprocess.run(["ps", "-Ao", "command="], capture_output=True, text=True).stdout.splitlines()


def free_pct():
    try:
        o = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 100
    for line in o.splitlines():
        if "free percentage" in line:
            return int(line.split(":")[1].strip().rstrip("%"))
    return 100


def group_rss_kb(pgids):
    """{pgid: total RSS in KB} for the given process groups, one `ps` call."""
    o = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True).stdout.split()
    out = dict.fromkeys(pgids, 0)
    for g, r in zip(o[::2], o[1::2], strict=False):
        if int(g) in out:
            out[int(g)] += int(r)
    return out


def running_elsewhere(job: Job, lines=None):
    key = job.match_key()
    lines = ps_commands() if lines is None else lines
    return any(line.rstrip().endswith(key) for line in lines)


# ---------------------------------------------------------------- scheduler

@dataclass
class Running:
    job: Job
    proc: subprocess.Popen
    t0: float
    peak_kb: int = 0
    log: object = None


class Scheduler:
    def __init__(self, jobs, state_dir, workers=4, mem_budget_mb=12000, min_free_pct=30, poll_s=1.0,
                 class_limits=None, grace_s=5.0, free_fn=free_pct, ps_fn=ps_commands, rss_fn=group_rss_kb,
                 say=None, preflight_fn=None, preflight_log_s=300.0):
        self.pending = sorted(jobs, key=sort_key)
        self.state = Path(state_dir)
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "logs").mkdir(exist_ok=True)
        self.workers, self.budget, self.min_free, self.poll = workers, mem_budget_mb, min_free_pct, poll_s
        self.class_limits = class_limits or {}
        self.grace = grace_s
        self.free_fn, self.ps_fn, self.rss_fn = free_fn, ps_fn, rss_fn
        self.running: dict[int, Running] = {}
        self.stopping = False
        self.say = say or self._say
        self.preflight_fn, self.preflight_log_s = preflight_fn, preflight_log_s  # timing jobs only: None = go, str = wait
        self._pf_last = (None, 0.0)
        self.counts = {"DONE": 0, "FAIL": 0, "FAIL_MEM": 0, "FAIL_TIME": 0}

    # -- logging
    def _say(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with (self.state / "sched.log").open("a") as fh:
            fh.write(line + "\n")

    def _event(self, r: Running, status, rc):
        wall = time.time() - r.t0
        j = r.job
        rec = dict(ts=time.time(), id=j.id, run=j.run, group=j.group, status=status, wall=round(wall, 1),
                   peak_mb=round(r.peak_kb / 1e3), rc=rc, rclass=j.rclass)
        with (self.state / "events.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.counts[status] = self.counts.get(status, 0) + 1
        self.say(f"{status} {j.id} {wall:.0f}s peak {r.peak_kb / 1e3:.0f} MB rc {rc}")

    # -- killing
    def _kill_group(self, r: Running):
        pg = r.proc.pid
        for sig in (signal.SIGTERM, None):
            try:
                if sig is None:
                    os.killpg(pg, signal.SIGKILL)
                else:
                    os.killpg(pg, sig)
            except ProcessLookupError:
                break
            if sig is not None:
                end = time.time() + self.grace
                while time.time() < end and r.proc.poll() is None:
                    time.sleep(0.05)
                if r.proc.poll() is not None:
                    # leader gone; make sure no stragglers are left in the group
                    try:
                        os.killpg(pg, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
        r.proc.wait()

    # -- one tick
    def _poll(self):
        if not self.running:
            return
        rss = self.rss_fn(list(self.running))
        for pg, r in list(self.running.items()):
            r.peak_kb = max(r.peak_kb, rss.get(pg, 0))
            j = r.job
            rc = r.proc.poll()
            if rc is None and r.peak_kb > j.mem_mb * 1000:
                self._kill_group(r)
                if j.fail_marker:
                    Path(j.fail_marker).parent.mkdir(parents=True, exist_ok=True)
                    Path(j.fail_marker).write_text(f"killed at {r.peak_kb / 1e3:.0f} MB (cap {j.mem_mb})\n")
                self._finish(pg, r, "FAIL_MEM", "killed")
            elif rc is None and j.max_s and time.time() - r.t0 > j.max_s:
                self._kill_group(r)
                self._finish(pg, r, "FAIL_TIME", "killed")
            elif rc is not None:
                if rc == 0 and j.write_done:
                    Path(j.write_done).parent.mkdir(parents=True, exist_ok=True)
                    Path(j.write_done).write_text("done\n")
                ok = rc == 0 and (j.is_done() if j.done else True)
                if not ok:
                    try:  # leftovers of a crashed job
                        os.killpg(pg, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self._finish(pg, r, "DONE" if ok else "FAIL", rc)

    def _finish(self, pg, r, status, rc):
        if r.log:
            r.log.close()
        self._event(r, status, rc)
        del self.running[pg]

    def _eligible(self, j: Job, ps_lines):
        if j.is_done() or j.is_failed():
            return "skip"
        if running_elsewhere(j, ps_lines):
            return "elsewhere"
        n_cls = sum(1 for r in self.running.values() if r.job.rclass == j.rclass)
        if j.rclass in self.class_limits and n_cls >= self.class_limits[j.rclass]:
            return "class"
        used = sum(r.job.mem_mb for r in self.running.values())
        if self.running and used + j.mem_mb > self.budget:
            return "budget"
        return "ok"

    def _start(self, j: Job):
        env = dict(os.environ, **{k: str(v) for k, v in j.env.items()})
        logf = (self.state / "logs" / (j.id.replace("/", "__") + ".log")).open("a")
        proc = subprocess.Popen(j.full_cmd(), cwd=j.cwd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                start_new_session=True)
        self.running[proc.pid] = Running(j, proc, time.time(), 0, logf)
        self.say(f"START {j.id} cap {j.mem_mb} MB expected {j.expected_s:.0f}s ({len(self.running)} running)")

    def _fill(self):
        if self.stopping:
            return
        while self.pending and len(self.running) < self.workers:
            if any(r.job.rclass == "timing" for r in self.running.values()):
                return  # a timing job runs alone
            if self.free_fn() < self.min_free:
                return
            ps_lines = self.ps_fn()
            pick = None
            for i, j in enumerate(self.pending):
                why = self._eligible(j, ps_lines)
                if why == "skip":
                    pick = (i, None)
                    break
                if j.rclass == "timing" and why in ("ok", "budget", "class"):
                    if self.running:
                        return  # drain: nothing new starts until the exclusive job can run alone
                    if self.preflight_fn and (why_not := self.preflight_fn()):
                        last, ts = self._pf_last  # log a change at once, the same reason every preflight_log_s
                        if why_not != last or time.time() - ts > self.preflight_log_s:
                            self.say(f"WAIT pre-flight (timing job {j.id}): {why_not}")
                            self._pf_last = (why_not, time.time())
                        return
                    pick = (i, j)
                    break
                if why == "ok":
                    pick = (i, j)
                    break
            if pick is None:
                return
            i, j = pick
            self.pending.pop(i)
            if j is not None:
                self._start(j)
                if j.rclass == "timing":
                    return

    def run(self):
        lock = self.state / "lock"
        if lock.exists():
            try:
                old = int(lock.read_text())
                os.kill(old, 0)
                raise SystemExit(f"another scheduler (pid {old}) uses {self.state}")
            except (ValueError, ProcessLookupError):
                pass
        lock.write_text(str(os.getpid()))

        def stop(signum, _):
            self.stopping = True
            self.say(f"signal {signum}: stopping, killing {len(self.running)} running jobs (they restart next time)")
            for r in list(self.running.values()):
                self._kill_group(r)
            self.running.clear()
            lock.unlink(missing_ok=True)
            raise SystemExit(128 + signum)

        old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        self.say(f"{len(self.pending)} jobs, {self.workers} workers, budget {self.budget} MB, min free {self.min_free}%")
        try:
            while self.pending or self.running:
                self._poll()
                self._fill()
                if not self.running and self.pending and not self.stopping:
                    # nothing runs: only deferred jobs left (running elsewhere) or low free memory
                    pass
                time.sleep(self.poll)
            self.say(f"scheduler done: {self.counts}")
        finally:
            for s, h in old.items():
                signal.signal(s, h)
            lock.unlink(missing_ok=True)
        return self.counts
