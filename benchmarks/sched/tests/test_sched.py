"""Unit tests with tiny dummy jobs (sleep, allocate above the cap, fail, succeed). No benchmark runs.

    python -m pytest benchmarks/sched/tests -q
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from adapters import ADAPTERS  # noqa: E402
from bsched import build, classify, eta, events, load  # noqa: E402

from core import Job, Scheduler  # noqa: E402

PY = sys.executable


def mk(tmp, name, code, **kw):
    kw.setdefault("done", [str(tmp / f"{name}.ok")])
    kw.setdefault("fail_marker", str(tmp / f"{name}.failmem"))
    kw.setdefault("match", f"dummy-{name}-{os.getpid()}")
    body = f"{code}\nopen(r'{tmp / (name + '.ok')}', 'w').write('x')" if kw.pop("touch", True) else code
    return Job(id=f"t/{name}", run="t", cmd=[PY, "-c", body], mem_mb=kw.pop("mem_mb", 500), **kw)


def sched(tmp, jobs, **kw):
    kw.setdefault("workers", 3)
    kw.setdefault("poll_s", 0.05)
    kw.setdefault("free_fn", lambda: 100)
    kw.setdefault("ps_fn", lambda: [])
    kw.setdefault("say", lambda m: None)
    kw.setdefault("grace_s", 1.0)
    return Scheduler(jobs, tmp / "state", **kw)


def test_success_and_restart(tmp_path):
    j = mk(tmp_path, "a", "import time; time.sleep(0.1)")
    c = sched(tmp_path, [j]).run()
    assert c["DONE"] == 1
    ev = events(tmp_path / "state")
    assert ev[0]["status"] == "DONE" and ev[0]["wall"] >= 0.1 and ev[0]["peak_mb"] >= 0
    # restart: done job is skipped, nothing runs
    c2 = sched(tmp_path, [mk(tmp_path, "a", "raise SystemExit(3)")]).run()
    assert c2["DONE"] == 0 and c2["FAIL"] == 0


def test_failure_retried_next_time(tmp_path):
    c = sched(tmp_path, [mk(tmp_path, "f", "raise SystemExit(3)")]).run()
    assert c["FAIL"] == 1 and not (tmp_path / "f.failmem").exists()
    c = sched(tmp_path, [mk(tmp_path, "f", "pass")]).run()  # runs again, now succeeds
    assert c["DONE"] == 1


def test_rc0_without_done_files_is_fail(tmp_path):
    c = sched(tmp_path, [mk(tmp_path, "n", "pass", touch=False)]).run()
    assert c["FAIL"] == 1


ALLOC = "import time; b = b'x' * (400 * 1024 * 1024); time.sleep(30)"


def test_memory_cap_kills_and_marks(tmp_path):
    j = mk(tmp_path, "m", ALLOC, mem_mb=150)
    t0 = time.time()
    c = sched(tmp_path, [j]).run()
    assert c["FAIL_MEM"] == 1 and time.time() - t0 < 20
    assert (tmp_path / "m.failmem").read_text().startswith("killed at")
    assert sched(tmp_path, [mk(tmp_path, "m", ALLOC, mem_mb=150)]).run()["FAIL_MEM"] == 0  # skipped now


def test_cap_counts_the_whole_process_group(tmp_path):
    code = f"import subprocess, sys, time; subprocess.run([sys.executable, '-c', {ALLOC!r}])"
    c = sched(tmp_path, [mk(tmp_path, "g", code, mem_mb=150)]).run()
    assert c["FAIL_MEM"] == 1
    # no orphan of the dummy is left
    time.sleep(0.5)
    ps = subprocess.run(["ps", "-Ao", "command="], capture_output=True, text=True).stdout
    assert str(tmp_path) not in ps


def test_longest_first_with_one_worker(tmp_path):
    jobs = [mk(tmp_path, n, "pass", expected_s=e) for n, e in [("short", 1), ("long", 100), ("mid", 10)]]
    sched(tmp_path, jobs, workers=1).run()
    assert [e["id"] for e in events(tmp_path / "state")] == ["t/long", "t/mid", "t/short"]
    jobs = [mk(tmp_path, n, "pass", expected_s=e, priority=p) for n, e, p in [("x", 100, 0), ("y", 1, 5)]]
    # priority beats duration (new ids: use fresh dirs)
    d = tmp_path / "p"
    d.mkdir()
    jobs = [mk(d, n, "pass", expected_s=e, priority=p) for n, e, p in [("x", 100, 0), ("y", 1, 5)]]
    sched(d, jobs, workers=1).run()
    assert [e["id"] for e in events(d / "state")] == ["t/y", "t/x"]


def overlap(ev_files):
    iv = sorted((float(a.read_text()), float(b.read_text())) for a, b in ev_files)
    return any(iv[i][1] > iv[i + 1][0] for i in range(len(iv) - 1))


def stamped(tmp, name, secs, **kw):
    code = (f"import time; open(r'{tmp / (name + '.t0')}', 'w').write(str(time.time())); time.sleep({secs}); "
            f"open(r'{tmp / (name + '.t1')}', 'w').write(str(time.time()))")
    return mk(tmp, name, code, **kw)


def test_workers_run_in_parallel(tmp_path):
    jobs = [stamped(tmp_path, f"p{i}", 0.6) for i in range(3)]
    sched(tmp_path, jobs, workers=3).run()
    assert overlap([(tmp_path / f"p{i}.t0", tmp_path / f"p{i}.t1") for i in range(3)])


def test_timing_job_runs_alone(tmp_path):
    jobs = [stamped(tmp_path, f"o{i}", 0.4) for i in range(3)]
    jobs.append(stamped(tmp_path, "T", 0.6, rclass="timing", priority=0, expected_s=1))
    for j in jobs[:3]:
        j.expected_s = 100
    sched(tmp_path, jobs, workers=4).run()
    t0, t1 = float((tmp_path / "T.t0").read_text()), float((tmp_path / "T.t1").read_text())
    for i in range(3):
        a, b = float((tmp_path / f"o{i}.t0").read_text()), float((tmp_path / f"o{i}.t1").read_text())
        assert b <= t0 + 1e-3 or a >= t1 - 1e-3, "a job overlapped the timing job"


def test_timing_head_of_queue_drains_the_pool(tmp_path):
    # the timing job has the highest priority: it must start as soon as the running ones end, and the
    # later jobs must not start before it ends
    d = tmp_path
    jobs = [stamped(d, "first", 0.5, priority=9), stamped(d, "T", 0.4, rclass="timing", priority=5),
            stamped(d, "late1", 0.1), stamped(d, "late2", 0.1)]
    sched(d, jobs, workers=3).run()
    t0, t1 = float((d / "T.t0").read_text()), float((d / "T.t1").read_text())
    assert t0 >= float((d / "first.t1").read_text()) - 1e-3
    for n in ("late1", "late2"):
        assert float((d / f"{n}.t0").read_text()) >= t1 - 1e-3


def test_budget_limits_concurrency(tmp_path):
    jobs = [stamped(tmp_path, f"b{i}", 0.4, mem_mb=400) for i in range(3)]
    sched(tmp_path, jobs, workers=3, mem_budget_mb=900).run()  # two fit, three do not
    iv = sorted((float((tmp_path / f"b{i}.t0").read_text()), float((tmp_path / f"b{i}.t1").read_text())) for i in range(3))
    assert iv[2][0] >= iv[0][1] - 1e-3  # the third starts after the first ended


def test_class_limit(tmp_path):
    jobs = [stamped(tmp_path, f"c{i}", 0.4, rclass="ag") for i in range(3)]
    sched(tmp_path, jobs, workers=3, class_limits={"ag": 1}).run()
    assert not overlap([(tmp_path / f"c{i}.t0", tmp_path / f"c{i}.t1") for i in range(3)])


def test_deferred_while_running_elsewhere(tmp_path):
    j = mk(tmp_path, "d", "pass")
    other = mk(tmp_path, "e", "pass")
    state = {"n": 0}

    def ps():
        state["n"] += 1
        return [f"python -W ignore x.py {j.match}"] if state["n"] < 8 else []

    c = sched(tmp_path, [j, other], ps_fn=ps).run()
    ev = [e["id"] for e in events(tmp_path / "state")]
    assert ev[0] == "t/e" and "t/d" in ev and c["DONE"] == 2  # e first, d only after the other copy ended


def test_free_memory_threshold(tmp_path):
    seen = {"n": 0}

    def free():
        seen["n"] += 1
        return 5 if seen["n"] < 6 else 80

    c = sched(tmp_path, [mk(tmp_path, "w", "pass")], free_fn=free, min_free_pct=30).run()
    assert c["DONE"] == 1 and seen["n"] >= 6


def test_sigterm_kills_children_and_restarts_clean(tmp_path):
    cfg = {"state_dir": str(tmp_path / "st"), "workers": 2, "min_free_pct": 0, "runs": [
        {"adapter": "commands", "name": "r", "jobs": [
            {"name": f"s{i}", "cmd": [PY, "-c", f"import time; time.sleep(60)  # marker-{os.getpid()}-{i}"],
             "done": [str(tmp_path / f"s{i}.ok")], "match": f"nonexistent-{i}"} for i in range(2)]}]}
    jf = tmp_path / "job.json"
    jf.write_text(json.dumps(cfg))
    p = subprocess.Popen([PY, str(HERE / "bsched.py"), "run", str(jf)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=20)
    time.sleep(0.5)
    ps = subprocess.run(["ps", "-Ao", "command="], capture_output=True, text=True).stdout
    assert f"marker-{os.getpid()}" not in ps
    assert not (tmp_path / "st" / "lock").exists()


# ---------------------------------------------------------------- adapters / job file

@pytest.fixture
def fake_dev(tmp_path):
    dev = tmp_path / "repo" / "benchmarks" / "miter_dev"
    dev.mkdir(parents=True)
    probs = [dict(pid=0, name="a", role="suite", n_src=1000, draws=2, entry={"row": {"k": 3}}),
             dict(pid=1, name="b", role="suite", n_src=100, draws=3, entry={}),
             dict(pid=2, name="c", role="pilot", n_src=100, draws=1, entry={})]
    (dev / "miter_dev_v1.json").write_text(json.dumps({"problems": probs}))
    return tmp_path


def test_miter_dev_adapter(fake_dev):
    raw = fake_dev / "raw"
    (raw / "suite" / "CB").mkdir(parents=True)
    (raw / "suite" / "CB" / "0_s0.csv").write_text("pid,secs\n0,500\n")
    (raw / "suite" / "CB" / "1.failmem").write_text("x")
    spec = dict(adapter="miter_dev", python="py", repo=str(fake_dev / "repo"), raw=str(raw), arms=["CB", "LGB", ["LGB", "pilot"]])
    jobs = ADAPTERS["miter_dev"](spec)
    assert [j.id.split("/", 1)[1] for j in jobs] == ["CB-suite/0-a", "CB-suite/1-b", "LGB-suite/0-a", "LGB-suite/1-b", "LGB-pilot/2-c"]
    cb0, cb1, lgb0 = jobs[0], jobs[1], jobs[2]
    assert cb0.cmd[-6:] == ["one", "CB", "--role", "suite", "--pid", "0"]
    assert len(cb0.done) == 2 and cb0.done[0].endswith("0_s0.csv") and not cb0.is_done()
    assert cb1.is_failed() and not lgb0.is_failed()
    assert cb0.expected_s == pytest.approx(2 * 500)             # own measurement (2 splits x 500 s)
    assert lgb0.expected_s == pytest.approx(2 * 500 / 8)        # scaled from the CB measurement
    cls = classify(jobs, ps_lines=["nice py -W ignore x/run_dev.py one LGB --role suite --pid 1"])
    assert [j.id for j in cls["miter_dev"]["running"]] == [jobs[3].id]


def test_other_adapters(tmp_path):
    ba = ADAPTERS["ba_tuned"](dict(adapter="ba_tuned", python="py", script="/x/run_ba.py", root=str(tmp_path / "r"), tasks=["t1", ["t2", 99]]))
    assert ba[1].expected_s == 99 and ba[0].env["MITER_BA_TUNED_ROOT"] == str(tmp_path / "r") and ba[0].write_done.endswith("t1.done")
    ta = ADAPTERS["tabarena_v13"](dict(adapter="tabarena_v13", python="py", script="/x/run_ta.py", exp_root=str(tmp_path), tasks=["t1"], skip=[]))
    assert ta[0].fail_marker.endswith("t1/.failmem_v13") and ta[0].rclass == "autogluon"
    ca = ADAPTERS["calib"](dict(adapter="calib", python="py", script="/x/calib.py", out=str(tmp_path), arms=["CAT", "GBM"], tasks=["t1"]))
    assert [j.cmd[-2:] for j in ca] == [["CAT", "t1"], ["GBM", "t1"]] and ca[0].done[0].endswith("CAT/t1.csv")
    cm = ADAPTERS["commands"](dict(adapter="commands", jobs=[{"name": "x", "cmd": "echo hi", "done": []}]))
    assert cm[0].cmd == ["bash", "-c", "echo hi"]


def test_jobfile_vars_and_eta(tmp_path):
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps({"state_dir": "${X}/st", "vars": {"X": str(tmp_path)}, "workers": 2, "runs": [
        {"adapter": "commands", "name": "r", "jobs": [{"name": "a", "cmd": ["true"], "expected_s": 100},
                                                      {"name": "b", "cmd": ["true"], "expected_s": 100}]}]}))
    cfg = load(jf)
    assert cfg["state_dir"] == f"{tmp_path}/st"
    jobs = build(cfg)
    cls = classify(jobs, ps_lines=[])
    assert eta(cls, [], 2) == 100
    ev = [dict(status="DONE", run="r", group="cmd", wall=40)]
    assert eta(cls, ev, 2) == 40
