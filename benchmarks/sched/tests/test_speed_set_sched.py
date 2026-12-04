"""Speed-set adapter and the timing pre-flight (no benchmark runs; fake probes).

    python -m pytest benchmarks/sched/tests/test_speed_set_sched.py -q
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import preflight  # noqa: E402
from adapters import ADAPTERS  # noqa: E402

from core import Job, Scheduler  # noqa: E402

PLAN = [{"threads": 4, "sizes": [10000, 50000, 200000], "seeds": 3}, {"threads": 4, "sizes": ["full"], "seeds": 1},
        {"threads": 1, "sizes": [10000, 50000, 200000], "seeds": 3}]


def spec(tmp, **kw):
    ent = {"kind": "bin", "n_pool": 300000, "sizes": [10000, 50000, 200000, 300000]}
    (tmp / "manifest.json").write_text(json.dumps({"datasets": {"a": ent, "b": ent}}))
    return dict(adapter="speed_set", name="S", python="py", repo="/r", data=str(tmp), out=str(tmp / "out"),
                methods=["miter", "lgb", "cb", "xgb"], plan=PLAN, cap_mb=4000, cap_mb_by_size={"full": 9000}, **kw)


def test_job_count_order_caps(tmp_path):
    jobs = ADAPTERS["speed_set"](spec(tmp_path))
    assert len(jobs) == 2 * 4 * (3 * 3 + 1 + 3 * 3)  # datasets x methods x (4thr small + 4thr full + 1thr small)
    assert len({j.id for j in jobs}) == len(jobs) and all(j.rclass == "timing" for j in jobs)
    from core import sort_key
    order = sorted(jobs, key=sort_key)
    sizes = [300000 if j.cmd[j.cmd.index("--size") + 1] == "full" else int(j.cmd[j.cmd.index("--size") + 1]) for j in order]
    assert sizes == sorted(sizes)  # smallest size first, "full" (300000) last
    full = [j for j in jobs if j.cmd[j.cmd.index("--size") + 1] == "full"]
    assert full and all(j.mem_mb == 9000 for j in full) and all(j.mem_mb == 4000 for j in jobs if j not in full)
    assert all("--threads" in j.cmd and j.done[0].endswith(".json") for j in jobs)


def test_done_marker_makes_job_skip(tmp_path):
    s = spec(tmp_path)
    jobs = ADAPTERS["speed_set"](s)
    (tmp_path / "out").mkdir()
    Path(jobs[0].done[0]).write_text("{}")
    assert jobs[0].is_done() and not jobs[1].is_done()


def test_preflight_logic():
    busy = ["123 /x/python /s/q/pool.py run", "9 /bin/zsh"]
    assert "pool.py" in preflight.check({}, ps_fn=lambda: busy, idle_fn=lambda: 99, me=1)
    assert preflight.check({}, ps_fn=lambda: ["9 /bin/zsh"], idle_fn=lambda: 99, me=1) is None
    assert "busy" in preflight.check({}, ps_fn=lambda: [], idle_fn=lambda: 20, me=1)
    assert preflight.check({"enabled": False}, ps_fn=lambda: busy, idle_fn=lambda: 0) is None
    assert preflight.check({}, ps_fn=lambda: ["1 python bsched.py run x"], idle_fn=lambda: 99, me=1) is None  # own scheduler


def test_scheduler_waits_then_starts_timing_job(tmp_path):
    marker = tmp_path / "ok"
    j = Job(id="t/a", run="t", cmd=[sys.executable, "-c", f"open(r'{marker}','w').write('x')"], done=[str(marker)],
            rclass="timing", match="pf-test-a")
    replies = iter(["busy", "busy", None])
    seen, say = [], lambda m: seen.append(m)
    t0 = time.time()
    Scheduler([j], tmp_path / "st", workers=1, poll_s=0.05, free_fn=lambda: 100, ps_fn=lambda: [], say=say,
              preflight_fn=lambda: next(replies, None)).run()
    assert marker.exists() and any("WAIT pre-flight" in m for m in seen) and sum("WAIT" in m for m in seen) == 1
    assert time.time() - t0 < 10
