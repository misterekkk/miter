"""Tests of the speed set S runner on tiny synthetic data (all four methods), the freeze and the summary.

    python -m pytest benchmarks/speed_set/tests -q
The real manifest check runs when MITER_SPEEDSET_DATA points at the frozen arrays.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import prep_data  # noqa: E402
import run_s  # noqa: E402
import summarize  # noqa: E402


def frame(kind, n=1200, seed=0):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({"a": r.normal(size=n), "b": r.normal(size=n), "c": r.choice(list("xyzw"), n),
                      "d": np.where(r.random(n) < 0.1, None, r.choice(list("pq"), n))})
    z = X.a + (X.c == "x") + 0.5 * X.b
    if kind == "reg":
        return X, (z + 0.1 * r.normal(size=n)).to_numpy()
    if kind == "bin":
        return X, (z + r.normal(size=n) > 0.5).astype(int).to_numpy()
    return X, np.digitize(z + 0.3 * r.normal(size=n), [-0.5, 0.8])


def freeze(tmp, kind):
    X, y = frame(kind)
    ent = prep_data.freeze_frame("syn", X, y, kind, tmp, n_test=200, cap=1000, sizes=[100, 500], row_group=100)
    (tmp / "manifest.json").write_text(json.dumps({"version": "T", "datasets": {"syn": ent}}))
    return ent


def have(m):
    try:
        importlib.import_module(m)
        return True
    except ImportError:
        return False


def test_freeze_nested_disjoint_val(tmp_path):
    ent = freeze(tmp_path, "bin")
    assert ent["sizes"] == [100, 500, 1000] and ent["n_pool"] == 1000
    pool = pd.read_parquet(tmp_path / "syn/pool.parquet")
    test = pd.read_parquet(tmp_path / "syn/test.parquet")
    assert not set(pool["__row_id"]) & set(test["__row_id"]) and len(test) == 200
    assert pool["__row_id"].is_unique
    assert pool["c"].dtype.name == "category" and not pool["c"].cat.ordered
    a, b = run_s.load(tmp_path, "syn", 100), run_s.load(tmp_path, "syn", 500)
    assert len(a[0]) == 90 and len(b[0]) == 450
    # frozen validation rows of the 100-row size are pool positions 9, 19, ...
    np.testing.assert_allclose(a[3], pool["__y"].to_numpy()[9:100:10])
    # nested: the first 90 training rows of the 500-row size are the 100-row size's training rows, up to the
    # validation positions (pos % 10 == 9) that interleave: compare the pool rows 0..99 minus validation
    keep = [i for i in range(100) if i % 10 != 9]
    np.testing.assert_allclose(b[0]["a"].to_numpy()[:90], pool["a"].to_numpy()[:100][keep])
    np.testing.assert_allclose(a[0]["a"].to_numpy(), pool["a"].to_numpy()[:100][keep])


def test_manifest_hashes(tmp_path):
    ent = freeze(tmp_path, "reg")
    for part in ("test", "pool"):
        assert prep_data.sha256(tmp_path / ent["files"][part]["path"]) == ent["files"][part]["sha256"]


@pytest.mark.parametrize("method,lib", [("miter", "miter"), ("lgb", "lightgbm"), ("cb", "catboost"), ("xgb", "xgboost")])
@pytest.mark.parametrize("kind", ["bin", "mc", "reg"])
def test_runner_all_methods(tmp_path, method, lib, kind):
    if not have(lib):
        pytest.skip(f"{lib} not installed")
    freeze(tmp_path, kind)
    out = tmp_path / "out"
    rec = run_s.run_one(type("A", (), dict(dataset="syn", size="500", method=method, threads=1, seed=0,
                                           data=str(tmp_path), out=str(out)))())
    f = out / f"syn_500_{method}_t1_s0.json"
    assert f.exists() and json.loads(f.read_text()) == json.loads(json.dumps(rec))
    assert rec["n_train"] == 450 and rec["n_val"] == 50 and rec["n_test"] == 200
    assert rec["fit_wall"] > 0 and rec["fit_cpu"] > 0 and rec["pred_wall"] > 0
    assert rec["trees"] >= 1 and np.isfinite(rec["err"]) and rec["rss_peak_mb"] > 0
    if kind == "bin":
        assert rec["err"] < 0.5  # better than chance
    if kind == "reg":
        assert rec["err"] < 1.0  # beats predicting the mean


def test_threads_env():
    run_s.set_threads(3)
    assert all(os.environ[k] == "3" for k in run_s.THREAD_ENV)


def test_summarize(tmp_path):
    rows = []
    for m, t in (("miter", 2.0), ("lgb", 1.0), ("cb", 4.0), ("xgb", 1.5)):
        for thr in (1, 4):
            for s in range(3):
                rows.append(dict(dataset="d", n_rows=10000, threads=thr, method=m, seed=s, fit_wall=t * (1 if thr == 1 else .5),
                                 pred_wall=0.1, err=0.3, trees=100, rss_peak_mb=100, load_avg=0.5, versions={m: "1"}))
    md = summarize.summarize(rows)
    assert "miter/lgb" in md and "| d | 10000 | 2.00 | 0.50 | 1.33 |" in md
    assert "| 10000 | 2.00 | 2.00 | 2.00 | 2.00 |" in md  # 1 -> 4 threads speed-up


@pytest.mark.skipif(not os.environ.get("MITER_SPEEDSET_DATA"), reason="frozen arrays not given")
def test_real_manifest():
    root = Path(os.environ["MITER_SPEEDSET_DATA"])
    man = json.loads((root / "manifest.json").read_text())
    assert len(man["datasets"]) >= 4 and {e["kind"] for e in man["datasets"].values()} >= {"bin", "mc", "reg"}
    for name, e in man["datasets"].items():
        assert e["n_test"] >= 50_000 and e["n_pool"] >= 200_000 and e["sizes"][-1] == e["n_pool"]
        for part in ("test", "pool"):
            assert prep_data.sha256(root / e["files"][part]["path"]) == e["files"][part]["sha256"], (name, part)
