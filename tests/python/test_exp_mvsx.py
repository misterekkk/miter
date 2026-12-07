"""MITER_EXP_CTR_OOB (audit CTR#4) and the MVS + noise-engine tokens of MITER_EXP_MVS (q=, minc=,
gate=snr). The switches are read once per process, so every case runs in a child process."""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest


def _run(code: str, env_extra: dict[str, str], *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MITER_EXP_")}
    env.update(env_extra)
    p = subprocess.run(
        [sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, timeout=600
    )
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


# Pure-noise binary target, one categorical of 2-row levels (the audit's leak-maximal case), K1
# neutralised so only CTR splits can use the column. Prints the internal train loss per bagging
# fraction and a hash of the model.
LEAK = textwrap.dedent(
    r"""
    import json, sys, numpy as np, pandas as pd, miter
    seed = int(sys.argv[1])
    n = 4000
    rng = np.random.default_rng(seed)
    lev = np.repeat(np.arange(n // 2), 2); rng.shuffle(lev); y = rng.integers(0, 2, n)
    X = pd.DataFrame({"c": pd.Categorical(lev.astype(str)), "x": rng.normal(size=n)})
    out = {}
    for bf in (1.0, 0.3):
        m = miter.MiterClassifier(n_estimators=60, early_stopping_rounds=None,
                                  record_train_loss=True, n_jobs=1, random_state=seed,
                                  max_categories=1, bagging_fraction=bf).fit(X, y)
        out[str(bf)] = {"loss": m.train_loss_[-1],
                        "p1": m.predict_proba(X, num_iteration=1)[:, 1].tolist()[:50],
                        "p": float(m.predict_proba(X)[:, 1].sum())}
    print(json.dumps(out))
    """
)


def test_ctr_oob_no_effect_without_bagging_and_same_first_tree() -> None:
    off = json.loads(_run(LEAK, {}, "0"))
    on = json.loads(_run(LEAK, {"MITER_EXP_CTR_OOB": "1"}, "0"))
    # No out-of-bag rows: bit-identical.
    assert off["1.0"] == on["1.0"]
    # Under bagging the first tree is grown on the same bag (only the OOB rows' scores move).
    assert off["0.3"]["p1"] == on["0.3"]["p1"]
    assert off["0.3"]["loss"] != on["0.3"]["loss"]


LEAK1 = textwrap.dedent(
    r"""
    import json, numpy as np, pandas as pd, miter
    out = []
    for seed in range(8):
        n = 4000
        rng = np.random.default_rng(seed)
        lev = np.repeat(np.arange(n // 2), 2); rng.shuffle(lev); y = rng.integers(0, 2, n)
        X = pd.DataFrame({"c": pd.Categorical(lev.astype(str))})
        m = miter.MiterClassifier(n_estimators=1, early_stopping_rounds=None, record_train_loss=True,
                                  n_jobs=1, random_state=seed, max_categories=1, max_depth=2,
                                  bagging_fraction=0.1, learning_rate=1.0).fit(X, y)
        out.append(m.train_loss_[-1])
    print(json.dumps(out))
    """
)


def test_ctr_oob_removes_label_leak() -> None:
    # Pure noise, 2-row levels, one CTR tree on a 10% bag. With the full-data tables each
    # out-of-bag row's side of the CTR split is decided by its own label, so the internal train
    # loss swings far from log 2 (either way, with the sign of the leaf values); routed through the
    # ordered CTR bins it stays at the noise level (8 seeds: within 0.004 of log 2, off: up to 0.05).
    ln2 = float(np.log(2.0))
    off = json.loads(_run(LEAK1, {}))
    on = json.loads(_run(LEAK1, {"MITER_EXP_CTR_OOB": "1"}))
    assert max(abs(v - ln2) for v in on) < 0.01, on
    assert max(abs(v - ln2) for v in off) > 0.02, off


def test_ctr_oob_bad_value_raises() -> None:
    code = (
        "import numpy as np, pandas as pd, miter\n"
        "r = np.random.default_rng(0)\n"
        "X = pd.DataFrame({'c': pd.Categorical(r.integers(0, 30, 300).astype(str))})\n"
        "miter.MiterClassifier(n_estimators=2, bagging_fraction=0.5).fit(X, r.integers(0, 2, 300))\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MITER_EXP_")}
    env["MITER_EXP_CTR_OOB"] = "yes"
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert p.returncode != 0
    assert "MITER_EXP_CTR_OOB" in p.stderr


# Deterministic (1 == 4 threads), save/load exact, routing self-check clean.
DET = textwrap.dedent(
    r"""
    import hashlib, os, sys, tempfile, json
    import numpy as np, pandas as pd, miter
    r = np.random.default_rng(5)
    n = 30000
    X = pd.DataFrame(r.normal(size=(n, 5)), columns=[f"x{i}" for i in range(5)])
    X["c0"] = pd.Categorical(r.integers(0, 40, n).astype(str))
    z = X.x0 + X.x1 * X.x2 + (X.c0.cat.codes % 5) * 0.4 + r.normal(size=n)
    cases = [
        (miter.MiterClassifier, (z > 0).astype(int), {}),
        (miter.MiterRegressor, z.to_numpy(), {}),
        (miter.MiterClassifier, np.digitize(z, [-1, 0, 1, 2]), {"multiclass_trees": "shared"}),
        (miter.MiterClassifier, np.digitize(z, [-1, 1]), {"multiclass_trees": "per_class"}),
    ]
    out = []
    for E, y, kw in cases:
        preds = []
        for nj in (1, 4):
            m = E(n_jobs=nj, n_estimators=30, random_state=2, early_stopping_rounds=None, **kw)
            m.fit(X, y)
            preds.append(m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X))
        assert np.array_equal(preds[0], preds[1]), "1 vs 4 threads"
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "m.json")
            m.save_model(f)
            m2 = type(m).load_model(f)
            p2 = m2.predict_proba(X) if hasattr(m2, "predict_proba") else m2.predict(X)
        assert np.array_equal(preds[1], p2), "save/load"
        out.append(hashlib.sha256(np.ascontiguousarray(preds[1]).tobytes()).hexdigest()[:16])
    print(json.dumps(out))
    """
)

FULL = {
    "MITER_EXP_UGAIN": "pq",
    "MITER_EXP_A2": "1",
    "MITER_EXP_MAXT": "kappa=1,h3=replace",
    "MITER_EXP_B2": "sf",
    "MITER_EXP_EBCAT": "full",
    "MITER_EXP_PSEL": "1",
}


@pytest.mark.parametrize(
    "spec",
    ["rate=0.3", "rate=0.3,q=naive", "rate=0.3,minc=raw", "rate=0.2,gate=snr", "rate=0.2,leaf=samp"],
)
def test_mvs_full_engine_deterministic(spec: str) -> None:
    env = dict(FULL)
    env["MITER_EXP_MVS"] = spec
    env["MITER_EXP_MVS_CHECK"] = "1"
    out = _run(DET, env)
    assert len(json.loads(out.strip().splitlines()[-1])) == 4


def test_mvs_tokens_change_the_model() -> None:
    # Each token acts: q=naive and gate=snr each give another model than the default.
    def run(spec: str) -> list[str]:
        env = dict(FULL)
        env["MITER_EXP_MVS"] = spec
        return list(json.loads(_run(DET, env).strip().splitlines()[-1]))

    base = run("rate=0.3")
    for spec in ("rate=0.3,q=naive", "rate=0.3,gate=snr"):
        assert run(spec) != base, spec


def test_mvs_minc_scales_min_data_in_leaf() -> None:
    # min_data_in_leaf=40 on a 30% sample: minc=rate compares sample counts with 12, minc=raw with
    # 40 (the port's behaviour, which leaves small data with splitless trees).
    code = textwrap.dedent(
        r"""
        import json, numpy as np, miter
        r = np.random.default_rng(1)
        X = r.normal(size=(3000, 4)); y = X[:, 0] + r.normal(size=3000)
        m = miter.MiterRegressor(n_estimators=10, random_state=0, early_stopping_rounds=None,
                                 n_jobs=1, min_data_in_leaf=40, max_depth=6).fit(X, y)
        print(repr(float(m.predict(X).sum())))
        """
    )
    raw = _run(code, {"MITER_EXP_MVS": "rate=0.3,minc=raw"})
    rate = _run(code, {"MITER_EXP_MVS": "rate=0.3"})
    assert raw != rate


def test_mvs_leaf_all_applies_a2() -> None:
    # leaf=all (the default) recomputes the leaves on every row; MITER_EXP_A2's shrink must apply.
    code = textwrap.dedent(
        r"""
        import numpy as np, miter
        r = np.random.default_rng(1)
        X = r.normal(size=(20000, 4)); y = X[:, 0] + r.normal(size=20000) * 3
        m = miter.MiterRegressor(n_estimators=10, random_state=0, early_stopping_rounds=None,
                                 n_jobs=1).fit(X, y)
        print(repr(float(m.predict(X).sum())))
        """
    )
    on = _run(code, {"MITER_EXP_MVS": "rate=0.3", "MITER_EXP_A2": "1"})
    off = _run(code, {"MITER_EXP_MVS": "rate=0.3"})
    assert on != off


@pytest.mark.parametrize(
    "spec", ["q=x", "minc=1", "gate=yes", "snr=0", "rmax=2", "mc=max", "mcsn=norm"]
)
def test_mvs_bad_new_tokens_raise(spec: str) -> None:
    code = (
        "import numpy as np, miter\n"
        "X = np.random.default_rng(0).normal(size=(200, 3))\n"
        "miter.MiterRegressor(n_estimators=2).fit(X, X[:, 0])\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("MITER_EXP_")}
    env["MITER_EXP_MVS"] = "rate=0.3," + spec
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert p.returncode != 0
    assert "MITER_EXP_MVS" in p.stderr


# Multiclass (shared, K = 4) and binary fits printing a hash of the predictions.
MC = textwrap.dedent(
    r"""
    import hashlib, json, numpy as np, miter
    r = np.random.default_rng(2)
    X = r.normal(size=(6000, 5)); z = X[:, 0] + X[:, 1] * X[:, 2]
    out = {}
    for name, y in (("multi", np.digitize(z, [-1, 0, 1])), ("bin", (z > 0).astype(int))):
        m = miter.MiterClassifier(n_estimators=15, random_state=0, early_stopping_rounds=None,
                                  n_jobs=1).fit(X, y)
        out[name] = hashlib.sha256(m.predict_proba(X).tobytes()).hexdigest()
    print(json.dumps(out))
    """
)


def test_mvs_mc_tokens() -> None:
    # mc=off: multiclass fits are the base's, binary fits sample as without the token; mc=sketch
    # and mcsn=sketch change only shared multiclass rounds.
    def run(spec: str | None) -> dict[str, str]:
        env = {} if spec is None else {"MITER_EXP_MVS": spec}
        return dict(json.loads(_run(MC, env).strip().splitlines()[-1]))

    off = run(None)
    plain = run("rate=0.3")
    mc_off = run("rate=0.3,mc=off")
    assert mc_off["multi"] == off["multi"] and plain["multi"] != off["multi"]
    assert mc_off["bin"] == plain["bin"] != off["bin"]
    sk = run("rate=0.3,mc=sketch")
    assert sk["multi"] != plain["multi"] and sk["bin"] == plain["bin"]
    g1 = run("rate=0.2,gate=snr")
    g1s = run("rate=0.2,gate=snr,mcsn=sketch")
    assert g1s["bin"] == g1["bin"]
