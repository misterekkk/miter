"""MITER_EXP_MVS (experiment): row sampling must stay deterministic, reproducible after save/load,
and route the rows outside the sample as prediction does. The switch is read once per process, so
every case runs in a child process."""

import os
import subprocess
import sys
import textwrap

import pytest

CHILD = textwrap.dedent(
    r"""
    import os, sys, tempfile
    import numpy as np, pandas as pd, miter

    r = np.random.default_rng(3)
    n = 6000
    X = pd.DataFrame(r.normal(size=(n, 6)), columns=[f"x{i}" for i in range(6)])
    X.loc[r.random(n) < 0.05, "x2"] = np.nan
    z = X.x0 + X.x1 * X.x2.fillna(0) + r.normal(size=n)
    cat = sys.argv[1] == "cat"
    if cat:
        X["c0"] = pd.Categorical(r.integers(0, 30, n).astype(str))
        z = z + (X.c0.cat.codes % 4) * 0.5
    cases = [
        (miter.MiterClassifier, (z > 0).astype(int), {}),
        (miter.MiterRegressor, z.to_numpy(), {}),
        (miter.MiterClassifier, np.digitize(z, [-1, 0, 1, 2]), {"multiclass_trees": "shared"}),
        (miter.MiterClassifier, np.digitize(z, [-1, 1]), {"multiclass_trees": "per_class"}),
    ]
    w = r.uniform(0.5, 2.0, n)
    for E, y, kw in cases:
        preds = []
        for nj in (1, 4):
            m = E(
                n_jobs=nj,
                n_estimators=25,
                random_state=1,
                early_stopping_rounds=None,
                record_train_loss=True,
                **kw,
            )
            m.fit(X, y, sample_weight=w)
            p = m.predict_proba(X) if hasattr(m, "predict_proba") else m.predict(X)
            preds.append(p)
        assert np.array_equal(preds[0], preds[1]), "1 vs 4 threads"
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "m.json")
            m.save_model(f)
            m2 = type(m).load_model(f)
            p2 = m2.predict_proba(X) if hasattr(m2, "predict_proba") else m2.predict(X)
        assert np.array_equal(preds[1], p2), "save/load"
        if not cat:
            # The last round's training loss (from the scores of every row, sampled or not)
            # equals the loss of predict() on the training rows.
            if E is miter.MiterRegressor:
                loss = np.average((preds[1] - y) ** 2, weights=w)
            else:
                P = np.clip(preds[1], 1e-300, 1.0)
                loss = np.average(-np.log(P[np.arange(n), y]), weights=w)
            assert abs(m.train_loss_[-1] - loss) <= 1e-9 * abs(loss), (m.train_loss_[-1], loss)
    print("OK")
    """
)


@pytest.mark.parametrize("data", ["num", "cat"])
@pytest.mark.parametrize(
    "spec", ["rate=0.3", "rate=0.3,rule=eff,thr=0.85", "rate=0.2,leaf=samp", "rate=0.3,rule=se,z=1"]
)
@pytest.mark.parametrize("compact", ["0", "1"])
def test_mvs_deterministic_and_routed(spec: str, data: str, compact: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MITER_EXP_")}
    env["MITER_EXP_MVS"] = spec
    env["MITER_EXP_MVS_CHECK"] = "1"
    env["MITER_EXP_COMPACT_TREES"] = compact
    p = subprocess.run(
        [sys.executable, "-c", CHILD, data], env=env, capture_output=True, text=True, timeout=600
    )
    assert p.returncode == 0, p.stderr[-3000:]
    assert "MVS check:" not in p.stderr, p.stderr[-3000:]
    assert p.stdout.strip().endswith("OK")


@pytest.mark.parametrize("data", ["num", "cat"])
@pytest.mark.parametrize("qhist", ["bits=6", "bits=4,renew=0"])
def test_mvs_with_quantized_histograms(qhist: str, data: str) -> None:
    # MITER_EXP_QHIST on the weighted sample: deterministic, save/load exact, routing as predict.
    env = {k: v for k, v in os.environ.items() if not k.startswith("MITER_EXP_")}
    env["MITER_EXP_MVS"] = "rate=0.3,rule=eff,thr=0.85"
    env["MITER_EXP_MVS_CHECK"] = "1"
    env["MITER_EXP_QHIST"] = qhist
    p = subprocess.run(
        [sys.executable, "-c", CHILD, data], env=env, capture_output=True, text=True, timeout=600
    )
    assert p.returncode == 0, p.stderr[-3000:]
    assert "MVS check:" not in p.stderr, p.stderr[-3000:]
    assert p.stdout.strip().endswith("OK")


def test_mvs_bad_spec_raises() -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MITER_EXP_")}
    env["MITER_EXP_MVS"] = "rate=2"
    code = (
        "import numpy as np, miter\n"
        "X = np.random.default_rng(0).normal(size=(200, 3))\n"
        "miter.MiterRegressor(n_estimators=2).fit(X, X[:, 0])\n"
    )
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert p.returncode != 0
    assert "MITER_EXP_MVS" in p.stderr
