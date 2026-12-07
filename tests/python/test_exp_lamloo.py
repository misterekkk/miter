"""MITER_EXP_LAMLOO (research switch): each symmetric tree's leaf lambda chosen by leave-one-out ("loo") or on the
half of the rows the split search did not see ("honest")."""

import miter
import numpy as np
import pytest


@pytest.fixture
def env(monkeypatch):
    for k in ("MITER_EXP_LAMLOO", "MITER_EXP_LAMLOO_LOG"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _data(kind, seed=0, n=500):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 5))
    z = X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + r.normal(size=n)
    if kind == "bin":
        return X, (z > 0.8).astype(int)
    if kind == "mc":
        return X, np.digitize(z, [-1.0, 0.0, 1.0])
    return X, z


def _fit(kind, **kw):
    X, y = _data(kind)
    cls = miter.MiterRegressor if kind == "reg" else miter.MiterClassifier
    m = cls(n_estimators=40, learning_rate=0.1, max_depth=4, random_state=1, n_jobs=1, early_stopping_rounds=None, **kw).fit(X[:400], y[:400])
    return m.predict(X[400:]) if kind == "reg" else m.predict_proba(X[400:])


@pytest.mark.parametrize("kind", ["bin", "mc", "reg"])
def test_off_is_identical_and_on_changes(env, kind):
    base = _fit(kind)
    env.setenv("MITER_EXP_LAMLOO", "0")
    np.testing.assert_array_equal(_fit(kind), base)
    for mode in ("loo", "honest", "loo,gain=fixed", "honest,gain=fixed"):
        env.setenv("MITER_EXP_LAMLOO", mode)
        p = _fit(kind)
        assert np.all(np.isfinite(p))
        assert not np.array_equal(p, base), mode


def test_shared_multiclass_changes(env):
    base = _fit("mc", multiclass_trees="shared")
    env.setenv("MITER_EXP_LAMLOO", "honest")
    p = _fit("mc", multiclass_trees="shared")
    assert np.all(np.isfinite(p)) and not np.array_equal(p, base)


def test_log_one_line_per_tree_and_class(env, tmp_path):
    log = tmp_path / "lam.log"
    env.setenv("MITER_EXP_LAMLOO", "loo")
    env.setenv("MITER_EXP_LAMLOO_LOG", str(log))
    _fit("mc", multiclass_trees="per_class", lambda_l2=1.0)
    lines = log.read_text().splitlines()
    assert lines[0].startswith("fit mode=1 gain_lag=1 K=4")
    body = [ln.split() for ln in lines[1:]]
    assert len(body) == 40 * 4
    assert {int(b[1]) for b in body} == {0, 1, 2, 3}
    # gain=lag: each class's tree t searches with that class's last finite choice (tree 0: lambda_l2 = 1).
    assert all(float(b[2]) == 1.0 for b in body if b[0] == "0")


@pytest.mark.parametrize("bad", ["1", "yes", "loo,gain=x", "loo,"])
def test_bad_values_raise(env, bad):
    env.setenv("MITER_EXP_LAMLOO", bad)
    with pytest.raises(Exception, match="MITER_EXP_LAMLOO"):
        _fit("bin")


def test_leafwise_warns(env):
    env.setenv("MITER_EXP_LAMLOO", "loo")
    with pytest.warns(RuntimeWarning, match="MITER_EXP_LAMLOO"):
        _fit("bin", grow_policy="leafwise")
