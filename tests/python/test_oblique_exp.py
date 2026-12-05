"""Research switches of task DP Block B: MITER_EXP_OBL_GUARD / _CONT / _TREEFEAT / _HONEST (C++)
and MITER_EXP_OBL_RIDGEGATE with the combination signal (Python). All off when unset."""

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor

SWITCHES = [
    ("MITER_EXP_OBL_GUARD", "deb"),
    ("MITER_EXP_OBL_CONT", "100"),
    ("MITER_EXP_OBL_TREEFEAT", "1"),
    ("MITER_EXP_OBL_HONEST", "1"),
]


def _data(task, n=1500, p=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    X[:, 5] = rng.integers(0, 24, size=n)  # discrete numeric
    s = X[:, 0] + X[:, 1] - 0.5 * X[:, 2] * X[:, 3] + 0.05 * X[:, 5]
    if task == "reg":
        return X, s + 0.3 * rng.normal(size=n)
    if task == "bin":
        return X, (s + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, np.digitize(s + 0.5 * rng.normal(size=n), [-1.0, 0.0, 1.0])


def _model(task, **kw):
    kw = dict(n_estimators=30, random_state=3, **kw)
    return MiterRegressor(**kw) if task == "reg" else MiterClassifier(**kw)


def _pred(m, X):
    return m.predict(X) if isinstance(m, MiterRegressor) else m.predict_proba(X)


@pytest.mark.parametrize(("name", "value"), SWITCHES)
@pytest.mark.parametrize("task", ["reg", "bin", "mc"])
def test_switch_deterministic_and_round_trips(monkeypatch, tmp_path, name, value, task):
    X, y = _data(task)
    base = _pred(_model(task, n_jobs=1).fit(X, y), X)
    monkeypatch.setenv(name, value)
    m1 = _model(task, n_jobs=1).fit(X, y)
    m4 = _model(task, n_jobs=4).fit(X, y)
    p1 = _pred(m1, X)
    assert np.array_equal(p1, _pred(m4, X))
    path = tmp_path / "m.json"
    m1.save_model(str(path))
    loaded = type(m1).load_model(str(path))
    assert np.array_equal(p1, _pred(loaded, X))
    # The switch changes the model on this data.
    assert not np.array_equal(p1, base)


def test_switches_off_when_zero(monkeypatch):
    X, y = _data("reg")
    base = _pred(_model("reg").fit(X, y), X)
    for name, _ in SWITCHES:
        monkeypatch.setenv(name, "0")
    assert np.array_equal(base, _pred(_model("reg").fit(X, y), X))


def test_malformed_switch_raises(monkeypatch):
    X, y = _data("reg", n=200)
    monkeypatch.setenv("MITER_EXP_OBL_GUARD", "penalty")
    with pytest.raises(ValueError):
        _model("reg").fit(X, y)


def test_combination_signal_separates_linear_from_axis_signal():
    pytest.importorskip("sklearn")
    from miter._exp_cs import combination_signal

    rng = np.random.default_rng(1)
    X = rng.normal(size=(3000, 4))
    lin = combination_signal(X, X[:, 0] + X[:, 1] + 0.1 * rng.normal(size=3000), "regression")
    step = combination_signal(X, (X[:, 0] > 0).astype(float) + 0.1 * rng.normal(size=3000), "regression")
    assert lin["n_cont"] == 4
    assert lin["CS0"] > 0.1
    assert step["CS0"] < 0.0
    assert np.isfinite(lin["CS50"]) and np.isfinite(step["CS50"])
    # Multiclass and binary run; fewer than 2 continuous features -> NaN.
    yb = (X[:, 0] + X[:, 1] > 0).astype(float)
    assert np.isfinite(combination_signal(X, yb, "binary")["CS50"])
    ym = np.digitize(X[:, 0] + X[:, 1], [-1.0, 1.0]).astype(float)
    assert np.isfinite(combination_signal(X, ym, "multiclass")["CS50"])
    Xd = np.column_stack([X[:, 0], rng.integers(0, 5, size=3000)])
    assert np.isnan(combination_signal(Xd, yb, "binary")["CS50"])


def test_ridge_gate(monkeypatch):
    pytest.importorskip("sklearn")
    X, y = _data("reg")
    base = _model("reg").fit(X, y)
    axis = _model("reg", m_mult=0).fit(X, y)
    monkeypatch.setenv("MITER_EXP_OBL_RIDGEGATE", "-inf")
    never = _model("reg").fit(X, y)
    assert np.array_equal(_pred(base, X), _pred(never, X))
    assert np.isfinite(never.exp_cs_["CS50"])
    monkeypatch.setenv("MITER_EXP_OBL_RIDGEGATE", "inf")
    gated = _model("reg").fit(X, y)
    assert np.array_equal(_pred(axis, X), _pred(gated, X))
    monkeypatch.setenv("MITER_EXP_OBL_RIDGEGATE", "abc")
    with pytest.raises(ValueError):
        _model("reg").fit(X, y)
