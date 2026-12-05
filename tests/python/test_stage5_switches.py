"""Stage-5 research switches (off by default): MITER_EXP_FREQ, MITER_EXP_IDRULE, MITER_EXP_MINTREES,
MITER_EXP_ESAUC (notes: STAGE5_PREREG.md section 2)."""

from __future__ import annotations

import json
import pickle

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import _extract_mixed_predict_inputs
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------------------------------- helpers


def _evaluator(est, X: pd.DataFrame, n_iter: int = 0) -> np.ndarray:
    n, num, vocab, idx = _extract_mixed_predict_inputs(X, est._model, fitted_on_dataframe=True)
    return np.asarray(_core.predict_raw_mixed(est._model, n, num, vocab, idx, n_iter))


def _split_features(est) -> list[int]:
    """Every split feature of the model's trees (axis and oblique), from its JSON."""
    out: list[int] = []
    for tree in json.loads(_core.model_to_json(est._model))["trees"]:
        for node in tree.get("levels", tree.get("nodes", [])):
            if "feature" in node and node["kind"] == "axis":
                out.append(int(node["feature"]))
            out.extend(int(f) for f in node.get("features", []))
    return out


def _categorical_split_features(est) -> set[int]:
    out: set[int] = set()
    for tree in json.loads(_core.model_to_json(est._model))["trees"]:
        for node in tree.get("levels", tree.get("nodes", [])):
            if node["kind"] == "categorical":
                out.add(int(node["feature"]))
    return out


def _cat_data(n: int, seed: int, task: str = "binary") -> tuple[pd.DataFrame, np.ndarray]:
    """A numeric column, a 2-level categorical (no FREQ), a 30-level categorical whose signal is its
    frequency, and a categorical with missing values."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    common = rng.random(n) < 0.6
    lvl = np.where(common, rng.integers(0, 3, n), rng.integers(3, 30, n))
    f = np.array([f"v{v}" for v in lvl], dtype=object)
    two = np.array(["a", "b"], dtype=object)[rng.integers(0, 2, n)]
    m = np.array(["p", "q", "r", "s"], dtype=object)[rng.integers(0, 4, n)]
    m[rng.random(n) < 0.1] = None
    X = pd.DataFrame({"x": x, "two": pd.Categorical(two), "f": pd.Categorical(f), "m": pd.Categorical(m)})
    score = 0.7 * x + 1.2 * common + rng.normal(scale=0.7, size=n)
    if task == "regression":
        return X, score
    if task == "binary":
        return X, (score > np.median(score)).astype(int)
    return X, np.digitize(score, np.quantile(score, [0.33, 0.66]))


def _unseen(X: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = X.copy()
    for c in ("f", "m", "two"):
        v = X[c].astype(object).to_numpy().copy()
        v[rng.random(len(v)) < 0.1] = "never seen"
        v[rng.random(len(v)) < 0.05] = None
        X[c] = pd.Categorical(v)
    return X


def _est(task: str, grow: str = "symmetric", **kw):
    Est = miter.MiterRegressor if task == "regression" else miter.MiterClassifier
    params = dict(n_estimators=25, grow_policy=grow, random_state=5, n_jobs=1, early_stopping_rounds=None)
    params.update(kw)
    return Est(**params)


# ---------------------------------------------------------------------------------------------- FREQ


@pytest.fixture
def freq(monkeypatch):
    monkeypatch.setenv("MITER_EXP_FREQ", "1")


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("grow", ["symmetric", "leafwise"])
def test_freq_features_predict_like_the_evaluator(freq, task, grow):
    X, y = _cat_data(1200, 1, task)
    est = _est(task, grow).fit(X.iloc[:900], y[:900])
    # "two" has 2 values (no FREQ feature); "f" and "m" have >= 3.
    assert est._model.n_freq_features == 2
    assert est._model.n_features == 4
    Xt = _unseen(X.iloc[900:].reset_index(drop=True), 2)
    np.testing.assert_array_equal(est._predict_raw(Xt), _evaluator(est, Xt))
    np.testing.assert_array_equal(est._predict_raw(Xt.iloc[:7]), _evaluator(est, Xt.iloc[:7]))  # < 64 rows
    assert len(est.feature_importances_) == 4


def test_freq_features_are_used_and_saved(freq, tmp_path):
    X, y = _cat_data(1000, 3)
    est = _est("binary", n_estimators=40).fit(X, y)
    assert max(_split_features(est)) >= 4  # a FREQ feature (split features 4, 5) is used
    Xt = _unseen(X, 4)
    ref = est._predict_raw(Xt)
    path = tmp_path / "m.json"
    est.save_model(str(path))
    loaded = miter.MiterClassifier.load_model(str(path))
    assert loaded._model.n_freq_features == 2
    np.testing.assert_array_equal(loaded._predict_raw(Xt), ref)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est))._predict_raw(Xt), ref)
    assert _core.model_to_json(loaded._model) == _core.model_to_json(est._model)


def test_freq_threads_and_validation_rows(freq):
    X, y = _cat_data(3000, 6)
    fits = []
    for jobs in (1, 4):
        est = _est("binary", n_estimators=60, n_jobs=jobs, early_stopping_rounds=10)
        est.fit(X.iloc[:2000], y[:2000], eval_set=[(_unseen(X.iloc[2000:], 7), y[2000:])])
        fits.append(est)
    a, b = (json.loads(_core.model_to_json(e._model)) for e in fits)
    a["params"].pop("n_jobs")
    b["params"].pop("n_jobs")
    assert a == b
    assert fits[0].val_loss_ == fits[1].val_loss_
    assert a["freq_features"]


def test_freq_counts_training_rows_only(freq):
    """The counts come from the fit's training rows: an eval_set does not change the model's tables."""
    X, y = _cat_data(800, 8)
    a = _est("binary").fit(X.iloc[:600], y[:600])
    b = _est("binary").fit(X.iloc[:600], y[:600], eval_set=[(X.iloc[600:], y[600:])])
    ja = json.loads(_core.model_to_json(a._model))["freq_features"]
    jb = json.loads(_core.model_to_json(b._model))["freq_features"]
    assert ja == jb
    counts = X.iloc[:600]["f"].astype(object).value_counts()
    assert sorted(ja[1 if ja[0]["source"] != 2 else 0]["values"]) == sorted(float(c) for c in counts.to_numpy())


def test_freq_off_leaves_models_unchanged(monkeypatch):
    X, y = _cat_data(600, 9)
    monkeypatch.delenv("MITER_EXP_FREQ", raising=False)
    off = _est("binary").fit(X, y)
    monkeypatch.setenv("MITER_EXP_FREQ", "0")
    zero = _est("binary").fit(X, y)
    assert _core.model_to_json(off._model) == _core.model_to_json(zero._model)
    assert "freq_features" not in json.loads(_core.model_to_json(off._model))


@pytest.mark.parametrize("n", [150, 1000])
def test_freq_visibility(freq, n):
    """METHODOLOGY section 6.3 for FREQ: a categorical whose only signal is its frequency (many levels, each
    level's own rate equal to the frequency rule) is used through its FREQ feature."""
    rng = np.random.default_rng(n)
    n_all = n + 4000
    big = rng.random(n_all) < 0.5
    # frequent levels: 4 levels with ~12% of rows each; rare levels: hundreds, ~2 rows each
    lvl = np.where(big, rng.integers(0, 4, n_all), 4 + rng.integers(0, max(n_all // 4, 10), n_all))
    X = pd.DataFrame({"z": rng.normal(size=n_all), "c": pd.Categorical([f"k{v}" for v in lvl])})
    y = (big ^ (rng.random(n_all) < 0.15)).astype(int)
    est = _est("binary", n_estimators=60).fit(X.iloc[:n], y[:n])
    used = _split_features(est)
    assert 2 in used  # the FREQ feature of "c"
    assert est.feature_importances_[1] > 0


# -------------------------------------------------------------------------------------------- IDRULE


def _id_data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    ids = np.array([f"id{i}" for i in rng.permutation(n)], dtype=object)
    ids[: n // 20] = ids[n // 20 : n // 10]  # a few values twice: max count 2, distinct / rows > 0.9
    y = ((x + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    lo = np.array(["u", "v", "w"], dtype=object)[rng.integers(0, 3, n)]
    return pd.DataFrame({"x": x, "id": pd.Categorical(ids), "lo": pd.Categorical(lo)}), y


@pytest.mark.parametrize("grow", ["symmetric", "leafwise"])
def test_idrule_blocks_partition_splits_on_id_like(monkeypatch, grow):
    X, y = _id_data(400, 1)
    kw = dict(grow_policy=grow, n_estimators=40, max_ctr_complexity=0, min_data_per_group=1, min_data_in_leaf=1)
    monkeypatch.delenv("MITER_EXP_IDRULE", raising=False)
    off = _est("binary", **kw).fit(X, y)
    assert 1 in _categorical_split_features(off)  # without the rule, the ids get partition splits
    monkeypatch.setenv("MITER_EXP_IDRULE", "1")
    on = _est("binary", **kw).fit(X, y)
    assert 1 not in _categorical_split_features(on)


def test_idrule_keeps_ctr_and_freq(monkeypatch):
    X, y = _id_data(600, 2)
    monkeypatch.setenv("MITER_EXP_IDRULE", "1")
    monkeypatch.setenv("MITER_EXP_FREQ", "1")
    est = _est("binary", n_estimators=20).fit(X, y)
    assert est._model.n_freq_features == 2  # "id" and "lo"
    np.testing.assert_array_equal(est._predict_raw(_unseen_id(X)), _evaluator(est, _unseen_id(X)))


def _unseen_id(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    v = X["id"].astype(object).to_numpy().copy()
    v[::7] = "new id"
    X["id"] = pd.Categorical(v)
    return X


def test_idrule_leaves_other_categoricals(monkeypatch):
    """A categorical that is not id-like trains the same with and without the rule."""
    X, y = _cat_data(500, 10)
    monkeypatch.delenv("MITER_EXP_IDRULE", raising=False)
    off = _est("binary").fit(X, y)
    monkeypatch.setenv("MITER_EXP_IDRULE", "1")
    on = _est("binary").fit(X, y)
    assert _core.model_to_json(off._model) == _core.model_to_json(on._model)


# ---------------------------------------------------------------------------------- MINTREES / ESAUC


def _noise(n: int, seed: int, scale: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + 150, 5))
    y = ((X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(scale=scale, size=n + 150)) > 0).astype(int)
    return X[:n], y[:n], X[n:], y[n:]


def _stop(**kw):
    params = dict(n_estimators=400, learning_rate=0.1, early_stopping_rounds=10, n_jobs=1, random_state=1)
    params.update(kw)
    return miter.MiterClassifier(**params)


def test_mintrees_keeps_at_least_50(monkeypatch):
    X, y, Xv, yv = _noise(300, 1)
    monkeypatch.delenv("MITER_EXP_MINTREES", raising=False)
    off = _stop().fit(X, y, eval_set=[(Xv, yv)])
    assert off.best_iteration_ < 50  # noisy labels: the plain fit stops early
    monkeypatch.setenv("MITER_EXP_MINTREES", "50")
    on = _stop().fit(X, y, eval_set=[(Xv, yv)])
    assert on.best_iteration_ >= 50
    # Rounds 50..: the best is the lowest validation loss from round 50 on, patience counted from there.
    vl = np.asarray(on.val_loss_)
    assert on.best_iteration_ == 50 + int(np.argmin(vl[49:]))
    assert len(vl) <= on.best_iteration_ + 10
    # Fewer trees than 50: every tree is kept.
    few = miter.MiterClassifier(n_estimators=30, early_stopping_rounds=5, n_jobs=1, random_state=1)
    few.fit(X, y, eval_set=[(Xv, yv)])
    assert few.best_iteration_ == 30


@pytest.mark.parametrize("switch", [("MITER_EXP_MINTREES", "50"), ("MITER_EXP_ESAUC", "1")])
def test_stop_switches_are_gated(monkeypatch, switch):
    """No effect above 1,000 training rows, on regression / multiclass, or without an eval_set."""
    name, value = switch
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1300, 4))
    y = ((X[:, 0] + rng.normal(scale=2.0, size=1300)) > 0).astype(int)
    cases = [
        (miter.MiterClassifier, X[:1001], y[:1001], [(X[1001:], y[1001:])]),
        (miter.MiterRegressor, X[:600], X[:600, 0], [(X[600:], X[600:, 0])]),
        (miter.MiterClassifier, X[:600], np.digitize(X[:600, 0], [-0.5, 0.5]), [(X[600:], np.digitize(X[600:, 0], [-0.5, 0.5]))]),
        (miter.MiterClassifier, X[:600], y[:600], None),
    ]
    for Est, Xa, ya, ev in cases:
        monkeypatch.delenv(name, raising=False)
        a = Est(n_estimators=120, early_stopping_rounds=5, n_jobs=1, random_state=2).fit(Xa, ya, eval_set=ev)
        monkeypatch.setenv(name, value)
        b = Est(n_estimators=120, early_stopping_rounds=5, n_jobs=1, random_state=2).fit(Xa, ya, eval_set=ev)
        assert _core.model_to_json(a._model) == _core.model_to_json(b._model)


def test_esauc_best_is_first_lexicographic_minimum(monkeypatch):
    X, y, Xv, yv = _noise(500, 4, scale=0.7)
    monkeypatch.setenv("MITER_EXP_ESAUC", "1")
    est = _stop(learning_rate=0.03).fit(X, y, eval_set=[(Xv, yv)])
    vl = np.asarray(est.val_loss_)
    n_rounds = len(vl)
    # Staged raw scores of the trained rounds (the stored model keeps best_iteration_ of them).
    assert n_rounds > 10
    full = _stop(learning_rate=0.03, early_stopping_rounds=None, n_estimators=n_rounds).fit(X, y)
    keys = []
    for k in range(1, n_rounds + 1):
        auc_err = 1.0 - roc_auc_score(yv, full._predict_raw(Xv, num_iteration=k))
        keys.append((auc_err, vl[k - 1]))
    best = 0
    for k in range(1, n_rounds):
        a, loss = keys[k]
        ba, bl = keys[best]
        if a < ba or (a == ba and loss < bl - 1e-12):
            best = k
    assert est.best_iteration_ == best + 1
    # The AUC key picks a different round than validation loss would on this data.
    assert est.best_iteration_ != int(np.argmin(vl)) + 1
    monkeypatch.delenv("MITER_EXP_ESAUC")
    plain = _stop(learning_rate=0.03).fit(X, y, eval_set=[(Xv, yv)])
    pvl = np.asarray(plain.val_loss_)
    np.testing.assert_array_equal(pvl[:n_rounds], vl)  # same trees; only the stopping rule differs
    assert plain.best_iteration_ == int(np.argmin(pvl)) + 1


def test_mintrees_and_esauc_combine(monkeypatch):
    X, y, Xv, yv = _noise(300, 5)
    monkeypatch.setenv("MITER_EXP_MINTREES", "50")
    monkeypatch.setenv("MITER_EXP_ESAUC", "1")
    est = _stop().fit(X, y, eval_set=[(Xv, yv)])
    assert est.best_iteration_ >= 50
