"""Parity matrix: real miter models through every lignum path, bit for bit with miter's evaluator.

Every task x grow policy x quantizer, the feature sets rotating over the cells (numeric, numeric
axis-only, categorical codes, CTR, sparse with EFB), test rows with NaN, +-inf, huge values, values
on thresholds, unseen and missing categories. Paths:
- miter's predictions (through lignum in process) against miter's own evaluator: always;
- the model saved for lignum (.bin) and loaded by the lignum Python package, predicting the same
  DataFrame on the binned kernel, the direct (KNode) walk and compiled trees: when `lignum` is
  installed (CI installs it from the lignum ref miter builds against).
"""

from __future__ import annotations

import itertools
import shutil

import miter
import numpy as np
import pandas as pd
import pytest
from miter import _core
from miter.booster import _extract_mixed_predict_inputs

TASKS = ["regression", "binary", "multiclass"]
GROWS = ["leafwise", "symmetric"]
QUANTIZERS = ["linear", "quantile", "auto", "auto_dataset"]
FEATURES = ["numeric", "axis_only", "categorical", "ctr", "sparse"]
CELLS = [(t, g, q, FEATURES[i % len(FEATURES)])
         for i, (t, g, q) in enumerate(itertools.product(TASKS, GROWS, QUANTIZERS))]


def _data(task: str, features: str, tails: bool, n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 5))
    if tails:  # heavy tails: the automatic quantizers switch to quantile codes
        num = np.sign(num) * np.expm1(np.abs(num) * 2.5)
    num[:, 3] = np.round(num[:, 3], 1)  # repeated values: rows exactly on thresholds
    num[rng.random(n) < 0.05, 1] = np.nan
    X = pd.DataFrame(num, columns=[f"x{i}" for i in range(5)])
    score = np.tanh(num[:, 0]) + 0.5 * np.nan_to_num(np.tanh(num[:, 1] - num[:, 2])) + 0.3 * np.tanh(num[:, 3])
    if features in ("categorical", "ctr"):
        lo = rng.integers(0, 6, n)
        X["c_lo"] = pd.Categorical(np.array(["a", "b", "c", "żółty", "鳥", "f"])[lo])
        score += (lo % 3 - 1) * 0.6
    if features == "ctr":
        hi = rng.integers(0, 90, n)
        values = np.array([f"h{v}" for v in hi], dtype=object)
        values[rng.random(n) < 0.03] = None
        X["c_hi"] = pd.Categorical(values)
        score += np.sin(hi) * 0.8
    if features == "sparse":
        for j in range(6):
            col = np.zeros(n)
            on = rng.random(n) < 0.05
            col[on] = rng.normal(size=on.sum()) + 1
            X[f"s{j}"] = col
            score += 0.3 * col
    score += rng.normal(scale=0.5, size=n)
    if task == "regression":
        return X, score
    if task == "binary":
        return X, (score > 0).astype(int)
    return X, np.digitize(score, [-0.5, 0.5])


def _perturb(X: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = X.copy()
    n = len(X)
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            v = X[c].astype(object).to_numpy().copy()
            v[rng.random(n) < 0.05] = "never seen"
            v[rng.random(n) < 0.03] = None
            X[c] = pd.Categorical(v)
        else:
            v = X[c].to_numpy(dtype=np.float64).copy()
            v[rng.random(n) < 0.02] = np.nan
            extreme = rng.random(n) < 0.01
            v[extreme] = rng.choice([np.inf, -np.inf, 1e300, -1e300], int(extreme.sum()))
            X[c] = v
    return X


def _evaluator(est, X: pd.DataFrame, n_iter: int = 0) -> np.ndarray:
    model = est._model
    if any(model.is_categorical):
        n, num, vocab, idx = _extract_mixed_predict_inputs(X, model, fitted_on_dataframe=True)
        return np.asarray(_core.predict_raw_mixed(model, n, num, vocab, idx, n_iter))
    return np.asarray(_core.predict_raw_f64(model, np.ascontiguousarray(X.to_numpy(np.float64)), n_iter))


def _fit(task, grow, quantizer, features, **extra):
    X, y = _data(task, features, quantizer in ("auto", "auto_dataset"), 2400, 1)
    Xt = _perturb(X.iloc[:800].reset_index(drop=True), 2)
    params = dict(n_estimators=20, grow_policy=grow, quantizer=quantizer, random_state=3, n_jobs=2,
                  early_stopping_rounds=None, efb=features == "sparse")
    if features == "axis_only":
        params["m_mult"] = 0
    if features == "ctr":
        params["max_ctr_complexity"] = 2
    params.update(extra)
    Est = miter.MiterRegressor if task == "regression" else miter.MiterClassifier
    return Est(**params).fit(X.iloc[800:], y[800:]), Xt


def _same(a, b) -> None:
    a = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    b = np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    np.testing.assert_array_equal(a, b)


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")  # 1e300 as float32
@pytest.mark.parametrize(("task", "grow", "quantizer", "features"), CELLS)
def test_miter_predictions_equal_evaluator(task, grow, quantizer, features):
    est, Xt = _fit(task, grow, quantizer, features)
    ref = _evaluator(est, Xt)
    _same(est._predict_raw(Xt), ref)
    if not any(est._model.is_categorical):
        X32 = Xt.astype(np.float32)
        _same(est._predict_raw(X32), _evaluator(est, X32))
    if features == "ctr" and grow == "symmetric":
        assert est._model.n_ctr_tables > 0
    if quantizer == "quantile":
        assert est._model.n_quantile_features > 0


def test_num_iteration_equals_evaluator():
    est, Xt = _fit("multiclass", "symmetric", "quantile", "ctr", n_estimators=30)
    for k in (1, 7, 23):
        _same(est._predict_raw(Xt, num_iteration=k), _evaluator(est, Xt, k))


@pytest.fixture(scope="module")
def lignum_module(tmp_path_factory):
    lignum = pytest.importorskip("lignum")
    with pytest.MonkeyPatch.context() as mp:  # compiled libraries go to this session's cache
        mp.setenv("LIGNUM_CACHE_DIR", str(tmp_path_factory.mktemp("lignum_cache")))
        yield lignum


def _has_c_compiler() -> bool:
    return any(shutil.which(c) for c in ("cc", "cl", "gcc", "clang"))


@pytest.mark.parametrize(("task", "grow", "quantizer", "features"), CELLS)
def test_saved_model_equals_miter_on_every_lignum_kernel(lignum_module, tmp_path, task, grow, quantizer, features):
    est, Xt = _fit(task, grow, quantizer, features)
    _check_lignum_paths(lignum_module, tmp_path, est, Xt, task)


def _check_lignum_paths(lignum, tmp_path, est, Xt, task) -> None:
    ref = _evaluator(est, Xt)
    path = tmp_path / "model.bin"
    _core.LignumPredictor(est._model, 0).save(str(path))
    binned = lignum.load(path)
    assert binned.source == "miter"
    _same(binned.predict(Xt, raw_score=True), ref)
    _same(binned.predict(Xt, raw_score=True, n_jobs=1), ref)
    _same(lignum.load(path, binned=False).predict(Xt, raw_score=True), ref)
    try:
        import pyarrow as pa
    except ImportError:
        pa = None
    if pa is not None:  # Arrow: lignum encodes the categories in C++
        table = pa.Table.from_pandas(Xt, preserve_index=False)
        _same(binned.predict(table, raw_score=True), ref)
        _same(binned.predict(pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=97)),
                             raw_score=True), ref)
    rows = Xt.iloc[:10].astype(object).values.tolist()
    _same(np.vstack([np.atleast_2d(binned.predict(r, raw_score=True)) for r in rows]).reshape(10, -1), ref[:10])
    expected = est.predict(Xt) if task == "regression" else est.predict_proba(Xt)
    out = binned.predict(Xt)
    _same(out, expected[:, 1] if task == "binary" else expected)
    if binned.uses_binned and _has_c_compiler():
        compiled = lignum.load(path)
        compiled.compile(jobs=2, block_trees=3)
        compiled.compiled_min_rows = 0
        _same(compiled.predict(Xt, raw_score=True), ref)
        _same(np.vstack([np.atleast_2d(compiled.predict(Xt.iloc[[i]], raw_score=True)) for i in range(10)]), ref[:10])


FREQ_CELLS = [(t, g, q) for (t, g), q in zip(itertools.product(TASKS, GROWS), itertools.cycle(QUANTIZERS))]


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
@pytest.mark.parametrize(("task", "grow", "quantizer"), FREQ_CELLS)
def test_freq_features_equal_evaluator_on_every_path(lignum_module, tmp_path, monkeypatch, task, grow, quantizer):
    """FREQ count features (MITER_EXP_FREQ): the count tables travel with the model to every lignum path."""
    monkeypatch.setenv("MITER_EXP_FREQ", "1")
    est, Xt = _fit(task, grow, quantizer, "ctr", m_mult=2)
    monkeypatch.delenv("MITER_EXP_FREQ")  # prediction never reads the switch
    assert est._model.n_freq_features == 2
    ref = _evaluator(est, Xt)
    _same(est._predict_raw(Xt), ref)
    _check_lignum_paths(lignum_module, tmp_path, est, Xt, task)


@pytest.mark.filterwarnings("ignore:overflow encountered in cast:RuntimeWarning")
@pytest.mark.parametrize("features", ["numeric", "ctr"])
def test_shared_k5_equals_miter_on_every_lignum_kernel(lignum_module, tmp_path, features):
    """Full parity matrix (pandas / Arrow / RecordBatchReader / direct / binned / compiled) on K=5 vector trees."""
    lignum = lignum_module
    X, score = _data("regression", features, tails=True, n=2400, seed=11)
    y5 = np.digitize(score, np.quantile(score, [0.2, 0.4, 0.6, 0.8]))
    Xt = _perturb(X.iloc[:800].reset_index(drop=True), 12)
    extra = {"max_ctr_complexity": 2} if features == "ctr" else {}
    est = miter.MiterClassifier(
        n_estimators=20,
        grow_policy="symmetric",
        quantizer="auto_dataset",
        multiclass_trees="shared",
        random_state=3,
        n_jobs=2,
        early_stopping_rounds=None,
        **extra,
    ).fit(X.iloc[800:], y5[800:])
    assert est._model.shared_rounds

    ref = _evaluator(est, Xt)
    _same(est._predict_raw(Xt), ref)
    path = tmp_path / "model_k5.bin"
    _core.LignumPredictor(est._model, 0).save(str(path))
    binned = lignum.load(path)
    _same(binned.predict(Xt, raw_score=True), ref)
    _same(binned.predict(Xt, raw_score=True, n_jobs=1), ref)
    _same(lignum.load(path, binned=False).predict(Xt, raw_score=True), ref)
    try:
        import pyarrow as pa
    except ImportError:
        pa = None
    if pa is not None:
        table = pa.Table.from_pandas(Xt, preserve_index=False)
        _same(binned.predict(table, raw_score=True), ref)
        _same(
            binned.predict(
                pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=97)),
                raw_score=True,
            ),
            ref,
        )
    rows = Xt.iloc[:10].astype(object).values.tolist()
    _same(np.vstack([np.atleast_2d(binned.predict(r, raw_score=True)) for r in rows]).reshape(10, -1), ref[:10])
    _same(binned.predict(Xt), est.predict_proba(Xt))
    if binned.uses_binned and _has_c_compiler():
        compiled = lignum.load(path)
        compiled.compile(jobs=2, block_trees=3)
        compiled.compiled_min_rows = 0
        _same(compiled.predict(Xt, raw_score=True), ref)
        _same(np.vstack([np.atleast_2d(compiled.predict(Xt.iloc[[i]], raw_score=True)) for i in range(10)]), ref[:10])
