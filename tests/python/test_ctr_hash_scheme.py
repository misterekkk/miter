"""fix-ctr1: CTR keys chained from h0, so a 3-column key M^2 (h0 + h2) + M^3 h1 was symmetric in its first and third
column ((a, b, c) and (c, b, a) shared one CTR value). New fits chain from combine(0, h0) as CatBoost
(Model.ctr_hash_scheme = 1); a model saved before keeps its scheme and predicts exactly as before, through lignum and
through miter's own evaluator."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from miter import MiterClassifier, _core
from miter.booster import _eval_raw, _prepare_predict_inputs

FIX = Path(__file__).parent / "fixtures"


def _frame(rows: np.ndarray, cats: list[str]) -> pd.DataFrame:
    return pd.DataFrame({f"f{j}": pd.Categorical(rows[:, j].astype(str), categories=cats) for j in range(3)})


def test_a_model_saved_with_the_old_scheme_predicts_as_before() -> None:
    exp = json.loads((FIX / "ctr_hash_scheme0_model.expected.json").read_text())
    path = FIX / "ctr_hash_scheme0_model.json"
    js = json.loads(path.read_text())
    assert "ctr_hash_scheme" not in js and any(len(p) == 3 for p in js["ctr_projections"])
    m = MiterClassifier.load_model(str(path))
    assert m._model.ctr_hash_scheme == 0
    X = _frame(np.asarray(exp["rows"]), exp["categories"])
    want = np.array([float(v) for v in exp["proba1"]])
    np.testing.assert_array_equal(m.predict_proba(X)[:, 1], want)  # lignum
    mixed, dense = _prepare_predict_inputs(m._model, X, True)
    raw = np.asarray(_eval_raw(m._model, mixed, dense, 0))  # miter's evaluator
    np.testing.assert_allclose(1 / (1 + np.exp(-raw)), want, rtol=0, atol=1e-15)


def test_new_fits_keep_mirrored_triples_apart() -> None:
    r = np.random.default_rng(0)
    A = r.integers(0, 5, (3000, 3))
    w = r.normal(size=(5, 5, 5)) * 2
    y = (w[A[:, 0], A[:, 1], A[:, 2]] + r.normal(size=3000) > 0).astype(int)
    X = _frame(A, [str(i) for i in range(5)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MiterClassifier(
            n_estimators=15, early_stopping_rounds=None, n_jobs=1, max_ctr_complexity=3, ctr_max_combo_partners=0
        ).fit(X, y)
    js = json.loads(_core.model_to_json(m._model, 0))
    assert js["ctr_hash_scheme"] == 1
    tables = [t for t in js["ctr_tables"] if len(js["ctr_projections"][t["projection"]]) == 3]
    assert tables and all(len(t["values"]) == len({tuple(a) for a in A}) == 125 for t in tables)
    assert m._model.ctr_hash_scheme == 1
    mixed, dense = _prepare_predict_inputs(m._model, X, True)
    np.testing.assert_allclose(
        1 / (1 + np.exp(-np.asarray(_eval_raw(m._model, mixed, dense, 0)))), m.predict_proba(X)[:, 1], atol=1e-15
    )
