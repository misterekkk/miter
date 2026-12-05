"""honest_min_depth (stage-4 H3): default "auto" = 3 on binary fits with <= 1,000 rows, else off."""

from __future__ import annotations

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor


def _data(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    z = X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=n)
    return X, z


def _clf(**kw: object) -> MiterClassifier:
    return MiterClassifier(n_estimators=30, early_stopping_rounds=None, n_jobs=1, random_state=2, **kw)  # type: ignore[arg-type]


def test_default_is_auto() -> None:
    X, z = _data(400)
    y = (z > 0).astype(int)
    ref = _clf().fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(ref, _clf(honest_min_depth="auto").fit(X, y).predict_proba(X))
    np.testing.assert_array_equal(ref, _clf(honest_min_depth=None).fit(X, y).predict_proba(X))
    np.testing.assert_array_equal(ref, _clf(honest_min_depth=3).fit(X, y).predict_proba(X))
    assert not np.array_equal(ref, _clf(honest_min_depth="off").fit(X, y).predict_proba(X))


@pytest.mark.parametrize("n", [400, 1000, 1001])
def test_auto_scope(n: int) -> None:
    X, z = _data(n)
    y = (z > 0).astype(int)
    auto = _clf(honest_min_depth="auto").fit(X, y).predict_proba(X)
    expect = _clf(honest_min_depth=3 if n <= 1000 else "off").fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(auto, expect)


def test_auto_leaves_regression_and_multiclass() -> None:
    X, z = _data(400)
    yr = MiterRegressor(n_estimators=20, early_stopping_rounds=None, n_jobs=1)
    a = yr.set_params(honest_min_depth="auto").fit(X, z).predict(X)
    b = yr.set_params(honest_min_depth="off").fit(X, z).predict(X)
    np.testing.assert_array_equal(a, b)
    ym = np.digitize(z, [-0.5, 0.5])
    np.testing.assert_array_equal(
        _clf(honest_min_depth="auto").fit(X, ym).predict_proba(X),
        _clf(honest_min_depth="off").fit(X, ym).predict_proba(X),
    )


def test_save_load_and_value(tmp_path) -> None:  # type: ignore[no-untyped-def]
    X, z = _data(300)
    y = (z > 0).astype(int)
    m = _clf(honest_min_depth="auto").fit(X, y)
    f = tmp_path / "m.json"
    m.save_model(str(f))
    assert '"honest_min_depth": 3' in f.read_text()
    m2 = MiterClassifier.load_model(str(f))
    np.testing.assert_array_equal(m.predict_proba(X), m2.predict_proba(X))
    # load_model gives back the setting (audit MODEL#4): "auto", and an explicit 3 stays 3.
    assert m2.get_params()["honest_min_depth"] == "auto"
    m3 = _clf(honest_min_depth=3).fit(X, y)
    m3.save_model(str(f))
    assert MiterClassifier.load_model(str(f)).get_params()["honest_min_depth"] == 3


@pytest.mark.parametrize("bad", [-1, 9, "yes", 2.5, True])
def test_invalid(bad: object) -> None:
    X, z = _data(100)
    with pytest.raises(ValueError, match="honest_min_depth"):
        _clf(honest_min_depth=bad).fit(X, (z > 0).astype(int))
