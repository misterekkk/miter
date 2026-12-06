"""Tuning space v14 (miter.tuning_space): validity, excluded combinations, deterministic draws."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from miter import MiterClassifier, MiterRegressor
from miter.tuning_space import (
    LEAFWISE_SPACE_V14,
    SYMMETRIC_SPACE_V14,
    check_config_v14,
    generate_configs_miter_v14,
    named_configs_miter_v14,
)

N = 5000  # 1,000 leaf-wise at share 1/5: enough to hit every integer end point
# sha256 of the first 30 configurations of the default seed (json, sorted keys), first 16 hex digits.
GOLDEN = "9eb9efe9024c0a4e"


@pytest.fixture(scope="module")
def many() -> list[dict]:
    return generate_configs_miter_v14(N, seed=7)


def test_deterministic_in_seed() -> None:
    a = generate_configs_miter_v14(60)
    assert a == generate_configs_miter_v14(60)
    assert a != generate_configs_miter_v14(60, seed=1415)


def test_prefix_stable() -> None:
    long = generate_configs_miter_v14(200)
    for k in (1, 2, 3, 25, 50, 100):
        assert generate_configs_miter_v14(k) == long[:k]
    names = list(named_configs_miter_v14(200))
    assert list(named_configs_miter_v14(50)) == names[:51]


def test_golden_digest() -> None:
    """The first draws of the default seed are pinned: a change here changes every result."""
    blob = json.dumps(generate_configs_miter_v14(30), sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest()[:16] == GOLDEN


def test_leafwise_share_and_names() -> None:
    cfgs = generate_configs_miter_v14(200)
    kinds = [c["grow_policy"] for c in cfgs]
    assert kinds.count("leafwise") == 40
    assert kinds[:5] == ["symmetric"] * 4 + ["leafwise"]
    assert all(c["grow_policy"] == "symmetric" for c in generate_configs_miter_v14(20, leafwise_share=0))
    assert all(c["grow_policy"] == "leafwise" for c in generate_configs_miter_v14(20, leafwise_share=1))
    named = named_configs_miter_v14(25)
    assert named["_c1"] == {}
    assert len(named) == 26 and sum(k.startswith("_s") for k in named) == 20 and "_l005" in named
    assert all(v["grow_policy"] == "leafwise" for k, v in named.items() if k.startswith("_l"))
    with pytest.raises(ValueError):
        generate_configs_miter_v14(3, leafwise_share=1.5)


def test_python_types(many: list[dict]) -> None:
    for c in many[:200]:
        for v in c.values():
            assert type(v) in (int, float, bool, str), (c, v)


def test_all_values_in_space(many: list[dict]) -> None:
    for c in many:
        check_config_v14(c)
        space = SYMMETRIC_SPACE_V14 if c["grow_policy"] == "symmetric" else LEAFWISE_SPACE_V14
        drawn = set(space)
        if c["grow_policy"] == "symmetric" and c["max_ctr_complexity"] != 2:
            drawn.discard("ctr_max_combo_partners")
        assert set(c) == drawn | {"grow_policy"}


def test_ranges_are_covered(many: list[dict]) -> None:
    for gp, space in (("symmetric", SYMMETRIC_SPACE_V14), ("leafwise", LEAFWISE_SPACE_V14)):
        sub = [c for c in many if c["grow_policy"] == gp]
        for name, (kind, args) in space.items():
            vals = [c[name] for c in sub if name in c]
            if kind == "choice":
                assert set(vals) == set(args), (gp, name)
            elif kind.startswith("int"):
                assert min(vals) == args[0] and max(vals) == args[1], (gp, name)
            else:
                assert args[0] <= min(vals) and max(vals) <= args[1], (gp, name)


def test_no_excluded_combinations(many: list[dict]) -> None:
    for c in many:
        assert "min_data_per_group" not in c  # 2026-12-03 categorical dead zone
        assert "bagging_fraction" not in c  # CTR#4
        assert c["quantizer"] in ("linear", "quantile")  # "auto" failed three preregs
        assert c["lambda_l2"] > 0  # SPLIT#1
        if c["grow_policy"] == "symmetric":
            assert c["max_ctr_complexity"] in (1, 2)  # never 3 / "auto": CTR#1, CTR#6
            assert c["min_data_in_leaf"] <= 16  # SPLIT#2 whole-level veto
            assert c["max_cat_to_onehot"] <= 8  # would override ctr_min_cardinality=4
        else:
            assert not any(k.startswith("ctr_") or k == "max_ctr_complexity" for k in c)
            assert not {"efb", "oblique_sample_rows", "honest_min_depth", "multiclass_trees", "max_depth"} & set(c)
            assert c["m_mult"] in (1, 2)


@pytest.mark.parametrize(
    "bad",
    [
        {"grow_policy": "symmetric", "max_ctr_complexity": 3},
        {"grow_policy": "symmetric", "max_ctr_complexity": "auto"},
        {"grow_policy": "symmetric", "max_ctr_complexity": 1, "min_data_in_leaf": 64},
        {"grow_policy": "symmetric", "max_ctr_complexity": 1, "max_cat_to_onehot": 32},
        {"grow_policy": "symmetric", "max_ctr_complexity": 1, "min_data_per_group": 100},
        {"grow_policy": "symmetric", "max_ctr_complexity": 1, "quantizer": "auto"},
        {"grow_policy": "symmetric", "max_ctr_complexity": 1, "ctr_max_combo_partners": 4},
        {"grow_policy": "symmetric", "max_ctr_complexity": 1, "extra_trees": 1},
        {"grow_policy": "leafwise", "max_ctr_complexity": 2},
        {"grow_policy": "leafwise", "efb": False},
        {"grow_policy": "leafwise", "m_mult": 4},
        {"grow_policy": "leafwise", "lambda_l2": 0.0},
        {"grow_policy": "oblivious"},
    ],
)
def test_check_rejects(bad: dict) -> None:
    with pytest.raises(ValueError):
        check_config_v14(bad)


def test_estimators_accept_every_config(many: list[dict]) -> None:
    for c in many[:300]:
        MiterRegressor(**c)._build_params()
        MiterClassifier(**c)._build_params()


def test_smoke_fit_with_categoricals() -> None:
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": pd.Categorical(rng.integers(0, 12, size=n).astype(str)),
        }
    )
    y = (X["a"] + (X["c"].cat.codes % 3 == 0) + 0.3 * rng.normal(size=n) > 0.5).astype(int)
    cfgs = generate_configs_miter_v14(6)
    assert {c["grow_policy"] for c in cfgs} == {"symmetric", "leafwise"}
    for c in cfgs:
        m = MiterClassifier(**c, n_estimators=8, n_jobs=1).fit(X, y)
        p = m.predict_proba(X)
        assert p.shape == (n, 2) and np.all(np.isfinite(p))
