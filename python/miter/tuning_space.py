"""Random hyperparameter configurations for tuning miter (TabArena / BeyondArena HPO), space v14.

numpy only (no ConfigSpace, no AutoGluon), so the space is tested in CI and its draws do not depend
on a ConfigSpace version. The older generators in ``miter.tabarena`` (``generate_configs_miter``,
``generate_configs_miter_v12``) and the v13 runner's space stay as they were, because past results
were produced with them.

Changes from the v13 space (the one the TabArena v13 and BeyondArena tuned runs used):

- symmetric ``min_data_in_leaf`` 1..64 -> 1..16 (log). In symmetric trees the limit vetoes the whole
  level when any single leaf would get a side below it (audit SPLIT#2 / ORACLE#3), so large values
  only make trees shallower (depth 6.0 -> 4.5 at n=1000, 64), which ``max_depth`` already searches.
- ``min_data_per_group`` is no longer drawn (library default 1). Values 2..100 bring back the
  2026-12-03 categorical dead zone (categories with fewer rows than the limit pooled into one group).
- symmetric ``max_cat_to_onehot`` 4..64 (log) -> 2..8. CTR candidates need more than
  ``max(max_cat_to_onehot, ctr_min_cardinality)`` categories, so a large value silently undid the
  ``ctr_min_cardinality=4`` default (CTRMC4) for every column up to that size.
- ``quantizer`` {linear, auto, quantile} -> {linear, quantile} ("auto" failed three preregs).
- leaf-wise ``m_mult`` {1, 2, 4} -> {1, 2}: leaf-wise has no oblique row sampling, so 4 is slow.
- ``max_ctr_complexity`` stays {1, 2} (symmetric only). Never 3 or "auto": complexity 3 uses the
  3-column CTR hash that is symmetric in its 1st and 3rd column (audit CTR#1, fix pending, gated on
  the model format), and "auto" picks 3 at >= 8,000 rows and hard-codes a 16-category guard (CTR#6).
- leaf-wise configurations draw nothing that leaf-wise ignores (CTR, EFB, oblique row sampling,
  honest split selection, multiclass tree sharing).

Not drawn, so every configuration follows the library default: ``max_depth`` for leaf-wise,
``honest_min_depth``, ``ctr_min_cardinality``, ``ctr_n_permutations``, ``bagging_fraction`` (CTR
OOB rows under bagging, audit CTR#4), ``min_sum_hessian_in_leaf``, ``min_gain_to_split``,
``max_bin``, early stopping (set by the TabArena adapter).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

SPACE_VERSION = "v14"
DEFAULT_SEED = 1414
DEFAULT_LEAFWISE_SHARE = Fraction(1, 5)  # until leaf-wise speed work (LW2); v13 used 1/3

# name -> (kind, args). Kinds: "float" uniform, "float_log", "int" uniform, "int_log", "choice".
# The order is the draw order; changing it changes every configuration.
SYMMETRIC_SPACE_V14: dict[str, tuple[str, Any]] = {
    "learning_rate": ("float_log", (1e-2, 1e-1)),
    "max_depth": ("int", (4, 8)),
    "min_data_in_leaf": ("int_log", (1, 16)),
    "lambda_l2": ("float_log", (0.1, 10.0)),
    "m_mult": ("choice", (1, 2, 4)),
    "feature_fraction": ("float", (0.5, 1.0)),
    "extra_trees": ("choice", (False, True)),
    "quantizer": ("choice", ("linear", "quantile")),
    "max_ctr_complexity": ("choice", (1, 2)),
    "ctr_max_combo_partners": ("choice", (2, 4, 8)),  # kept only when max_ctr_complexity == 2
    "ctr_prior_weight": ("float_log", (0.5, 5.0)),
    "ctr_model_size_reg": ("float_log", (0.1, 2.0)),
    "cat_l2": ("float_log", (5e-3, 10.0)),
    "cat_smooth": ("float_log", (1e-3, 100.0)),
    "max_cat_to_onehot": ("int", (2, 8)),
}

LEAFWISE_SPACE_V14: dict[str, tuple[str, Any]] = {
    "learning_rate": ("float_log", (1e-2, 1e-1)),
    "num_leaves": ("int_log", (4, 128)),
    "min_data_in_leaf": ("int_log", (1, 64)),
    "lambda_l2": ("float_log", (1e-3, 10.0)),
    "m_mult": ("choice", (1, 2)),
    "feature_fraction": ("float", (0.5, 1.0)),
    "extra_trees": ("choice", (False, True)),
    "quantizer": ("choice", ("linear", "quantile")),
    "cat_l2": ("float_log", (5e-3, 10.0)),
    "cat_smooth": ("float_log", (1e-3, 100.0)),
    "max_cat_to_onehot": ("int_log", (4, 64)),
}

# Parameters that leaf-wise trees ignore without a warning (notes: leaf-wise audit 2026-12-04).
_LEAFWISE_IGNORED = frozenset(
    {
        "efb",
        "oblique_sample_rows",
        "honest_min_depth",
        "multiclass_trees",
        "max_ctr_complexity",
        "ctr_prior_weight",
        "ctr_n_permutations",
        "ctr_max_borders",
        "ctr_min_cardinality",
        "ctr_model_size_reg",
        "ctr_max_combo_partners",
        "ctr_combo_min_rows",
    }
)
# Never drawn in v14 (see the module docstring for why).
_NEVER_DRAWN = frozenset({"min_data_per_group", "bagging_fraction"})
_SYM_MAX_MIN_DATA_IN_LEAF = 16
_SYM_MAX_CAT_TO_ONEHOT = 8

_STREAM = {"symmetric": 0, "leafwise": 1}
_SIG_DIGITS = 6  # floats are rounded so the draws are the same on every platform's libm


def _round_sig(x: float) -> float:
    return float(f"{x:.{_SIG_DIGITS}g}")


def _draw(rng: np.random.Generator, kind: str, args: Any) -> Any:
    if kind == "choice":
        return args[int(rng.integers(len(args)))]
    lo, hi = args
    if kind == "float":
        return _round_sig(lo + (hi - lo) * float(rng.random()))
    if kind == "float_log":
        return _round_sig(math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * float(rng.random())))
    if kind == "int":
        return int(lo + int(rng.integers(hi - lo + 1)))
    if kind == "int_log":
        # Log-uniform over [lo - 0.5, hi + 0.5], rounded: every integer in [lo, hi] can be drawn.
        a, b = math.log(lo - 0.5), math.log(hi + 0.5)
        v = int(round(math.exp(a + (b - a) * float(rng.random()))))
        return min(max(v, lo), hi)
    raise ValueError(f"unknown kind {kind!r}")


def _one(grow_policy: str, index: int, seed: int) -> dict[str, Any]:
    """Configuration ``index`` of one tree shape's stream: its own generator, so it does not
    depend on how many configurations are drawn."""
    space = SYMMETRIC_SPACE_V14 if grow_policy == "symmetric" else LEAFWISE_SPACE_V14
    rng = np.random.default_rng([int(seed), _STREAM[grow_policy], int(index)])
    cfg: dict[str, Any] = {name: _draw(rng, kind, args) for name, (kind, args) in space.items()}
    if grow_policy == "symmetric" and cfg["max_ctr_complexity"] != 2:
        del cfg["ctr_max_combo_partners"]
    cfg["grow_policy"] = grow_policy
    check_config_v14(cfg)
    return cfg


def _is_leafwise(position: int, share: Fraction) -> bool:
    return math.floor((position + 1) * share) > math.floor(position * share)


def _plan(num_random_configs: int, leafwise_share: Any) -> list[tuple[str, int]]:
    """(grow_policy, index within its stream) for each position; leaf-wise positions are spread
    evenly, so any prefix keeps the share."""
    share = Fraction(leafwise_share).limit_denominator(1000)
    if not 0 <= share <= 1:
        raise ValueError(f"leafwise_share must be in [0, 1], got {leafwise_share!r}")
    if isinstance(num_random_configs, bool) or int(num_random_configs) < 0:
        raise ValueError(f"num_random_configs must be an int >= 0, got {num_random_configs!r}")
    out: list[tuple[str, int]] = []
    n_sym = n_leaf = 0
    for i in range(int(num_random_configs)):
        if _is_leafwise(i, share):
            out.append(("leafwise", n_leaf))
            n_leaf += 1
        else:
            out.append(("symmetric", n_sym))
            n_sym += 1
    return out


def generate_configs_miter_v14(
    num_random_configs: int = 200,
    seed: int = DEFAULT_SEED,
    leafwise_share: Any = DEFAULT_LEAFWISE_SHARE,
) -> list[dict[str, Any]]:
    """``num_random_configs`` random configurations of space v14 (the default configuration is not
    included: TabArena adds it as ``manual_configs=[{}]``).

    Deterministic in ``seed``, and prefix-stable: the first k of n configurations are the k
    configurations drawn with the same seed and share, so results can be subsampled by count.
    ``leafwise_share`` (default 1/5: 200 -> 160 symmetric + 40 leaf-wise; v13 used 1/3) of the
    positions are leaf-wise.
    """
    return [_one(gp, idx, seed) for gp, idx in _plan(num_random_configs, leafwise_share)]


def named_configs_miter_v14(
    num_random_configs: int = 200,
    seed: int = DEFAULT_SEED,
    leafwise_share: Any = DEFAULT_LEAFWISE_SHARE,
) -> dict[str, dict[str, Any]]:
    """``{"_c1": {}}`` (the default) plus the random configurations under fixed names: ``_s001``...
    for symmetric, ``_l001``... for leaf-wise (the number is the index in that tree shape's stream,
    so a name always means the same configuration)."""
    out: dict[str, dict[str, Any]] = {"_c1": {}}
    for gp, idx in _plan(num_random_configs, leafwise_share):
        out[f"_{'s' if gp == 'symmetric' else 'l'}{idx + 1:03d}"] = _one(gp, idx, seed)
    return out


def check_config_v14(cfg: dict[str, Any]) -> None:
    """Raise ValueError if a configuration is outside space v14 or holds a combination that v14
    excludes on purpose (see the module docstring)."""
    gp = cfg.get("grow_policy")
    if gp not in ("symmetric", "leafwise"):
        raise ValueError(f"grow_policy must be 'symmetric' or 'leafwise', got {gp!r}")
    space = SYMMETRIC_SPACE_V14 if gp == "symmetric" else LEAFWISE_SPACE_V14
    extra = sorted(set(cfg) - set(space) - {"grow_policy"})
    if extra:
        raise ValueError(f"{gp} configuration has parameters outside space v14: {extra}")
    bad = sorted(set(cfg) & _NEVER_DRAWN)
    if bad:
        raise ValueError(f"parameters excluded from space v14: {bad}")
    if gp == "leafwise":
        ignored = sorted(set(cfg) & _LEAFWISE_IGNORED)
        if ignored:
            raise ValueError(f"leaf-wise ignores {ignored}")
    for name, value in cfg.items():
        if name == "grow_policy":
            continue
        kind, args = space[name]
        if kind == "choice":
            if value not in args or type(value) is not type(args[0]):
                raise ValueError(f"{name}={value!r} not in {args}")
        else:
            lo, hi = args
            if isinstance(value, bool) or not (lo <= value <= hi):
                raise ValueError(f"{name}={value!r} outside [{lo}, {hi}]")
            if kind.startswith("int") and not isinstance(value, int):
                raise ValueError(f"{name} must be an int, got {value!r}")
    if gp == "symmetric":
        mcc = cfg.get("max_ctr_complexity")
        if mcc not in (1, 2):  # never 3 (CTR#1) nor "auto" (CTR#1 / CTR#6)
            raise ValueError(f"max_ctr_complexity must be 1 or 2, got {mcc!r}")
        if ("ctr_max_combo_partners" in cfg) != (mcc == 2):
            raise ValueError("ctr_max_combo_partners is drawn exactly when max_ctr_complexity == 2")
        if cfg.get("min_data_in_leaf", 1) > _SYM_MAX_MIN_DATA_IN_LEAF:
            raise ValueError("symmetric min_data_in_leaf above 16 vetoes whole levels (SPLIT#2)")
        if cfg.get("max_cat_to_onehot", 4) > _SYM_MAX_CAT_TO_ONEHOT:
            raise ValueError("symmetric max_cat_to_onehot above 8 overrides ctr_min_cardinality")
    if cfg.get("lambda_l2", 1.0) <= 0:  # lambda 0 with min_sum_hessian 0 gives NaN gains (SPLIT#1)
        raise ValueError("lambda_l2 must be > 0")
    if cfg.get("quantizer", "linear") not in ("linear", "quantile"):
        raise ValueError("quantizer must be 'linear' or 'quantile'")
