"""Configurations of the speed-up experiments (pre-registrations: results/exp_speedups_*_prereg.md).

Kept free of imports so that the TabArena runner (pandas 2) and the OpenML harness (pandas 3, its
own dataset cache) can both use it without touching each other's environment.
"""

from __future__ import annotations

from typing import Any

BASE: dict[str, Any] = {}  # the library defaults
VARIANTS: dict[str, dict[str, Any]] = {
    "BASE": BASE,
    # E1 and E4 options were removed in 0.1.1; their runs need a commit before that.
    "E1": {"oblique_min_distinct": 3},
    "E2": {"oblique_sample_rows": 4096},  # stress setting for the quality checks
    "E2_64K": {"oblique_sample_rows": 65536},  # the candidate default, for the speed check
    "DEF2": {},  # the current default (E2 adopted); TabArena baseline for E3
    "E3": {"efb": True},  # on top of the current default (E2 adopted)
    # E4: oblique gain penalties (exp_speedups_e4_prereg.md).
    "E4A": {"oblique_binary_penalty": 0.25},
    "E4B": {"oblique_gain_margin": 0.05},
    # E6: presets (exp_e6_options_prereg.md). Both failed and `preset` was removed; the variants were
    # {"preset": "accurate"} (m_mult 8) and {"preset": "fast"} (oblique splits at depth 0-1 only).
    # Regression check before 0.1.1: the library defaults again, compared with E3 (the same default).
    "R011": {},
    # E7 phase A (development data only, exp_e7_ctr_default_prereg.md): CTR candidates.
    "E7_C1": {"max_ctr_complexity": 1},
    "E7_C1P4": {"max_ctr_complexity": 1, "ctr_n_permutations": 4},
    # Exploratory ablation of the method's components (relative to the current default).
    "AB_NO_OBLIQUE": {"m_mult": 0},
    "AB_LEAFWISE": {"grow_policy": "leafwise"},
    "AB_M2": {"m_mult": 2},
    "AB_DEPTH4": {"max_depth": 4},
    "AB_K2": {"k_proj": 2},
    "AB_CTR": {"max_ctr_complexity": "auto", "ctr_n_permutations": 4},
    "AB_QAUTO": {"quantizer": "auto"},
    # Ablation of the training-time optimisations (models identical to the default except E2).
    "SP_NONE": {"oblique_sample_rows": 0, "efb": False},
    "SP_E2_ONLY": {"efb": False},
    "SP_EFB_ONLY": {"oblique_sample_rows": 0},
    # E9 (run on branch exp/e9): the CTR default, now the library default.
    "E9_CTR_K16": {"max_ctr_complexity": 1, "ctr_n_permutations": 4, "ctr_min_cardinality": 16},
    # The current default with the early-stopping patience AutoGluon gives its GBDTs (adapter alignment).
    "DEF_AGES": {"early_stopping_rounds": "adaptive"},
    # E18 (exp_e18_ctr_combos_prereg.md): the DEF_AGES configuration on the E18 build, whose new
    # defaults are CTR pairs with 4 partner features from 1000 training rows.
    "E18": {"early_stopping_rounds": "adaptive"},
    # E19 (exp_e19_audit_prereg.md): the same configuration on the E19 build (exact bins for
    # numeric features with at most max_bin distinct values).
    "E19": {"early_stopping_rounds": "adaptive"},
    # E19b (exp_e19b_oblique_sampled_prereg.md): the same configuration on the E19b build (the
    # sampled oblique search fixes as library code).
    "E19B": {"early_stopping_rounds": "adaptive"},
    # Exploratory (seen data): the adaptive quantizer on top of the current default.
    "Q_AUTO": {"quantizer": "auto"},
    "AGES_QAUTO": {"early_stopping_rounds": "adaptive", "quantizer": "auto"},
}
