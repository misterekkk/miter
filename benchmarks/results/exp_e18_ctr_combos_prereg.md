# E18 pre-registration: CTR feature combinations by default

Written before any run on the confirmation set below. Two decisions (H1, H3), each on its own
arms; no multiplicity correction (H3 is a non-inferiority check of a correctness fix).

## Hypotheses

- **H1 (default change).** CTR combinations of two categorical features, with the search bounded to
  4 partner features, improve the default: `max_ctr_complexity=2, ctr_max_combo_partners=4` when the
  training part has at least 1000 rows, the current default (`max_ctr_complexity=1`) below. Arm
  `K2P4G` against `K1` (current default).
- **H2 (reported, no decision).** The 1000-row gate: `K2P4` (no gate) against `K2P4G`.
- **H3 (correctness fix).** With bagging, online CTR target statistics computed over the bagged rows
  only (out-of-bag targets no longer leak into the values a split is scored on) are not worse than
  the current computation over all rows. Arm `BAG_FIX` against `BAG`: both `K2P4G` with
  `bagging_fraction=0.7`; `BAG_FIX` runs with `MITER_EXP_CTR_BAG_PERM=1`. At the default
  `bagging_fraction=1.0` the two computations are identical, which is why this pair uses bagging.

## Evidence so far (seen data; it motivates the test, it does not count)

Development run on E9's 13 datasets (scratch runner `ctr_combo_dev.py`, same protocol), relative to
`K1`:
- full size: `K2P4` 8 wins / 3 ties / 2 losses, median −0.45%, worst +2.12% (profb, 430 training
  rows), total time 1.02×; unbounded `K2` median −0.19%, 3.20× (ipums 11.5×); `K3` 8.9×;
- training parts cut to 5000 rows: `K2P4` 8/1/0, median −0.76%; to 1500 rows: 7/1/2, worst +0.26%;
- 8 partners and `K3P4` were not better than `K2P4`. The gate rests on profb alone.

## Confirmation set (chosen by rules, before any run)

`benchmarks/select_e18_set.py` (rules in its docstring): active OpenML datasets not used before by
did (`benchmarks/e18_seen.json`: every set of E9–E17), by name (TabArena, every benchmark script,
every dataset named in a raw benchmark result; containment of 5+ characters) or by name family;
one per family; a single target; at least 800 rows, at least 2 categorical features, one with
17 ≤ categories ≤ n/2. Random order, seed 18; quota 12.

The pool is exhausted: 6 datasets pass (575 rejected, mostly without a single default target or
with fewer than two nominal features).

| did | dataset | task | rows used | training rows | features (categorical) | cat. > 16 | largest |
|---:|---|---|---:|---:|---|---:|---:|
| 45563 | Dota2-Games-Results-Data-Set | binary | 25000 | 16000 | 116 (116) | 1 | 47 |
| 47345 | fliarbi-layoffs-2019-2026 | regression | 2489 | 1592 | 12 (8) | 7 | 1040 |
| 516 | pbcseq | regression | 1945 | 1244 | 18 (6) | 1 | 744 |
| 45071 | hcdr | regression | 25000 | 16000 | 69 (47) | 1 | 56 |
| 42495 | delays_zurich_transport | regression | 25000 | 16000 | 17 (5) | 2 | 1462 |
| 47248 | essex-house-prices-2025 | regression | 21559 | 13797 | 7 (7) | 4 | 9803 |

Every training part has at least 1000 rows, so here `K2P4G` = `K2P4` and H2 is not informative;
the gate is tested on TabArena's small tasks (rule 3).

## Protocol

As E9 (`benchmarks/bench_exp_e18.py`): 5 folds; early stopping (the estimator default, 50 rounds)
on a validation split; one thread; at most 25,000 rows. Arms `K1`, `K2P4`, `K2P4G`, `BAG`,
`BAG_FIX`. Build: branch `exp/ctr-combos` at the commit that adds this file (it contains the audit
fixes of `fix/audit-safety`, which change none of the 62 reference model hashes, and
`ctr_max_combo_partners`, default 0, also none).

Error is TabArena's: 1 − AUC for binary tasks, log-loss for multiclass, RMSE / std for regression.
As in E9: a dataset with the same error in every fold is unchanged, and one with error below the
threshold in both arms (1 − AUC < 0.005, log-loss < 0.01, RMSE/std < 0.01) is near zero; both are
reported and left out of the decision.

## Decision rules

**H1: `K2P4G` becomes the default only if all hold.**

1. **Confirmation**, over the changed datasets that are not near zero (at least 4 of them, else
   the rule fails):
   - median relative error < 0;
   - at least two thirds of them better;
   - worst dataset ≤ +3%.
   The one-sided Wilcoxon p is reported. It is not required: with 6 datasets it reaches 0.05 only
   if all 6 are better.
2. **Time:** total training time ≤ 1.3× `K1`'s, and no dataset above 2×.
3. **TabArena** (all 51 lite tasks, one configuration, early stopping `"adaptive"` as the adapter's
   default), against the cached run of the current default `MITER_DEF_AGES`. The gate and the
   bound are implemented in the library first (the new default), and must reproduce `K2P4G` of this
   run bit for bit on the 6 datasets.
   - median relative error ≤ +0.25% and one-sided Wilcoxon (worse) p ≥ 0.05;
   - on the tasks with a categorical feature of more than 16 categories, median < 0;
   - on the tasks with fewer than 1000 training rows, median ≤ +0.25% (the gate);
   - Elo not lower than `MITER_DEF_AGES`'s in the table with the GBDT baselines.

**H3: the bagged-rows computation is adopted (unconditionally, without the switch) if, over the
changed datasets that are not near zero:** median relative error ≤ +0.1% and worst ≤ +2%.
Otherwise it is not adopted and the switch is removed.

Results are reported whatever the outcome.

## Estimated time

5 arms × 6 datasets × 5 folds, 3 shards: under 1 h. TabArena 51 tasks, one configuration: about
1–2 h (3 shards).
