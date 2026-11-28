# E10 pre-registration: noise in split selection (CatBoost's `random_strength`)

Written before any miter run with the option. One hypothesis, one candidate, no tuning of its value.

## Hypothesis

Noise in split selection makes the default better: `random_strength=1.0`, CatBoost's default, arm
`RS1`. It applies to symmetric trees, the default growth policy, on every task type (regression,
binary, multiclass).

## Why (seen data, motivation only)

The CatBoost ablation (`benchmarks/bench_catboost_ablation.py`, set `dev` of E8, same folds, lr 0.05)
turned off one CatBoost default per arm. Only one of them mattered:

| CatBoost default switched off | median change of CatBoost's error | datasets worse |
|---|---:|---:|
| **`random_strength=0`** | **+1.2%** | **18/20 (two-sided p = 0.002)** |
| bootstrap off | +0.2% | p = 0.23 |
| 10 Newton steps → 1 | 0.0% | |
| ordered boosting on | 0.0% | |
| `boost_from_average` | 0.0% | |

On the same folds, CatBoost with its defaults was worse than miter's default: median +2.1%, 16/20
datasets (p = 0.017).

## Implementation (`exp/e10` commit `bb95448`, on branch `exp/e9`)

CatBoost (`greedy_tensor_search.cpp`, `tensor_search_helpers.cpp`) adds N(0, sd²) to the score of
every candidate split:
- sd = random_strength × RMS(gradients) × n / (n + exp(round × learning_rate));
- the noise is therefore full at the start and fades once round × lr exceeds log n (about 180
  rounds at n = 10,000, lr 0.05).

miter does the same with three differences:
1. **The noise is added on the scale of sqrt(gain + parent score)**, the analogue of CatBoost's
   score. It is divided by sqrt(mean hessian), because miter's gains use hessians where CatBoost's
   scores use sample weights.
2. **One draw per feature (axis and K1 splits), one for the oblique winner and one for the CTR
   winner, per level.** CatBoost draws per threshold, so here the noise changes mainly which
   feature is chosen, not which threshold.
3. **A counter-based RNG keyed by (random_state, tree, level, candidate)**, so results do not
   depend on the thread count. This is checked: identical predictions at 1 and 4 threads.

At `random_strength=0` (the default) all 62 reference model hashes are unchanged.

## Data

- **Confirmation:** E8's `conf` set (31 datasets: 19 general, 12 imbalanced binary).
  - It was used for E8's hypotheses (depth, learning rate, hessian bound), never for anything
    about split noise, and `RS1` is not tuned on it.
  - Its `D0` results are E8's. The build gives the same default models (62/62 hashes), so they are
    reused.
- **No harm:** the 32 held-out datasets, `D0` from E8 likewise.
- **Then:** TabArena.

Protocol as E8: 5 folds, early stopping 50 rounds on a validation split, one thread, at most 25,000
rows. Error is TabArena's: 1 − AUC for binary, log-loss for multiclass, RMSE / std for regression.

## Decision rules (E9's protocol)

- **Near zero:** a dataset whose error is below the threshold in both arms (1 − AUC < 0.005,
  log-loss < 0.01, RMSE/std < 0.01) is reported but not part of the decision.
- **Unchanged:** a dataset where the arm changes nothing is reported but not part of the decision.

`RS1` becomes the default only if all hold:

1. **Confirmation on `conf`**, over the changed datasets that are not near zero:
   - median relative error < 0;
   - one-sided Wilcoxon (better) p < 0.05;
   - worst ≤ +5%.
2. **Time:** total training time on `conf` ≤ 1.5× D0's. E8's D0 times were measured under a
   different machine load, so `D0` is re-timed on 5 datasets alongside `RS1` if the ratio is above
   1.2×. Time is reported, never a reason to pass.
3. **No harm on the 32 held-out datasets:** median ≤ +0.25%, one-sided Wilcoxon (worse) p ≥ 0.05,
   worst ≤ +5% (near-zero datasets reported separately).
4. **TabArena:** all 51 lite tasks, one configuration, against `DEF2`:
   - median ≤ +0.25% and one-sided Wilcoxon (worse) p ≥ 0.05;
   - Elo not lower than `DEF2`'s in the table with the GBDT baselines.

Results are reported whatever the outcome.

## Estimated time

`RS1` on 31 + 32 datasets × 5 folds, 3 shards: about 2 h. TabArena: 3–5 h.
