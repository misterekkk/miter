# E9 pre-registration: native CTR above 16 categories by default

Written before any run on the confirmation set below. One hypothesis, one candidate, so no
multiplicity correction.

## Hypothesis

Native CTR splits on categorical features with more than 16 categories improve the default:
`max_ctr_complexity=1, ctr_n_permutations=4, ctr_min_cardinality=16`, arm `CTR_K16`, frozen as it was
in E8. Features with 16 or fewer categories stay with the K1 splits. Combinations are excluded,
since E7 found that they hurt.

## Evidence so far (seen data; it motivates the test, it does not count)

- **E8 `ctr_conf`** (5 datasets):
  - median −12.1%, 4/5 wins, worst +0.83%;
  - musk −99%, open_payments −43%, RelevantImagesDatasetTEST −12%;
  - failed only E8's time rule (total 1.57× against 1.5×). Most of the extra time is more trees
    before early stopping, because the model keeps improving (musk 2847 → 4076 trees);
    open_payments is the exception (6.2×).
- **E8 held-out 32:** median 0.00%, Wilcoxon (worse) p 0.812, worst +4.58% (cylinder-bands).
- **E7:** with CTR on all categorical features, datasets with few categories gained nothing
  (median 0) and the worst was +9.5%. This is why there is a threshold.

## Confirmation set (chosen by rules, before any run)

`benchmarks/select_e9_set.py` applies:
1. active OpenML datasets, 500 ≤ n ≤ 2,000,000, at most 2000 features, MaxNominalAttDistinctValues > 16;
2. not seen before: TabArena and every earlier miter benchmark script, including derivatives by
   name containment (5+ characters); no BNG;
3. one per name family (first token), lowest did;
4. a single default target;
5. after the shared loader (at most 25,000 rows), at least one categorical feature with
   17 ≤ categories ≤ n/2, and the 5 CV folds can be built.

Result: 15 datasets, 24 rejected (reasons in the script output).

| did | dataset | task | rows used | features (categorical) | largest category count |
|---:|---|---|---:|---|---:|
| 378 | ipums_la_99-small | multiclass (7) | 8844 | 60 (60) | 3890 |
| 470 | profb | binary | 672 | 9 (4) | 28 |
| 482 | arsenic-male-bladder | regression | 559 | 4 (1) | 43 |
| 563 | kdd_el_nino-small | regression | 782 | 8 (2) | 59 |
| 565 | water-treatment | regression | 527 | 36 (15) | 229 |
| 566 | meta | regression | 528 | 21 (2) | 24 |
| 1037 | ada_prior | binary | 4562 | 14 (8) | 39 |
| 1114 | KDDCup09_upselling | binary | 25000 | 230 (56) | 9576 |
| 1169 | airlines | binary | 25000 | 7 (4) | 286 |
| 1235 | Agrawal1 | binary | 25000 | 9 (3) | 20 |
| 1414 | Kaggle_bike_sharing_demand_challange | regression | 10886 | 10 (6) | 24 |
| 6331 | LoanDefaultPrediction | regression | 25000 | 770 (6) | 64 |
| 42132 | Traffic_violations | multiclass (4) | 25000 | 42 (38) | 2793 |
| 42160 | la_crimes | regression | 25000 | 25 (14) | 9586 |
| 42206 | porto-seguro | binary | 25000 | 37 (25) | 104 |

Note: KDDCup09_upselling shares its features with TabArena's kddcup09_appetency but has a different
target. The rules keep it, and it is not removed by hand.

## Protocol

As E8 (`bench_exp_e8.py`):
- 5 folds; early stopping 50 rounds on a validation split; one thread; at most 25,000 rows;
- arms `D0` (current default) and `CTR_K16`;
- runner `benchmarks/bench_exp_e9.py`, build: branch `exp/e9` at the commit that adds this file.

The `min_sum_hessian_in_leaf` fix (branch `fix/min-hessian`) is not in this build. It changes none
of the 62 reference model hashes, and both arms would get it alike.

Error is TabArena's: 1 − AUC for binary tasks, log-loss for multiclass, RMSE / std for regression.

**Changes from E8's protocol, all fixed here before the data are seen:**
- **Near zero:** a dataset whose error is below the threshold in both arms (1 − AUC < 0.005,
  log-loss < 0.01, RMSE/std < 0.01) is reported but not part of the decision. Relative changes
  there are a handful of rows (E8 summary).
- **Changed datasets:** a dataset where `CTR_K16` gives the same error in every fold is unchanged.
  It is reported and not part of the decision.
- **Per dataset**, reported alongside: the absolute change and the number of folds in which
  `CTR_K16` is better.
- **Time:** per tree and in total.

## Decision rules

`CTR_K16` becomes the default only if all hold:

1. **Confirmation**, over the changed datasets that are not near zero:
   - median relative error < 0;
   - one-sided Wilcoxon (better) p < 0.05;
   - worst dataset ≤ +5%.
   With fewer than 6 such datasets the test cannot reach p < 0.05, and the rule fails.
2. **Time:** training time per tree ≤ 1.5× D0's (summed over the set), and total training time
   ≤ 3× D0's.
3. **No harm on the 32 held-out datasets:** E8's run (seen), median ≤ +0.25%, Wilcoxon (worse)
   p ≥ 0.05, worst ≤ +5%. This is already met (above) and is not run again.
4. **TabArena:** all 51 lite tasks, single configuration, against the cached default `DEF2`:
   - median relative error ≤ +0.25% and one-sided Wilcoxon (worse) p ≥ 0.05;
   - Elo not lower than `DEF2`'s in the table with the GBDT baselines;
   - on the tasks with a categorical feature of more than 16 categories, median < 0.

Results are reported whatever the outcome.

## Estimated time

Two arms × 15 datasets × 5 folds, 3 shards: about 2–3 h. TabArena 51 tasks, one configuration:
about 3–5 h.
