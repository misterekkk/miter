# E13 pre-registration: data-dependent defaults, a hand-written rule against a learnt tree

Written before any run on the confirmation set below. Two rules are tested against the current
default; Bonferroni over the two (α = 0.025 each).

## Rules (frozen; `benchmarks/bench_exp_e13c.py`, `rule_hand` and `rule_tree`)

Inputs, from the training data of a fold: task kind, training rows n, numeric features, categorical
features, classes K. Configurations are those of the development run (`bench_exp_e13.py`, `ARMS`).

**Rule H (hand-written from the development run's stable segments):**
1. multiclass: `multiclass_residual_hessian=True`; with K ≥ 10 also `multiclass_shared_tree=1`;
2. binary or regression with ≥ 1 categorical and ≥ 1 numeric feature and n < 1600:
   `max_depth=4, max_ctr_complexity=2, ctr_min_cardinality=0, max_cat_to_onehot=2`;
3. otherwise the default.

The numeric-feature condition keeps the CTR combinations away from all-categorical data, where
the development run had its worst losses (car +190% to +410%, tic-tac-toe 0.0003 → 0.0072).

**Rule T (the tree learnt by `rule_e13.py` with its defaults: depth 3, 8 datasets per leaf, margin
0.25%, on the 118 development datasets not near zero):**
- K ≤ 3 (regression counts as K = 0; binary; three classes):
  - log10 n ≤ 3.1995: `max_depth=4` + CTR combinations on every categorical (as H.2), if any categorical;
  - else `max_ctr_complexity=2`, if any categorical;
- 4 ≤ K ≤ 9: log10 n ≤ 3.3329: residual hessian; else `min_sum_hessian_in_leaf=0.1`;
- K ≥ 10: `multiclass_shared_tree=1`.

## Evidence so far (development run, seen data; it motivates the test, it does not count)

`notes/E13_rule_dev_2026-11-29.txt`, 134 datasets:
- rule T scored leave-one-dataset-out: mean −0.79%, median 0.00%, 44 wins / 31 losses; unstable
  in its settings (mean +2.09% with 12 datasets per leaf, +2.69% at depth 2);
- rule H on the same data (in sample, so optimistic): 33/51 wins, median −0.80%;
- segments: multiclass K ≥ 10 with the shared tree 8/9 wins, median −4%; residual hessian 20/29;
  small binary/regression with categoricals, depth 4 + combinations 14/20, median −2.3%.

## Confirmation set (chosen by rules, before any run)

`benchmarks/select_e13_set.py`:
1. active OpenML datasets, 500 ≤ n ≤ 2,000,000, at most 2000 features; no BNG;
2. not seen before: TabArena, every earlier miter benchmark script (names, with containment of 5+
   characters), and the E13 development pool (dids);
3. one per name family, lowest did;
4. a single default target;
5. four strata, from the loaded data (at most 25,000 rows; n = first fold's training part), the 5
   CV folds can be built:
   - A: multiclass, K ≥ 10;
   - B: multiclass, 3 ≤ K ≤ 9;
   - C: binary or regression, ≥ 1 categorical and ≥ 1 numeric feature, n < 1600;
   - D: binary or regression, ≥ 1 categorical and ≥ 1 numeric feature, n ≥ 1600;
6. candidates in a random order (seed 13), 12 per stratum.

Result: 48 datasets, 83 rejected (58 without a single default target; reasons in the script output).

| stratum | did | dataset | task | rows used | n_train | numeric + categorical | K |
|---|---:|---|---|---:|---:|---|---:|
| A | 14 | mfeat-fourier | multiclass | 2000 | 1280 | 76 + 0 | 10 |
| A | 154 | LED(50000) | multiclass | 25000 | 16000 | 0 + 24 | 10 |
| A | 184 | kropt | multiclass | 25000 | 16000 | 0 + 6 | 18 |
| A | 279 | meta_stream_intervals.arff | multiclass | 25000 | 16000 | 74 + 0 | 11 |
| A | 1459 | artificial-characters | multiclass | 10218 | 6539 | 7 + 0 | 10 |
| A | 1483 | ldpa | multiclass | 25000 | 16000 | 5 + 2 | 11 |
| A | 1515 | micro-mass | multiclass | 571 | 364 | 1300 + 0 | 20 |
| A | 40923 | Devnagari-Script | multiclass | 25000 | 16000 | 1024 + 0 | 46 |
| A | 42396 | aloi | multiclass | 25000 | 16000 | 128 + 0 | 1000 |
| A | 46173 | King-rook-vs-King | multiclass | 25000 | 16000 | 0 + 6 | 18 |
| A | 46372 | Multiclass_Classification_for_Corporate_Credit_Ratings | multiclass | 5000 | 3200 | 7 + 0 | 10 |
| A | 47158 | Afro_Mnist_Dataset | multiclass | 25000 | 16000 | 784 + 0 | 10 |
| B | 155 | pokerhand | multiclass | 25000 | 16000 | 5 + 5 | 8 |
| B | 679 | rmftsa_sleepdata | multiclass | 1024 | 655 | 2 + 0 | 4 |
| B | 1548 | autoUniv-au4-2500 | multiclass | 2500 | 1600 | 58 + 42 | 3 |
| B | 40474 | thyroid-allbp | multiclass | 2800 | 1792 | 6 + 20 | 5 |
| B | 40708 | allrep | multiclass | 3772 | 2413 | 6 + 23 | 4 |
| B | 40997 | jungle_chess_2pcs_endgame_panther_lion | multiclass | 4704 | 3010 | 20 + 26 | 3 |
| B | 41164 | fabert | multiclass | 8237 | 5271 | 800 + 0 | 7 |
| B | 41972 | Indian_pines | multiclass | 9144 | 5852 | 220 + 0 | 8 |
| B | 44513 | dilbert_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | multiclass | 2000 | 1280 | 100 + 0 | 5 |
| B | 45579 | Microsoft | multiclass | 25000 | 16000 | 136 + 0 | 5 |
| B | 46382 | company_quality_and_valuation_finance | multiclass | 719 | 460 | 9 + 1 | 6 |
| B | 46481 | Financial-Risk-Assessment | multiclass | 15000 | 9600 | 10 + 9 | 3 |
| C | 534 | cps_85_wages | regression | 534 | 341 | 3 + 7 |  |
| C | 987 | collins | binary | 500 | 320 | 20 + 2 | 2 |
| C | 40945 | Titanic | binary | 1309 | 837 | 6 + 7 | 2 |
| C | 41187 | mauna-loa-atmospheric-co2 | regression | 2225 | 1424 | 5 + 1 |  |
| C | 41700 | CPMP-2015-regression | regression | 2108 | 1348 | 23 + 3 |  |
| C | 44448 | rl_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 5 + 7 | 2 |
| C | 44758 | kick_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 14 + 18 | 2 |
| C | 46116 | German-Credit-Risk-with-Target | binary | 1000 | 640 | 4 + 5 | 2 |
| C | 46153 | uis | regression | 575 | 368 | 12 + 1 |  |
| C | 46289 | medical_cost | regression | 1338 | 856 | 2 + 4 |  |
| C | 46946 | NHANES_age | regression | 2278 | 1457 | 4 + 3 |  |
| C | 47176 | cat_adoption | regression | 2257 | 1444 | 15 + 4 |  |
| D | 344 | mv | regression | 25000 | 16000 | 7 + 3 |  |
| D | 40536 | SpeedDating | binary | 8378 | 5361 | 59 + 61 | 2 |
| D | 42545 | stock_fardamento02 | regression | 6277 | 4016 | 5 + 1 |  |
| D | 43090 | 30mlday | regression | 25000 | 16000 | 14 + 10 |  |
| D | 45080 | autos | regression | 25000 | 16000 | 15 + 10 |  |
| D | 46147 | child | regression | 25000 | 16000 | 2 + 3 |  |
| D | 46161 | flchain | regression | 4000 | 2560 | 5 + 3 |  |
| D | 46281 | insurance_company | binary | 9822 | 6285 | 23 + 62 | 2 |
| D | 46297 | seoul_bike_sharing_demand | regression | 8760 | 5606 | 9 + 4 |  |
| D | 46730 | reddit_opinion_climate_change | regression | 25000 | 16000 | 13 + 10 |  |
| D | 47245 | EpistasisBench | regression | 25000 | 16000 | 6 + 5 |  |
| D | 47287 | medicaid-dental-paid-by-state-2018-2024 | regression | 20487 | 13111 | 7 + 6 |  |

Notes: the `*_seed_0_nrows_2000_*` datasets are OpenML subsamples; the rules keep them and they are not removed by hand. aloi has 1000 classes, so the default grows 1000 trees per round (see the time limit in the protocol).

## Protocol

As E8/E9: 5 folds, early stopping 50 rounds on a validation split, one thread, at most 25,000 rows.
Each rule's choice is made per fold, from that fold's training part. Build: branch `exp/e13` at the
commit that adds this file. Error is TabArena's: 1 − AUC (binary), log-loss (multiclass),
RMSE / std (regression).

Time limit: a dataset whose 5 folds are not all done in every configuration a rule picks 8 hours after the start is reported as not completed and left out of the decision.

Exclusions, as in E9: a dataset is *near zero* when its error is below the threshold (1 − AUC <
0.005, log-loss < 0.01, RMSE/std < 0.01) in both D0 and the rule; a dataset is *unchanged* for a
rule when the rule's error equals D0's in every fold. Both are reported and not part of that
rule's decision.

## Decision rules

A rule passes only if all hold:

1. **Confirmation**, over its changed datasets that are not near zero: median relative error < 0;
   one-sided Wilcoxon (better) p < 0.025; worst dataset ≤ +5%. Fewer than 6 such datasets fails.
2. **Time**, over its changed datasets: training time per tree ≤ 1.5× D0's, total ≤ 3× D0's.
3. **TabArena** (run only for a rule that passes 1 and 2): all 51 lite tasks against the cached
   default `DEF2`: median relative error ≤ +0.25% and one-sided Wilcoxon (worse) p ≥ 0.05; Elo not
   lower than `DEF2`'s in the table with the GBDT baselines.

If both pass 1 and 2, the one with the lower mean relative error over the datasets either rule
changes (not near zero) goes to TabArena; within 0.25 percentage points, rule H (simpler). The
comparison H vs T (paired, two-sided Wilcoxon) is reported whatever the outcome.

Results are reported whatever the outcome.

## Estimated time

48 datasets × 5 folds × at most 3 configurations, 7 shards: about 1–2 h. TabArena: 3–5 h.
