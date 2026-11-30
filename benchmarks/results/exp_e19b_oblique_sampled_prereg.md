# E19b pre-registration: the audit's fixes of the sampled oblique search

Written before any run on the confirmation set below. This is part b of E19 (part a:
`exp_e19_audit_prereg.md`). It tests the audit's three changes to the search for oblique splits on
a sample of rows. Part a could not test them, because they act only on nodes with more than
`oblique_sample_rows` = 65,536 rows, and part a used at most 25,000.

## The change: one arm, `E19B`, switch `MITER_EXP_E19B=1`

The three changes are tested together. They concern the same code path, and each one makes the
search on the sample agree with the full search:

1. **L2 scaled to the sample.** The sample's gradient and hessian sums are about `frac` = sample
   rows / node rows times the node's. `min_data_in_leaf` and `min_sum_hessian_in_leaf` are already
   multiplied by `frac`; now `lambda_l2` is too. Today L2 is relatively stronger on the sample than
   in the full search.
2. **Spread of the sample.** Today the sample takes every `stride`-th row. With the change it takes
   one row from each block of `stride` rows, at a fixed pseudo-random offset (a hash of the block
   number). The sample then cannot follow a period in the row order. The choice stays deterministic
   and does not depend on the thread count.
3. **A projection with one value but missing rows.** In the exact pass on all rows, such a
   projection is no longer dropped: missing rows can still be split from the rest, as the full
   search already allows.

With the switch off, the build is `main` (`2a677d8`), and all 62 reference model hashes are
identical. With it on, 6 of the 62 change; their configurations use small `oblique_sample_rows`.

## Development evidence (it motivates the test; it does not count)

On synthetic data (150,000 rows, 20 numeric features with 5% missing, regression, one thread,
96,000 training rows), the switch changed the model. The number of trees went from 813 to 772. One
fit took 24 s without the switch and 23 s with it.

## Confirmation set (chosen by rules, before any run)

The set was chosen by `benchmarks/select_e19b_set.py`, whose docstring holds the rules:
- active OpenML datasets not used before, by did, by name or by family
  (`benchmarks/e19b_seen.json`: E19's list plus E19's 16 datasets);
- one dataset per family;
- a single target;
- at least 110,000 rows after the loader, which keeps at most 150,000. Every training part
  (64% of the rows) therefore has more than 65,536 rows, so the sampled search runs at the root;
- at least 2 numeric features;
- the first 8 that pass, taken in random order with seed 192.

| did | dataset | task | rows used | training rows | features (numeric) |
|---:|---|---|---:|---:|---|
| 46696 | light_inferred | regression | 125249 | 80159 | 4 (3) |
| 46736 | methane_emissions_rice_crop | regression | 138658 | 88740 | 16 (6) |
| 41708 | FOREX_eurchf-minute-Close | binary | 150000 | 96000 | 11 (10) |
| 46697 | opensubtitles_inferred | regression | 150000 | 96000 | 4 (3) |
| 47039 | criteo-uplift-balanced | multiclass (4) | 150000 | 96000 | 13 (12) |
| 42080 | federal_election | regression | 150000 | 96000 | 20 (4) |
| 43044 | drug-directory | multiclass (7) | 120215 | 76937 | 19 (3) |
| 156 | RandomRBF_0_0 | multiclass (5) | 150000 | 96000 | 10 (10) |

The selection rejected 39 candidates:
- 33 had no single target;
- 4 could not be downloaded: BNP_Paribas_Cardif_Claims_Management, Klaverjas2018,
  public_procurement, bot-iot-all-features;
- 2 failed to load: Uber_Ride_Analytics, codrna.

OpenML was reached at `https://openml.org/api/v1/xml`, because `www.openml.org` currently serves a
certificate for `openml.org` only. The runner uses the same address (`MITER_OPENML_SERVER`).

## Protocol

The protocol is E9's, as implemented in `benchmarks/bench_exp_e19b.py`, except that up to 150,000
rows are used:
- 5 folds;
- early stopping with the estimator's default of 50 rounds, on a validation split;
- one thread.

The arms are `BASE` (switch unset) and `E19B` (switch set). The runner refuses an arm with the wrong
switch state. The build is branch `exp/e19b-oblique` at the commit that adds this file.

The error measure is TabArena's:
- binary tasks: 1 − AUC;
- multiclass tasks: log-loss;
- regression tasks: RMSE / std.

Unchanged and near-zero datasets are defined as in E18 and E19, reported, and left out of the
decision.

## Decision rule (consistency fix: non-inferiority, as E19's H4)

`E19B` is adopted, without the switch, only if all of these hold:

1. **Confirmation**, over the changed datasets that are not near zero (at least 4, else the change
   is not adopted):
   - median relative error ≤ +0.1%;
   - worst dataset ≤ +2%;
   - total training time ≤ 1.2× `BASE`'s.
2. **TabArena** (all 51 lite tasks, one configuration, early stopping "adaptive"):
   - First the switch becomes library code. Arm `LIB` (no switch) must reproduce `E19B` bit for bit
     on the 8 datasets.
   - The comparison is against the cached run of the current default (variant `E18`).
   - The rules are as in E19:
     - median relative error ≤ +0.25%;
     - one-sided Wilcoxon (worse) p ≥ 0.05;
     - Elo not lower than `E18`'s in the table with the GBDT baselines.
   - Only tasks with more than 65,536 rows in a bagged fit can change.

If the change is not adopted, the switch is removed. Results are reported whatever the outcome.

## Estimated time

- One fit with 77,000–96,000 training rows takes about 0.5–1 min with one thread.
- The run is 2 arms × 8 datasets × 5 folds = 80 fits, on 4 shards: about 30–45 minutes.
- TabArena, if the change passes: about 30 minutes.
