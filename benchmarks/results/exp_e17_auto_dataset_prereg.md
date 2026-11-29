# E17 pre-registration: quantizer="auto_dataset" as the default

Written before any run on the confirmation set below. One hypothesis, one decision (α = 0.05).

## Hypothesis

`quantizer="auto_dataset"` (arm `QDS`) improves the library default (`D0`, `quantizer="linear"`).
The rule, one choice per dataset from its training rows: every numeric feature gets quantile codes
when the median numeric feature has log1p(max(excess kurtosis, 0)) ≥ 3 (excess kurtosis ≥ about 19;
population moments over finite values, 0 below 64 values or for a constant column); otherwise all
keep linear codes. Implemented in `src/data/dataset.cpp` (`resolve_auto_dataset`), commit 6777f82.

## Evidence so far (seen data; it motivates the test, it does not count)

- **Exploratory trigger study** (`benchmarks/explore_quant_trigger.py`, 58 datasets: E15's 40 and
  `exp_quantizer_auto`'s 18 TabArena datasets; rank-transform prototype):
  - per-feature rules (current `auto`, kurtosis > 20, > 100, `auto` and kurtosis > 20): changed 26–34
    datasets, medians −0.30% to −0.04%, p 0.07–0.60;
  - the dataset rule (DS3, this hypothesis): 14 changed, median −1.44%, 8 wins / 6 losses, worst
    +4.70% (cpu_small), p 0.059; taiwanese −17%, polish −11%, APSFailure −3%, jm1 −3%.
- **C++ against the prototype:** the same decision on all 58 datasets; taiwanese −18.8% (prototype
  −17.3%), polish −11.1% (−10.8%), jm1 −1.4% (−3.0%).
- E15 (`quantizer="auto"`, per feature) failed: 8/11 on the datasets it changed.

The rule was chosen on seen data (TabArena datasets included), which is why it is tested here.

## Confirmation set (chosen by rules, before any run)

`benchmarks/select_e17_set.py`, run from `benchmarks/` of branch `exp/e13` (all earlier scripts): the
rules of E15's and E16's selectors (active OpenML datasets, 300 ≤ n ≤ 2,000,000, at most 2000
features and 30 classes, no BNG; unseen names, dids and families, now also E15's and E16's; one per
family, the family being the first name token without digits; a
single finite target; at most 25,000 rows, 5 CV folds, at least one numeric feature), with strata by
the rule under test on the first fold's training part: **H**, the rule fires; **N**, it does not.
Random order with seed 17, 30 per stratum (H: only 15 candidates qualified). Selecting by the frozen rule gives the test datasets the
rule changes (E15's lesson) and is not a choice of datasets by outcome.

Result: 45 datasets (15 H, 30 N), 704 rejected (475 without a single default target; reasons in the script output).

| stratum | did | dataset | task | rows used | n_train | numeric + categorical | K | median log1p(kurtosis) |
|---|---:|---|---|---:|---:|---|---:|---:|
| H | 30 | page-blocks | multiclass | 5473 | 3502 | 10 + 0 | 5 | 4.66 |
| H | 512 | balloon | regression | 2001 | 1280 | 1 + 0 |  | 3.05 |
| H | 1048 | jEdit_4.2_4.3 | binary | 369 | 236 | 8 + 0 | 2 | 3.241 |
| H | 1468 | cnae-9 | multiclass | 1080 | 691 | 856 + 0 | 9 | 5.422 |
| H | 4549 | Buzzinsocialmedia_Twitter | regression | 25000 | 16000 | 77 + 0 |  | 5.519 |
| H | 42164 | dating_profile | regression | 25000 | 16000 | 2 + 28 |  | 3.161 |
| H | 42876 | WorkersCompensation | regression | 25000 | 16000 | 7 + 6 |  | 3.325 |
| H | 43357 | Within-project-Defect-Prediction-for-Ansible | regression | 25000 | 16000 | 108 + 4 |  | 6.784 |
| H | 43471 | Candy-crush | regression | 16865 | 10793 | 2 + 2 |  | 5.547 |
| H | 44150 | VulNoneVul | regression | 5692 | 3642 | 16 + 0 |  | 3.175 |
| H | 44311 | Job_Profitability | regression | 14480 | 9267 | 28 + 1 |  | 4.951 |
| H | 46293 | ujiindoorloc_latitude | regression | 21048 | 13470 | 525 + 0 |  | 3.697 |
| H | 46301 | UNSW_NB15 | regression | 25000 | 16000 | 41 + 4 |  | 3.89 |
| H | 46634 | Santander_Customer_Satisfaction | regression | 25000 | 16000 | 370 + 0 |  | 5.101 |
| H | 46748 | coffee_distribution_across_94_counties | regression | 6016 | 3849 | 19 + 1 |  | 4.705 |
| N | 25 | colic | binary | 368 | 235 | 7 + 19 | 2 | 0.746 |
| N | 198 | delta_elevators | regression | 9517 | 6090 | 6 + 0 |  | 0.043 |
| N | 296 | Ailerons | regression | 13750 | 8800 | 40 + 0 |  | 2.066 |
| N | 511 | plasma_retinol | regression | 315 | 201 | 10 + 3 |  | 1.476 |
| N | 581 | fri_c3_500_25 | regression | 500 | 320 | 25 + 0 |  | 0.0 |
| N | 676 | disclosure_x_tampered | regression | 662 | 423 | 3 + 0 |  | 0.139 |
| N | 1028 | SWD | regression | 1000 | 640 | 10 + 0 |  | 0.0 |
| N | 1071 | mw1 | binary | 403 | 257 | 37 + 0 | 2 | 1.63 |
| N | 1436 | german.numer | regression | 1000 | 640 | 24 + 0 |  | 0.466 |
| N | 1482 | leaf | multiclass | 340 | 217 | 15 + 0 | 30 | 1.024 |
| N | 1498 | sa-heart | binary | 462 | 295 | 8 + 1 | 2 | 1.141 |
| N | 1508 | user-knowledge | multiclass | 403 | 257 | 5 + 0 | 5 | 0.0 |
| N | 23516 | debutanizer | regression | 2394 | 1532 | 7 + 0 |  | 1.07 |
| N | 40601 | RAM_price | regression | 333 | 212 | 1 + 0 |  | 0.549 |
| N | 40665 | clean1 | binary | 476 | 304 | 168 + 0 | 2 | 0.0 |
| N | 40978 | Internet-Advertisements | binary | 3279 | 2098 | 3 + 1555 | 2 | 2.117 |
| N | 41523 | test_dataset | regression | 15547 | 9949 | 60 + 0 |  | 1.809 |
| N | 42352 | UCI-student-performance-mat | regression | 395 | 252 | 15 + 17 |  | 0.0 |
| N | 42464 | Waterstress | regression | 1188 | 760 | 22 + 0 |  | 0.447 |
| N | 42821 | NASA_PHM2008 | regression | 25000 | 16000 | 21 + 0 |  | 0.0 |
| N | 43926 | ames_housing | regression | 2930 | 1875 | 34 + 46 |  | 1.255 |
| N | 44748 | guillermo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 100 + 0 | 2 | 2.157 |
| N | 46130 | aids.id | regression | 467 | 298 | 2 + 4 |  | 0.0 |
| N | 46135 | Cancer_Drug_Response | regression | 475 | 304 | 697 + 0 |  | 0.585 |
| N | 46164 | nafld1 | regression | 12588 | 8056 | 5 + 1 |  | 0.562 |
| N | 46171 | tumor | regression | 776 | 496 | 7 + 1 |  | 0.0 |
| N | 46172 | bladder0 | regression | 397 | 253 | 3 + 1 |  | 0.0 |
| N | 46284 | bengaluru_real_estate_price | regression | 13320 | 8524 | 3 + 4 |  | 2.519 |
| N | 47013 | TRS_SCZ | regression | 10000 | 6400 | 24 + 2 |  | 0.0 |
| N | 48185 | TabClustPFN-openml-16-v1-6c4e5550 | multiclass | 1000 | 640 | 64 + 0 | 10 | 0.0 |

Selection history, all before any experiment run: (1) the first run took 12 numbered LibSVM subsamples (a3a–a8a, w1a–w8a) into H as separate families; rule 3 was changed to drop digits from the first name token and to exclude the families of datasets seen in earlier scripts (E15 had a9a and w5a). (2) The second run found only 13 H datasets (the candidates ran out); rule 1 was widened from 500 rows and 500 features to 300 rows and 2000 features (E9's limit). The list above is the third run's, same seed.

## Protocol

As E15/E16 P20: 5 folds; early stopping on a 20% validation split of each training part (fixed 50
rounds, the library default); one thread; at most 25,000 rows; arms `D0` and `QDS`; runner
`benchmarks/bench_exp_e17.py`, build: branch `feat/adaptive-es` at the commit that adds this file.
Error is TabArena's: 1 − AUC (binary), log-loss (multiclass), RMSE / std (regression). Near-zero and
unchanged datasets are reported and left out of the decision. Time limit: 10 hours.

## Decision rules

`QDS` becomes the default only if all hold:

1. **Confirmation**, over the changed datasets not near zero: median relative error < 0; one-sided
   Wilcoxon (better) p < 0.05; at most one dataset worse than +5% and none worse than +10%. Fewer
   than 6 datasets fails.
2. **No change where it should not act:** on stratum N, at most 3 of 30 datasets changed (the rule
   is decided per fold, so a dataset near the threshold can flip on another fold); any change there
   is reported.
3. **Time**, over the changed datasets: time per tree ≤ 1.2× D0's, total ≤ 1.5×.
4. **TabArena** (not yet run for this rule; run only if 1–3 pass): all 51 lite tasks with the current
   adapter (AutoGluon's patience), against the adapter's default: median relative error ≤ +0.25%,
   one-sided Wilcoxon (worse) p ≥ 0.05, Elo not lower.

Results are reported whatever the outcome.

## Estimated time

60 datasets × 5 folds × 2 arms, 9 shards: under 1 h.
