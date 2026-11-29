# E15 pre-registration: AutoGluon's early-stopping patience and the adaptive quantizer as defaults

Written before any run on the confirmation set below. Two hypotheses, Holm over the two (m = 2);
the combination is decided by rule 3.

## Hypotheses

- **H_A:** `early_stopping_rounds="adaptive"` (arm `AGES`) improves the default. Patience becomes
  AutoGluon's rule for its GBDTs: max(300 up to 10,000 training rows, else max(20, 300·10,000/n);
  round(0.3 × best round + 20)), instead of a fixed 50 rounds.
- **H_Q:** `quantizer="auto"` (arm `QAUTO`) improves the default. Numeric features on which a
  sixteenth of the training rows spans fewer than 32 of the 65,534 linear codes get quantile codes.

`BOTH` combines the two.

## Evidence so far (seen data; it motivates the test, it does not count)

- **TabArena, 51 lite tasks, against the current default (`E9_CTR_K16`), exploratory runs of
  2026-11-29** (`tabarena_speedup_{def_ages,q_auto,ages_qauto}_51_summary.md`):

  | variant | wins / ties / losses | median | mean | worst | time (total) | Elo, full pool (CatBoost default 1339) |
  |---|---|---:|---:|---:|---:|---:|
  | current default | | | | | | 1312.9 |
  | AGES | 35 / 12 / 4 | −0.32% | −0.69% | +0.32% | 2.92× | 1342.3 |
  | QAUTO | 16 / 28 / 7 | 0.00% | −0.94% | +0.59% | 1.92× | 1335.0 |
  | BOTH | 36 / 10 / 5 | −0.59% | −1.47% | +0.49% | 3.68× | 1363.9 |

- **Bankruptcy diagnosis** (TabArena data, 9 splits): `quantizer="quantile"` polish −11.5% (9/9),
  taiwanese −12.2% (8/9); `auto` −10.1% / −11.6%. Learning-rate, regularisation and stopping variants
  did not close these gaps.
- **`exp_quantizer_auto`** (earlier, failed): on 16 fresh datasets only 6 had a feature that
  switches; symmetric trees median −0.19% there, p 0.06, worst +0.12%. It failed for want of
  datasets the option changes. This is why the set below has a stratum of such datasets.

## Confirmation set (chosen by rules, before any run)

`benchmarks/select_e15_set.py`, run from `benchmarks/` of branch `exp/e13` (all earlier scripts):
1. active OpenML datasets, 500 ≤ n ≤ 2,000,000, at most 500 features, at most 30 classes; no BNG;
2. not seen before: TabArena, every earlier miter benchmark script (names, containment of 5+
   characters), and the E13 development and confirmation pools (dids);
3. one per name family, lowest did;
4. a single default target (finite for regression);
5. at most 25,000 rows after the shared loader, the 5 CV folds can be built, at least one numeric
   feature;
6. strata, from the first fold's training part: **T**, at least one numeric feature on which
   `quantizer="auto"` switches (the rule of `src/data/quantizer.cpp`, re-implemented in the script);
   **G**, none;
7. random order (seed 15), 20 per stratum.

Result: 40 datasets (20 T, 20 G), 176 rejected (129 without a single default target; reasons in the script output).

| stratum | did | dataset | task | rows used | n_train | numeric + categorical | K | features `auto` switches |
|---|---:|---|---|---:|---:|---|---:|---:|
| T | 227 | cpu_small | regression | 8192 | 5242 | 12 + 0 |  | 1 |
| T | 311 | oil_spill | binary | 937 | 599 | 49 + 0 | 2 | 4 |
| T | 312 | scene | binary | 2407 | 1540 | 294 + 5 | 2 | 21 |
| T | 405 | mtp | regression | 4450 | 2848 | 202 + 0 |  | 13 |
| T | 1050 | pc3 | binary | 1563 | 1000 | 37 + 0 | 2 | 2 |
| T | 1444 | PizzaCutter3 | binary | 1043 | 667 | 37 + 0 | 2 | 5 |
| T | 4154 | CreditCardSubset | binary | 14240 | 9113 | 30 + 0 | 2 | 1 |
| T | 41704 | ASP-POTASSCO-regression | regression | 14234 | 9109 | 139 + 3 |  | 51 |
| T | 43180 | IEEE80211aa-GATS | regression | 4046 | 2588 | 32 + 1 |  | 4 |
| T | 45037 | BitcoinHeist_Ransomware | binary | 24780 | 15859 | 7 + 0 | 2 | 4 |
| T | 45081 | Tallo | regression | 25000 | 16000 | 8 + 4 |  | 1 |
| T | 45108 | DutchTwitterDataset | regression | 25000 | 16000 | 18 + 1 |  | 5 |
| T | 45711 | doa_bwin | binary | 530 | 339 | 11 + 2 | 2 | 3 |
| T | 45744 | CookbookReviews | regression | 18182 | 11636 | 8 + 5 |  | 1 |
| T | 46288 | kegg_metabolic_directed | regression | 25000 | 16000 | 22 + 0 |  | 2 |
| T | 46442 | Success-Rates-2 | multiclass | 2159 | 1381 | 24 + 38 | 6 | 4 |
| T | 46663 | bookprice_prediction | regression | 4989 | 3192 | 2 + 6 |  | 1 |
| T | 46677 | physionet_sepsis | regression | 25000 | 16000 | 43 + 0 |  | 3 |
| T | 46787 | Sberbank_Russian_Housing_Market | regression | 25000 | 16000 | 275 + 16 |  | 5 |
| T | 47152 | aztrees4 | binary | 5956 | 3811 | 21 + 0 | 2 | 4 |
| G | 152 | Hyperplane_10_1E-3 | multiclass | 25000 | 16000 | 10 + 0 | 2 | 0 |
| G | 225 | puma8NH | regression | 8192 | 5242 | 8 + 0 |  | 0 |
| G | 308 | puma32H | regression | 8192 | 5242 | 32 + 0 |  | 0 |
| G | 529 | pollen | regression | 3848 | 2462 | 4 + 0 |  | 0 |
| G | 666 | rmftsa_ladata | regression | 508 | 324 | 10 + 0 |  | 0 |
| G | 703 | chscase_foot | regression | 526 | 336 | 3 + 2 |  | 0 |
| G | 1120 | MagicTelescope | binary | 19020 | 12172 | 10 + 0 | 2 | 0 |
| G | 1430 | a9a | regression | 25000 | 16000 | 123 + 0 |  | 0 |
| G | 1466 | cardiotocography | multiclass | 2126 | 1360 | 35 + 0 | 10 | 0 |
| G | 1496 | ringnorm | binary | 7400 | 4736 | 20 + 0 | 2 | 0 |
| G | 1507 | twonorm | binary | 7400 | 4736 | 20 + 0 | 2 | 0 |
| G | 1585 | w5a | regression | 25000 | 16000 | 300 + 0 |  | 0 |
| G | 40922 | Run_or_walk_information | binary | 25000 | 16000 | 6 + 0 | 2 | 0 |
| G | 42344 | sf-police-incidents | binary | 25000 | 16000 | 1 + 5 | 2 | 0 |
| G | 44269 | turing_binary | regression | 10000 | 6400 | 20 + 2 |  | 0 |
| G | 44793 | ECG5000 | regression | 4998 | 3198 | 140 + 0 |  | 0 |
| G | 46167 | hdfail | regression | 25000 | 16000 | 5 + 1 |  | 0 |
| G | 46280 | blastchar | binary | 7043 | 4507 | 3 + 16 | 2 | 0 |
| G | 46726 | climate_change_impact_on_agriculture_2024 | regression | 10000 | 6400 | 10 + 4 |  | 0 |
| G | 47107 | bkd1kmc1 | regression | 1797 | 1149 | 64 + 0 |  | 0 |

The task kind follows rule 4 (OpenML's target type), so a nominal target with two classes present is multiclass here, and a numeric 0/1 target is regression; the rules keep them and nothing is changed by hand.

## Protocol

As E8/E9: 5 folds; early stopping on a 20% validation split of each training part; one thread; at
most 25,000 rows; arms `D0` (current default), `AGES`, `QAUTO`, `BOTH`. Runner
`benchmarks/bench_exp_e15.py`, build: branch `feat/adaptive-es` at the commit that adds this file.
Multiclass probabilities are mapped to all classes of the task, so a class missing from a training
fold does not break the metric (it did in E13).

Error is TabArena's: 1 − AUC (binary), log-loss (multiclass), RMSE / std (regression).
Exclusions as in E9/E13: *near zero* (below 1 − AUC 0.005, log-loss 0.01, RMSE/std 0.01 in both
arms) and *unchanged* (identical error in every fold) datasets are reported and left out of a
decision. Time limit: a dataset whose 5 folds are not done in all four arms 10 hours after the start
is reported as not completed and left out.

## Decision rules

For `AGES` and `QAUTO` separately (Holm, m = 2: the smaller p must be < 0.025, the larger < 0.05):

1. **Confirmation** over its changed datasets not near zero: median relative error < 0; one-sided
   Wilcoxon (better) p below its Holm threshold; worst dataset ≤ +5%. Fewer than 6 datasets fails.
2. **Time**, over its changed datasets: time per tree ≤ 1.2× D0's. Total time ≤ 4× for `AGES`
   (more trees is how the option works; TabArena showed 2.9×, which is seen data) and ≤ 2× for
   `QAUTO`.

3. **Combination**, only if both pass 1 and 2: `BOTH` becomes the default if, over its changed
   datasets not near zero, its median relative error against D0 is < 0, its worst is ≤ +5%, and its
   median against each single arm is ≤ 0. Otherwise the single arm with the lower median against D0
   is adopted.

4. **TabArena** (seen; already run, reported above): median ≤ +0.25%, one-sided Wilcoxon (worse)
   p ≥ 0.05 and Elo not lower than the current default's. Met by all three; not run again.

If only one arm passes 1 and 2, it alone is adopted. Results are reported whatever the outcome.

## Estimated time

40 datasets × 5 folds × 4 arms, 7–10 shards; `AGES` and `BOTH` train longer: about 3–6 h.
