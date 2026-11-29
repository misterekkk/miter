# E16 pre-registration: AutoGluon's adaptive early-stopping patience as the default

Written before any run on the confirmation set below. One hypothesis, one decision (α = 0.05).

## Hypothesis

`early_stopping_rounds="adaptive"` (arm `AGES`) improves the library default (`D0`, a fixed 50
rounds). Patience becomes AutoGluon's rule for its GBDTs: max(300 up to 10,000 training rows, else
max(20, 300·10,000/n); round(0.3 × best round + 20)).

## Evidence so far (seen data; it motivates the test, it does not count)

- **E15** (40 fresh datasets, `exp_e15_es_quantizer_summary.md`): 21 changed datasets not near zero,
  median −0.10%, 15 wins / 6 losses, worst +4.15%, one-sided p 0.044 (below 0.05 but above E15's
  Holm threshold 0.025); time 1.07× per tree, 1.81× in total.
- **TabArena lite, 51 tasks** (8-fold bagging, so each model's validation set is one eighth of its
  training data): 35 wins / 12 ties / 4 losses, median −0.32%, worst +0.32%, Elo +29.

E15 is a repeat-with-more-data motivation: the effect looked small and consistent, and the test was
short of datasets. The datasets of E15 are excluded below.

## Confirmation set (chosen by rules, before any run)

`benchmarks/select_e16_set.py`, run from `benchmarks/` of branch `exp/e13` (all earlier scripts):
the rules of E15's selector (active OpenML datasets, 500 ≤ n ≤ 2,000,000, at most 500 features and
30 classes, no BNG; unseen names and dids, now also E15's; one per family; a single finite target;
at most 25,000 rows, 5 CV folds, at least one numeric feature), with strata by task kind (binary,
multiclass, regression), random order with seed 16, 20 per stratum.

Result: 60 datasets (20 per stratum), 352 rejected (247 without a single default target; reasons in the script output).

| stratum | did | dataset | task | rows used | n_train | numeric + categorical | K |
|---|---:|---|---|---:|---:|---|---:|
| clf | 161 | SEA(50) | binary | 25000 | 16000 | 3 + 0 | 2 |
| clf | 451 | irish | binary | 500 | 320 | 2 + 3 | 2 |
| clf | 1443 | PizzaCutter1 | binary | 661 | 422 | 37 + 0 | 2 |
| clf | 1451 | PieChart1 | binary | 705 | 451 | 37 + 0 | 2 |
| clf | 1453 | PieChart3 | binary | 1077 | 688 | 37 + 0 | 2 |
| clf | 1471 | eeg-eye-state | binary | 14980 | 9587 | 14 + 0 | 2 |
| clf | 1547 | autoUniv-au1-1000 | binary | 1000 | 640 | 20 + 0 | 2 |
| clf | 40713 | dis | binary | 3772 | 2413 | 6 + 23 | 2 |
| clf | 43255 | 1StudentPerfromance | binary | 1000 | 640 | 3 + 4 | 2 |
| clf | 44382 | pol_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 26 + 0 | 2 |
| clf | 44488 | wilt_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 5 + 0 | 2 |
| clf | 44683 | christine_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 96 + 4 | 2 |
| clf | 44753 | riccardo_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | binary | 2000 | 1280 | 100 + 0 | 2 |
| clf | 45547 | Cardiovascular-Disease-dataset | binary | 25000 | 16000 | 5 + 6 | 2 |
| clf | 45549 | ATLAS-Higgs-Boson-Machine-Learning-Challenge-2014 | binary | 25000 | 16000 | 30 + 0 | 2 |
| clf | 45717 | bwin_amlb | binary | 530 | 339 | 11 + 2 | 2 |
| clf | 46567 | Financial_Indicators_US_Stocks | binary | 4392 | 2810 | 230 + 0 | 2 |
| clf | 46630 | Skin_Cancer_PAD-UFES-20 | binary | 2298 | 1470 | 5 + 20 | 2 |
| clf | 46682 | CodeXGLUE | binary | 25000 | 16000 | 1 + 4 | 2 |
| clf | 47151 | aztrees3 | binary | 5956 | 3811 | 21 + 0 | 2 |
| mc | 60 | waveform-5000 | multiclass | 5000 | 3200 | 40 + 0 | 3 |
| mc | 149 | CovPokElec | multiclass | 25000 | 16000 | 22 + 50 | 8 |
| mc | 150 | covertype | multiclass | 25000 | 16000 | 10 + 44 | 7 |
| mc | 153 | Hyperplane_10_1E-4 | multiclass | 25000 | 16000 | 10 + 0 | 2 |
| mc | 185 | baseball | multiclass | 1340 | 857 | 15 + 1 | 3 |
| mc | 377 | synthetic_control | multiclass | 600 | 384 | 60 + 0 | 6 |
| mc | 454 | analcatdata_halloffame | multiclass | 1340 | 857 | 15 + 1 | 3 |
| mc | 1503 | spoken-arabic-digit | multiclass | 25000 | 16000 | 14 + 0 | 10 |
| mc | 1509 | walking-activity | multiclass | 25000 | 16000 | 4 + 0 | 22 |
| mc | 40999 | jungle_chess_2pcs_endgame_elephant_elephant | multiclass | 2351 | 1504 | 20 + 26 | 2 |
| mc | 41082 | USPS | multiclass | 9298 | 5950 | 256 + 0 | 10 |
| mc | 42468 | hls4ml_lhc_jets_hlf | multiclass | 25000 | 16000 | 16 + 0 | 5 |
| mc | 44514 | dilbert_seed_1_nrows_2000_nclasses_10_ncols_100_stratify_True | multiclass | 2000 | 1280 | 100 + 0 | 5 |
| mc | 44698 | Fashion-MNIST_seed_0_nrows_2000_nclasses_10_ncols_100_stratify_True | multiclass | 2000 | 1280 | 100 + 0 | 10 |
| mc | 45548 | Otto-Group-Product-Classification-Challenge | multiclass | 25000 | 16000 | 93 + 0 | 9 |
| mc | 45927 | Products | multiclass | 25000 | 16000 | 2 + 1 | 5 |
| mc | 46505 | total_score | multiclass | 719 | 460 | 10 + 0 | 4 |
| mc | 46507 | Interest_Rate | multiclass | 25000 | 16000 | 12 + 0 | 3 |
| mc | 46944 | Mobile_Price | multiclass | 2000 | 1280 | 14 + 6 | 4 |
| mc | 47588 | marketing-income | multiclass | 8993 | 5755 | 12 + 1 | 9 |
| reg | 558 | bank32nh | regression | 8192 | 5242 | 32 + 0 |  |
| reg | 1584 | w4a | regression | 25000 | 16000 | 300 + 0 |  |
| reg | 1589 | svmguide3 | regression | 1243 | 795 | 22 + 0 |  |
| reg | 41506 | NewFuelCar | regression | 25000 | 16000 | 17 + 0 |  |
| reg | 42183 | dataset_sales | regression | 10738 | 6872 | 14 + 0 |  |
| reg | 43078 | Code_Smells_Blob | regression | 25000 | 16000 | 51 + 15 |  |
| reg | 43440 | Forest-Fire-Area | regression | 517 | 330 | 10 + 2 |  |
| reg | 43889 | law-school-admission-bianry | regression | 20800 | 13312 | 7 + 4 |  |
| reg | 43963 | CPS1988 | regression | 25000 | 16000 | 2 + 4 |  |
| reg | 45718 | 3D_Estimation_using_RSSI_of_WLAN_dataset | regression | 5760 | 3686 | 7 + 0 |  |
| reg | 46142 | metabric | regression | 1903 | 1217 | 10 + 0 |  |
| reg | 46145 | colrec | regression | 5578 | 3569 | 4 + 2 |  |
| reg | 46149 | dataFTR | regression | 2206 | 1411 | 3 + 0 |  |
| reg | 46283 | appliances_energy_prediction | regression | 19735 | 12630 | 27 + 0 |  |
| reg | 46672 | Year_Prediction_MSD | regression | 25000 | 16000 | 90 + 0 |  |
| reg | 46691 | md_gender_bias | regression | 2345 | 1500 | 3 + 3 |  |
| reg | 46695 | convai2_inferred | regression | 25000 | 16000 | 3 + 1 |  |
| reg | 46772 | munich-rent-index-1999 | regression | 3082 | 1972 | 4 + 4 |  |
| reg | 47177 | check_times | regression | 13626 | 8720 | 23 + 0 |  |
| reg | 48248 | food_calorie_searches_36_languages | regression | 3230 | 2067 | 1 + 4 |  |

A first selection run let through other versions of three E15 datasets (the names of E15's runner, on another branch, were not scanned). The selector was fixed to scan them and run again with the same seed before any experiment run; the list above is the second run's. Two datasets are near relatives of E15's under other names (`bwin_amlb` of `doa_bwin`, `aztrees3` of `aztrees4`); the name rules keep them and they are not removed by hand.

## Protocol

5 folds, one thread, at most 25,000 rows, arms `D0` and `AGES`, runner `benchmarks/bench_exp_e16.py`,
build: branch `feat/adaptive-es` at the commit that adds this file. Two validation protocols:

- **P20 (decides):** early stopping on a 20% validation split of each training part (E8/E9/E15);
- **P8 (reported, no decision):** the validation split is one eighth of the training part, as a bag
  child's out-of-fold part under TabArena's 8-fold bagging.

Error is TabArena's: 1 − AUC (binary), log-loss (multiclass), RMSE / std (regression).
Exclusions as in E15: near-zero and unchanged datasets are reported and left out of the decision.
Time limit: a dataset not done in both arms and both protocols 10 hours after the start is reported
and left out.

## Decision rules (on P20)

`AGES` becomes the default only if all hold:

1. **Confirmation**, over the changed datasets not near zero: median relative error < 0; one-sided
   Wilcoxon (better) p < 0.05; at most one dataset worse than +5% and none worse than +10% (E15,
   amendment 1). Fewer than 6 datasets fails.
2. **Time**, over the changed datasets: time per tree ≤ 1.2× D0's, total ≤ 4× D0's.
3. **TabArena** (seen, already run): median ≤ +0.25%, one-sided Wilcoxon (worse) p ≥ 0.05, Elo not
   lower than the current default's. Met; not run again.

Results are reported whatever the outcome, P8 included.

## Estimated time

60 datasets × 5 folds × 2 arms × 2 protocols, 9 shards: about 1 h.
