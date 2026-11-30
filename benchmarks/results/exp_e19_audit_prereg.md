# E19 pre-registration: the audit's model-changing fixes (part a)

Written before any run on the confirmation set below. An external audit of the code proposed
several changes that alter trained models. The changes that leave every model unchanged are
already merged (`fix/audit-safety`). This experiment decides on four of the rest, each on its own
pair of arms. There is no multiplicity correction: each decision is about a separate, independent
piece of code.

Not part of this experiment:
- **Sampled oblique search** (λ scaled with the sample fraction, spread of the sampled rows,
  missing-value count of a constant projection). That path runs only on nodes with more than
  `oblique_sample_rows` = 65,536 rows, which never happens under this protocol (at most 25,000
  rows). It will be tested separately (E19b) on larger data.
- **Rows with weight 0.** These will be dropped before training, as the documentation promises.
  Without sample weights, which is the case in every benchmark, the change does nothing. It ships
  as a fix with a test.
- **Feature importances counted once per tree level.** This affects reporting only. Models are
  unchanged.

## Hypotheses (each arm is an environment switch on the same build; switches off = `main`)

- **H1, `EXACT_BINS` vs `BASE`.** A numeric feature with at most `max_bin` distinct values (after
  the 16-bit quantizer) gets one bin per value, with edges at the midpoints. Today the quantile
  edges can merge rare values into a neighbouring bin.
- **H2, `CAT_FB` vs `BASE`.** A categorical split currently treats categories with fewer than
  `min_data_per_group` (100) rows in the node as one "rare" group. When that leaves fewer than two
  groups, the split is skipped. The fix retries with the threshold lowered first to
  `min_data_in_leaf`, then to 1. It applies to both learners.
- **H3, `CAT_FB_ENC` vs `CAT_FB`.** The encoder keeps a category only if it has at least
  `min(min_data_per_group, max(1, n // 20))` training rows, instead of `min_data_per_group`. This
  matters only on training sets below 2000 rows.
  - Development showed that this change alone does nothing, because the split still merges
    categories below 100 rows. That is why it is tested on top of `CAT_FB`.
  - `CAT_FB_ENC` vs `BASE` is reported.
- **H4, `LW_L2` vs `LW` (both `grow_policy="leafwise"`).** In the leaf-wise learner's many-category
  split, the children are scored with `lambda_l2 + cat_l2` but the parent only with `lambda_l2`.
  The fix scores the parent with the same L2 as the children, as the symmetric learner (the
  default) already does. Default models are not affected.

## Development evidence (it motivates the test; it does not count)

- The 62 reference model hashes (`benchmarks/ci/model_hashes.py`) are identical with every switch
  off.
- Number of the 62 hashes each switch changes:

  | switch | hashes changed |
  |---|---:|
  | `EXACT_BINS` | 4 |
  | `CAT_FALLBACK` | 2 |
  | `ENC_MIN_GRP` | 0 |
  | `LW_L2` | 2 |

- A synthetic check (800 rows; one categorical feature, 10 categories of about 80 rows each)
  showed that only the two switches together let the trees use the feature.
- The audit reported mixed results for the whole bundle of changes and gave no per-change numbers.

## Confirmation set (chosen by rules, before any run)

The set was chosen by `benchmarks/select_e19_set.py`, whose docstring holds the rules:
- active OpenML datasets not used before by did, by name or by family (`benchmarks/e19_seen.json`:
  E18's list plus E18's six datasets);
- one dataset per family;
- a single target, at least one categorical feature, at least 500 rows;
- two strata by the number of rows used: small (at most 3000 rows, so training parts are below
  2000 rows, where H3 can act) and large;
- 8 datasets per stratum, taken in random order with seed 19.

| stratum | did | dataset | task | rows used | training rows | features (categorical) | largest category count |
|---|---:|---|---|---:|---:|---|---:|
| small | 43028 | dgf_96f4164d-956d-4c1c-b161-68724eb0ccdc | multiclass (6) | 709 | 453 | 56 (44) | 453 |
| small | 47044 | Accidents_Prediction_Dataset | binary | 500 | 320 | 6 (4) | 4 |
| small | 42 | soybean | multiclass (19) | 683 | 436 | 35 (35) | 7 |
| small | 45557 | Mammographic-Mass-Data-Set | binary | 961 | 614 | 4 (2) | 5 |
| small | 42530 | Midwest_Survey | multiclass (10) | 2778 | 1777 | 27 (27) | 1416 |
| small | 48266 | pak_cities | regression | 575 | 368 | 6 (3) | 10 |
| small | 40706 | parity5_plus_5 | binary | 1124 | 719 | 10 (10) | 2 |
| small | 40690 | threeOf9 | binary | 512 | 327 | 9 (9) | 2 |
| large | 46165 | nwtco | regression | 4028 | 2577 | 4 (1) | 4 |
| large | 274 | 20_newsgroups.drift | binary | 25000 | 16000 | 1001 (1001) | 10046 |
| large | 24 | mushroom | binary | 8124 | 5199 | 22 (22) | 12 |
| large | 1236 | Stagger1 | binary | 25000 | 16000 | 3 (3) | 3 |
| large | 45062 | shrutime | regression | 10000 | 6400 | 10 (6) | 11 |
| large | 46285 | beijing_pm | regression | 25000 | 16000 | 11 (1) | 4 |
| large | 43892 | national-longitudinal-survey-binary | binary | 4908 | 3140 | 16 (7) | 28 |
| large | 44053 | compass | regression | 16644 | 10652 | 17 (9) | 12 |

The selection rejected 145 candidates: 75 had no single target, 54 had no nominal feature in their
metadata, 11 failed to load or had a target that is not finite or has only one class, and 5 fell
in a stratum that was already full. Some datasets are synthetic, and their error may be near zero.
The near-zero rule below decides whether they count; nothing is removed by hand.

## Protocol

The protocol is E9's, as implemented in `benchmarks/bench_exp_e19.py`:
- 5 folds;
- early stopping with the estimator's default of 50 rounds, on a validation split;
- one thread;
- at most 25,000 rows.

The arms are `BASE`, `EXACT_BINS`, `CAT_FB`, `CAT_FB_ENC`, `LW` and `LW_L2`. The runner refuses to
run an arm unless exactly that arm's `MITER_EXP_E19_*` switches are set.

The build is branch `exp/e19-audit` at the commit that adds this file. That commit is `main` plus
the switches; with every switch off, all 62 reference hashes match `main`.

The error measure is TabArena's:
- binary tasks: 1 − AUC;
- multiclass tasks: log-loss;
- regression tasks: RMSE / std.

Datasets are classified as in E18:
- A dataset with the same error in every fold in both arms is **unchanged**.
- A dataset whose error is below the threshold in both arms is **near zero**. The thresholds are:
  1 − AUC < 0.005, log-loss < 0.01, RMSE / std < 0.01.

Unchanged and near-zero datasets are reported but left out of the decision. The rules below apply
to the remaining datasets: changed and not near zero. A decision needs at least 4 of them. With
fewer, the change is not adopted, and that result is reported.

## Decision rules

**H1, H2 and H3 (claimed improvements).** The change is adopted only if all of these hold:
- median relative error < 0;
- at least half of the decision datasets are better;
- the worst dataset is at most +2%;
- total training time is at most 1.2× the base arm's.

The one-sided Wilcoxon p is reported but not required.

H3 is decided only if H2 is adopted. If H2 is not adopted, H3 is reported and not adopted.

**H4 (consistency fix).** Adopted if all of these hold:
- median relative error at most +0.1%;
- worst dataset at most +2%;
- total time at most 1.2×.

If H4 is not adopted, the leaf-wise learner keeps the current scoring. The difference between the
learners is then documented as intended: like LightGBM's `cat_l2`, it is an extra penalty on
categorical splits.

**TabArena gate for the adopted changes among H1–H3, taken together:**
- First the switches become unconditional library code. On the 16 datasets, that build must
  reproduce the corresponding arm bit for bit: `CAT_FB_ENC` if H2 and H3 are adopted; a combined
  arm if H1 is adopted as well.
- Then the full TabArena-lite run: all 51 tasks, one configuration, early stopping "adaptive".
  The comparison is against the cached run of the current default (variant `E18`).
- The changes are released only if all of these hold:
  - median relative error ≤ +0.25%;
  - one-sided Wilcoxon test (worse) p ≥ 0.05;
  - Elo not lower than `E18`'s in the table with the GBDT baselines.
- If the gate fails, nothing from H1–H3 is released.
- H4 does not change the default learner, so it does not go through TabArena.

All results are reported, whatever the outcome.

## Estimated time

6 arms × 16 datasets × 5 folds = 480 fits, on 4 shards. Most datasets are small, so this should
take under 1 hour. A TabArena run, if any change is adopted, takes about 30 minutes.
