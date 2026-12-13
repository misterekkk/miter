---
title: Parameters
description: Every constructor parameter of MiterRegressor and MiterClassifier.
---

Both estimators take the same keyword arguments. The default is **symmetric trees of
depth 5, 6 or 8 by training-set size** (below 5,000 rows, 5,000 to 19,999, from 20,000) with `min_data_in_leaf=1`, `lambda_l2=3` and `m_mult=4`. This was the strongest single
configuration on held-out data (see [Benchmarks](../../benchmarks/)). Three parameters default to
`None`, which means "the default of the tree shape": symmetric trees take the values above, and
leaf-wise trees take 20, 1.0 and 2.

## Boosting

| parameter | default | meaning |
|---|---|---|
| `n_estimators` | 5000 | maximum number of boosting iterations |
| `learning_rate` | 0.05 | shrinkage of every tree |
| `early_stopping_rounds` | 50 | stop when `eval_set` has not improved for this many rounds; without an `eval_set` it has no effect and `fit` warns (`None` = off; `"adaptive"` = AutoGluon's rule for its GBDTs: 300 rounds up to 10,000 training rows, fewer above, growing as 0.3 × best round + 20) |
| `early_stopping_rate`, `early_stopping_offset` | 0, 0 | adaptive patience: wait max(`early_stopping_rounds`, round(rate × best round + offset)) rounds; AutoGluon uses 0.3 and 20 for its GBDTs (rate 0 = fixed patience) |
| `validation_fraction` | `None` | early stopping without an `eval_set` (scikit-learn `Pipeline`, `cross_val_score`, `GridSearchCV`): a float in (0, 1), or a number of rows, is held out of the training rows before binning and used as the validation set. Stratified by class for classifiers (every class keeps a training row), drawn with `random_state`, weighted by `sample_weight`. A given `eval_set` takes precedence; with `early_stopping_rounds=None` it holds out nothing and warns. The held-out rows are not trained on (no refit); `n_validation_rows_` gives their number. The split is random: for time-ordered data pass `eval_set` instead. `None` = off (the default) |
| `time_limit` | `None` | stop adding trees after this many seconds (finite, >= 0; `None` or 0 = no limit) |
| `record_train_loss` | `False` | compute the training loss after every tree (`train_loss_`); off saves one pass over the training rows per tree |
| `random_state` | 0 | seed; the same seed gives the same model for any `n_jobs` |
| `n_jobs` | -1 | threads (-1 or 0 = all; -2 = all but one, as in scikit-learn); the result does not depend on it |

## Trees

| parameter | default | meaning |
|---|---|---|
| `grow_policy` | `"symmetric"` | `"symmetric"` (oblivious: one split per level, like CatBoost) or `"leafwise"` (best-first, like LightGBM) |
| `num_leaves` | 31 | leaves per tree (leaf-wise only) |
| `max_depth` | -1 | symmetric: depth 1–8 (-1 = by the rows the trees are fit on: 5 below 5,000, 6 below 20,000, else 8); leaf-wise: depth limit (-1 = none); 0 and other negatives are refused |
| `min_data_in_leaf` | `None` | minimum rows per leaf (symmetric 1, leaf-wise 20); see [Leaf limits in symmetric trees](#leaf-limits-in-symmetric-trees) |
| `min_sum_hessian_in_leaf` | 1e-3 | minimum hessian (sample weight sum, for squared error) per leaf |
| `lambda_l2` | `None` | L2 regularisation of leaf values (symmetric 3.0, leaf-wise 1.0) |
| `min_gain_to_split` | 0.0 | minimum gain to split |
| `max_bin` | 255 | axis bins per numeric feature |
| `multiclass_trees` | `"auto"` | multiclass: `"per_class"` (one tree per class per round), `"shared"` (one symmetric structure per round, grown on a random projection of the class gradients, with per-class leaf values; symmetric trees without bagging, up to 64 classes) or `"auto"` (`"shared"` from 4 classes when allowed, else `"per_class"`) |
| `honest_min_depth` | `"auto"` | symmetric trees: honest split selection. Each tree splits its rows into two halves; levels are chosen on one half, and a level deeper than this value is kept only if its gain measured on the other half is positive (leaf values use all rows). `"auto"` (default): 3 for binary fits with at most 1,000 training rows, off elsewhere; `"off"`; or an int in [0, 8] for every symmetric fit. `None` means `"auto"`, not off (unlike `early_stopping_rounds` and `time_limit`). |

### Leaf limits in symmetric trees

A symmetric tree splits every leaf of a level with the same split, so `min_data_in_leaf` and
`min_sum_hessian_in_leaf` apply to the whole level: a candidate split is rejected for the level if
it would leave *any* leaf with a non-empty side below the limit. A side with no rows at all is
allowed (the leaf stays empty). Large values therefore make trees shallower rather than only
pruning small leaves: on 1,000 rows with depth 6, the mean depth was 6.0, 5.9, 5.5 and 4.5 for
`min_data_in_leaf` 1, 8, 20 and 64. CatBoost does not apply `min_data_in_leaf` to its symmetric
trees; the symmetric default here is 1, which leaves the depth unchanged in practice.

### Sample weights and regularisation

Sample weights are used as given, not normalised. Gradients and hessians are multiplied by the
weight, so the parameters measured in hessian or weight units (`lambda_l2`,
`min_sum_hessian_in_leaf`, `cat_l2`, `cat_smooth` and `ctr_prior_weight`) weigh less when the
weights are large. Multiplying every weight by c gives a different model, unless these five
parameters are also multiplied by c; then the model is the same. LightGBM and XGBoost behave the
same way.

## Oblique splits

| parameter | default | meaning |
|---|---|---|
| `m_mult` | `None` | oblique candidates per node = `m_mult · ceil(sqrt(p))` (symmetric 4, leaf-wise 2) |
| `k_proj` | 0 | features per candidate: 0 (random 2 or 3), 2 or 3 |
| `oblique_sample_rows` | 65536 | symmetric trees: above this many rows, oblique directions are chosen on a sample of this size (one row per block, at a pseudo-random offset), and the winner's threshold and gain are computed exactly on all rows (0 = off; otherwise at least 64, as smaller samples give near-random directions). About 2.5× faster training on 500k rows. |
| `efb` | True | symmetric trees: mutually exclusive sparse numeric features (e.g. one-hot columns) share one histogram pass; models are unchanged, training on one-hot-heavy data is ~2× faster |

See [Oblique splits](../../concepts/oblique-splits/) for how candidates are drawn and scored.

## Numeric features

| parameter | default | meaning |
|---|---|---|
| `quantizer` | `"linear"` | 16-bit codes: `"linear"` (Q16r), `"quantile"`, `"auto"` (quantile only for strongly skewed features), or `"auto_dataset"` (quantile for every numeric feature when the median feature is heavy-tailed: log1p(excess kurtosis) ≥ 3 on the training rows) |

## Categorical features

| parameter | default | meaning |
|---|---|---|
| `max_categories` | 253 | categories kept per feature; the rest share `OTHER` |
| `min_data_per_group` | 1 | in a categorical split, categories with fewer rows share one group (symmetric trees count the rows of the whole level) |
| `max_cat_to_onehot` | 4 | up to this many categories: one-vs-rest splits |
| `max_cat_threshold` | 32 | most categories on the left side of a split |
| `cat_smooth` | 10.0 | smoothing of the category order `G / (H + cat_smooth)` |
| `cat_l2` | 10.0 | extra L2 for categorical splits |
| `max_ctr_complexity` | 2 | symmetric trees: ordered CTR splits on up to 1–3 combined features (2: pairs); `"auto"` picks from the data; 0 = off |
| `ctr_min_cardinality` | 4 | CTR splits only on categorical features with more categories than this and than `max_cat_to_onehot`; the rest use one-vs-rest or categorical subset splits |
| `ctr_n_permutations` | 4 | permutations for the ordered statistics, cycled over trees |
| `ctr_prior_weight` | 1.0 | prior weight of the CTR smoothing |
| `ctr_max_borders` | 15 | thresholds tried per CTR |
| `ctr_model_size_reg` | 0.5 | penalty on larger combinations |
| `ctr_max_combo_partners` | 4 | features each combination may add, those with the most split gain so far (0 = all) |
| `ctr_combo_min_rows` | 1000 | combinations only with at least this many training rows; below, single-feature CTRs (0 = always) |

See [Categorical features](../categorical/).

## Sampling (all off by default)

| parameter | default | meaning |
|---|---|---|
| `feature_fraction` | 1.0 | fraction of features per tree (also the pool for oblique splits) |
| `bagging_fraction` | 1.0 | fraction of rows per tree, sampled without replacement |
| `extra_trees` | False | one random valid threshold per feature instead of the best one |

## Worth trying

- **Categorical features:** CTRs on features with more than 4 categories, and
  pairs of categorical features from 1000 training rows, are on by default. `max_ctr_complexity=3`
  adds triples; on the data tried, they cost much more time for little gain.
- **Skewed numeric features:** `quantizer="auto"`.
- **Large data, where training time matters:** `grow_policy="leafwise"` (about half the training
  time of the default).
- **Small data (under ~1000 rows):** shallower trees, `max_depth=4`.
