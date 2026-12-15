# Changelog

All notable changes to miter. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **`validation_fraction` (default `None`): no model changes.** Early stopping without an
  `eval_set`, for scikit-learn `Pipeline` / `cross_val_score` / `GridSearchCV` (which cannot pass
  one): a fraction in (0, 1) or a number of rows is held out of the training rows before binning,
  stratified by class for classifiers and drawn with `random_state`, and used as the validation set
  (weighted with `sample_weight`). A given `eval_set` takes precedence. New fitted attribute
  `n_validation_rows_`. Stored in model files only when set.

- **`categorical_feature="infer"` in `fit`, now the default** (owner decision 2026-12-13). Pandas
  `category` columns plus every text column (pandas string dtype, or object / numpy string values
  that cannot be read as numbers; numeric strings, booleans and dates stay numeric). Fits that ran
  before are unchanged (a text column was an error under `"auto"`); `categorical_feature="auto"`
  gives the previous behaviour.

- **Arrow input for `fit`, `predict` and `Dataset`: no model changes.** pyarrow `Table`,
  `RecordBatch` and `RecordBatchReader`, Polars DataFrames, DuckDB relations and any object with the
  Arrow PyCapsule interface (`__arrow_c_stream__` / `__arrow_c_array__`) are read through pyarrow
  (optional, imported only then) without converting to pandas: numeric columns without nulls in one
  chunk are passed as views of the Arrow buffers, dictionary columns (Polars `Categorical` /
  `Enum`, DuckDB `ENUM`) are categorical under `categorical_feature="auto"` and map their
  dictionary once to category codes. The model and the predictions are identical to those of
  `table.to_pandas()` (unseen categories, nulls and old-text models included).

- **Tuning space v14 (`miter.tuning_space`, `miter.tabarena.config_generator_v14`): no model
  changes.** A numpy-only random-configuration generator (deterministic in the seed, prefix-stable,
  1/5 leaf-wise) that leaves out regions known to be broken or to undo current defaults: symmetric
  `min_data_in_leaf` capped at 16 (it vetoes whole levels), `min_data_per_group` not drawn (the
  categorical dead zone), symmetric `max_cat_to_onehot` 2..8 (larger values override
  `ctr_min_cardinality=4`), `quantizer` without `"auto"`, `max_ctr_complexity` only 1 or 2 (never
  the 3-column CTR hash), leaf-wise `m_mult` 1 or 2 and nothing that leaf-wise ignores. The older
  generators are unchanged.

- **TabArena adapter: categorical values unseen in training predict as NaN** (wrapper
  hyperparameter `unseen_cat_to_nan`, default `True`; the library is unchanged). AutoGluon turns
  training levels seen once into NaN but passes the same values, and new levels, to test rows as
  their own category, which miter treated as OTHER. They now follow the NaN side, learned from the
  once-seen levels. Trees and training are unchanged; `False` gives the previous predictions.
  Evidence: BeyondArena Lite, 28 tasks with such test rows x 3 outer splits: median -0.000%, mean
  -0.21%, worst +0.07%, no harm.
- **`honest_min_depth`, default `"auto"`: small binary models change.** Honest split selection for
  symmetric trees: each tree chooses its levels on half of the rows and keeps a level deeper than
  this value only if its gain on the other half is positive (leaf values use all rows). `"auto"`
  (the default) uses 3 for binary fits with at most 1,000 training rows and is off everywhere else,
  so other models are unchanged. Evidence: miter-dev stage 4 (binary <= 1,000 rows: median 1 - AUC
  -0.55%, better on 13/18) and the BeyondArena Lite small binary transfer check (19 tasks: median
  -3.1%, 12 better / 2 worse beyond the noise band, GBDT Elo 916 -> 951). `"off"` restores the
  old models; an int in [0, 8] applies to every symmetric fit. C++ `Params::honest_min_depth`
  (-1 off, -2 auto). Saved in model files only when on; prediction does not use it.

### Changed

- **Symmetric trees get a default depth by training-set size: 5 below 5,000 rows, 6 from 5,000 to
  19,999, 8 from 20,000 (was 6 everywhere): models of symmetric fits outside 5,000-19,999 rows
  change.** `max_depth=-1` (the default) now resolves at fit from the rows the trees are fit on
  (an `eval_set` does not count; never 7). Evidence: depth confirmation on fresh data (DPC,
  2026-12-06): below 5,000 rows depth 5 vs 6, 142 problems, median error -0.17% (90% CI -0.28% to
  -0.02%), 6 problems worse than the noise band (cap 10), CPU x0.73; from 20,000 rows depth 8 vs 6,
  10 problems, median -0.08%, 1 worse than the band, fewer rounds (x0.73) at CPU x1.17. An explicit
  `max_depth` always wins (`max_depth=6` restores the old models); leaf-wise trees are unchanged.
  The stored parameter stays -1. C++ `default_symmetric_depth`.

- **`ctr_min_cardinality` defaults to 4 (was 16): models with a categorical feature of 5 to 16
  categories change.** CatBoost-style CTR splits are now candidates on every categorical feature
  with more than 4 categories (the `max_cat_to_onehot` bound), not only above 16. Evidence:
  miter-dev stage 5, fresh binary data sets of at most 1,000 rows with categoricals (13 problems:
  median 1 - AUC -2.33%, better on 11/13, none worse than the noise band); larger data with such
  features (18 miter-dev problems over 1,000 rows, all three tasks: median +0.01%, none worse than
  +5%); BeyondArena Lite small binary (19 tasks, 4 changed: median 0.00%, GBDT Elo 951 -> 968). Models whose
  categorical features all have at most 4 or more than 16 categories are unchanged.
  `ctr_min_cardinality=16` restores the old models.

- **`fit` without an `eval_set` warns that `early_stopping_rounds` has no effect.** With the
  default `early_stopping_rounds=50` and no `eval_set`, all `n_estimators` (5000) rounds were built
  silently. The model is unchanged; the `UserWarning` says so and points to
  `eval_set=[(X_val, y_val)]`, or `early_stopping_rounds=None` to train every round without it.
  An automatic validation split is not part of this change. The AutoGluon adapter, which already
  warns when no validation row is usable, turns early stopping off in that case instead of warning
  twice.

- **Docstrings for the estimators.** `help(MiterClassifier)` and `help(MiterRegressor)` describe the
  model, the parameters most worth setting (with a link to the Parameters guide) and the fitted
  attributes; `fit`, `predict`, `predict_proba` and `load_model` document their arguments.

- **`train_loss_` is empty unless `record_train_loss=True`.** Computing the training-set loss
  after every tree was one extra pass over the training rows per round (with `exp`/`log1p` for
  classification), up to about a fifth of the fit time for multiclass, and only filled
  `train_loss_`. New parameter `record_train_loss` (default `False`; C++ `Params::record_train_loss`)
  restores it. Models, validation losses, `best_iteration_` and predictions do not change. Use
  `best_iteration_`, or `len(val_loss_)` with an `eval_set`, to count the trees built.

### Fixed

- **`lambda_l2=0` together with `min_sum_hessian_in_leaf=0`: models with this (non-default)
  combination change.** A leaf side holding rows but no hessian (rows of the honest half B only,
  with `honest_min_depth`) gave 0/0 = NaN in the level gain, which dropped the whole candidate,
  so a worse split won (example: 0.976 chosen where 3.333 was available). Such a side now counts
  as empty, as it already did with a positive hessian floor. Every other setting, including the
  defaults and all `lambda_l2 > 0` or `min_sum_hessian_in_leaf > 0` fits, gives the same models
  (all 62 `model_hashes` configurations unchanged).

- **Columns of extreme magnitude keep their signal: models of such columns change.** A numeric
  column whose central span was below about 3.6e-304 (values near 1e-305 or subnormal) overflowed
  the linear scale, and one whose span exceeded DBL_MAX (values near +-1.7e308) overflowed
  `hi - lo`; either way the column was treated as constant, in every `quantizer` mode (a clean
  sign signal at 1e-305: MAE 0.47 instead of 0.11). A huge span now gets a linear scale computed
  without the overflow; a tiny span, which has no finite linear scale, gets quantile knots. The
  type-7 quantile no longer overflows between values near -+DBL_MAX, and model files load
  subnormal numbers (libc++ refused them). Columns with an ordinary span are unchanged (all 62
  `model_hashes` configurations identical). Audit BUGS B2 / DATA#7.

- **A string column gives an error that names it and the fix; datetimes are read reliably.**
  A plain string column (`object`, or pandas' `string` / `str` dtype, the default for text in
  pandas 3) failed with `could not convert string to float: 'b'`, naming neither the column nor
  the fix. The `ValueError` now names the column and its dtype and suggests
  `categorical_feature=[...]` or `.astype("category")` (for arrays: the column index); period and
  other object columns get the same message as a `TypeError` (the class of the conversion error,
  as scikit-learn expects), at fit and at predict. Datetime and timedelta columns
  were read through a plain float cast: `NaT` became -9.2e18 instead of missing, and the value
  depended on the unit (`datetime64[s]` gave seconds, `[ns]` nanoseconds), so a model fitted on one
  unit predicted wrongly on another. They are now nanoseconds whatever the unit (tz-aware: UTC),
  with `NaT` as NaN; `datetime64[ns]` columns without `NaT` give the same values, and models, as
  before. Nullable `Int64` / `Float64` / `boolean` columns were already numeric with `pd.NA` as
  missing; now tested and documented. Audit BUGS B6, UX review items 2 and 4.

- **`load_model` gives back the parameters the estimator was fitted with,** so
  `sklearn.base.clone(loaded)` refits with the original configuration. A loaded model's
  `get_params()` showed the values the fit resolved: `None` defaults as numbers,
  `honest_min_depth="auto"` as 3 or `"off"`, `early_stopping_rounds="adaptive"` as 300 / 0.3 / 20.
  Defaults are now read back where the stored values allow it, and the settings that cannot be
  read back (for example `honest_min_depth="off"`, an explicit `3`, `"adaptive"`, or an explicit
  value equal to a default) are stored in a new optional `"estimator_params"` entry, written only
  when needed: model files of other fits are byte-identical (all 62 `model_hashes`
  configurations), and older miter versions ignore the entry. `record_train_loss` is not stored.
  In C++, a file without `honest_min_depth` now loads as off (`kHonestOff`), as the fit used,
  instead of `kHonestAuto`. Predictions do not change. Audit MODEL#4.
- **Estimators pickled by an older miter can be re-parameterised again.** They predicted, but
  `repr`, `get_params`, `clone` and `fit` raised `AttributeError` for the parameters added since
  0.1.0. Unpickling now fills each missing one with the value that gives the old behaviour
  (`honest_min_depth="off"`, `efb=False`, `ctr_min_cardinality=0`, `ctr_max_combo_partners=0`,
  `ctr_combo_min_rows=0`, `multiclass_trees="per_class"`, `early_stopping_rate=0`,
  `early_stopping_offset=0`, `record_train_loss=True`). Audit 2026-12-07 M1.
- **TabArena adapter: the early-stopping rows get the `unseen_cat_to_nan` mapping too.** The
  validation rows scored unseen categorical values as OTHER while the predictions of the same fold
  mapped them to NaN, so the best round was chosen under another mapping. Only fits whose
  validation rows hold such values change (their round count); `unseen_cat_to_nan=False` is
  unchanged. Audit 2026-12-07 M6.

- **Two saves of one model path no longer share a temporary file.** `save_model` writes to a
  temporary file and renames it; the name came from the address of a local variable, which two
  processes (or two saves) could share, so one could overwrite the other's half-written file
  before the rename. The name now combines OS random bits, the clock and a counter. Audit MODEL#8.

- **`n_jobs=-2` means all cores but one,** as in scikit-learn and joblib (`-k`: all but `k - 1`,
  at least 1). Every value at or below 0 used all cores. `-1` and `0` still do. Models do not
  depend on `n_jobs`. Audit BOOST B7.

- **`load_model` restores a classifier's class labels.** The model file kept only the number of
  classes, so after `save_model` / `load_model` a classifier trained on labels other than 0..K-1
  predicted the codes instead: `'cat'`, `'dog'` came back as 0, 1, and `{-1, 1}` or `{1, 2}` as
  `{0, 1}` (`predict_proba` was right; pickle was not affected). Model files now hold the labels
  and their dtype (`"class_labels"`, written only for labels other than the integers 0..K-1, so
  other model files are byte-identical); files without them load as before. Labels of a type that
  cannot be written back exactly (an object array of non-strings) still load as 0..K-1, and
  `save_model` warns. C++ `Model::class_labels` / `class_label_type`.

- **Column names are checked after `load_model`, and DataFrame versus array input warns.**
  - **After loading:** a model fitted on a DataFrame and reloaded with `load_model` accepted a
    DataFrame with its columns in another order and predicted wrong values; the fitted estimator
    and a pickle raise "Feature names mismatch". `load_model` now restores `feature_names_in_` and
    the check from the names in the file. A model fitted on an array (names `f0`, `f1`, ...) loads
    without them, as before.
  - **Mixed input:** predicting on an array with a model fitted on a DataFrame, or the reverse,
    now gives scikit-learn's `UserWarning`s ("X does not have valid feature names, but ... was
    fitted with feature names" / "X has feature names, but ... was fitted without feature names").
    Column names are still compared only when both are DataFrames.
  - **Duplicate column names** are rejected at `fit` (`ValueError`): with them, two columns of the
    same name could swap places at predict unnoticed.
  - Models and predictions do not change.

- **`time_limit` must be finite and >= 0.** `time_limit=float("inf")` (or `nan`) was accepted,
  and the model file then held a bare `inf`, which no JSON reader accepts: the model could be
  saved and pickled but never loaded again (joblib, AutoGluon). A negative value silently meant no
  limit. Both now raise `ValueError` (`None` or 0 still mean no limit; C++ `validate_params` too),
  and the model writer refuses any non-finite parameter instead of writing an unreadable file.
  The AutoGluon adapter passes a negative remaining time as no limit, as before.

- **Prediction uses the estimator's current `n_jobs`.** It used the `n_jobs` stored in the model
  at fit time, so `set_params(n_jobs=...)` after `fit` had no effect on `predict`, and a loaded
  model predicted with the setting of the process that trained it (default -1: all cores), which
  oversubscribes when many models predict in parallel processes. Predictions are unchanged (they
  do not depend on the thread count). The AutoGluon / TabArena adapter still fits with
  AutoGluon's `num_cpus` but now predicts with all cores (`n_jobs=-1`), as AutoGluon does for
  LightGBM, XGBoost and CatBoost: it predicted on 1 thread before (all-core predict was 1.5 to
  6.7 times faster on 7 TabArena tasks, bitwise equal). The `_core` predict functions and
  `LignumPredictor.predict_raw_*` take an optional `n_jobs` (None = the model's, as before).

- **Fitted estimators no longer keep the training scores (`_train_scores_`), so pickles are
  smaller.** The private n x K array of raw training scores was kept on every estimator and
  pickled with it: 4.0 MB of a 4.02 MB pickle for 50,000 rows and 10 classes, once per AutoGluon
  bagged child. After early stopping it also included the rounds that were cut, so it did not
  equal `predict(X_train)`. It was read only by tests. Pickles of earlier versions load and drop
  it. Models and predictions do not change.

- **AutoGluon / TabArena adapter, multiclass edge cases.**
  - **A class whose rows all have weight 0:** `MiterClassifier` drops such rows and the class with
    them, but the adapter took the classes from all rows, so it returned too few probability
    columns (or failed) and kept that class's validation rows (which raise "unseen class labels").
    It now takes the classes from the rows of positive weight and the probability columns from
    the fitted model's `classes_`.
  - **No usable validation row:** when no validation row belongs to a class of the training fold,
    the adapter trained without early stopping silently (up to `n_estimators`, 10,000 by default,
    or the time limit); it now warns.
  - Other fits are unchanged.

- **AutoGluon / TabArena adapter: fits use all physical cores by default,** as AutoGluon's
  LightGBM, CatBoost and XGBoost models do. `_get_default_resources` returned 1 CPU, so when
  nothing else set the resources (for example sequential fold fitting) miter trained
  single-threaded while the other GBDTs used every core. Folds fitted in parallel still get their
  share from AutoGluon. Only time changes, not models. Audit PIPE#11.

- **`_core.Model.init_scores` works.** The property always raised `RuntimeError`
  ("reference_internal policy cannot be applied (ndarray already has an owner)"); it now returns
  a copy of the multiclass initial scores (empty for other objectives).

- **Stricter parameter checks: values that were silently reinterpreted now raise `ValueError`.**
  - `max_depth` 0 or below -1 meant 6 for symmetric trees (and no split at all for leaf-wise)
    while the error text said "-1 or in [1, 8]"; it must now be -1 or >= 1 (also in C++).
  - Integer parameters refuse bools, fractional floats and strings (`n_estimators=True` trained 1
    tree, `n_estimators=2.7` trained 2); integral floats such as `100.0` are still accepted. Values
    outside the C++ range (`random_state=2**64`, `num_leaves=2**40`) give a `ValueError`, not a
    `TypeError`.
  - `extra_trees` must be a bool: `extra_trees="False"` turned extra trees on.
  - `oblique_sample_rows` must be 0 (off) or at least 64 (also in C++): 1 silently removed every
    oblique split on levels with more rows, and a few rows gave near-random directions.
  - `MITER_LIGNUM_MAX_MB` accepts fractional megabytes ("1.5" made every predict raise) and names
    itself in the error for a value that is not a number.
  - `honest_min_depth=None` keeps its meaning, `"auto"` (the default), now documented: it is not
    "off" as for `early_stopping_rounds` and `time_limit`.
  - Models trained with valid parameters do not change.

- **Formal undefined behaviour removed from the histogram subtraction of symmetric trees.**
  `reconstruct_sym_hist_from_small` declared the large child's histogram `__restrict` although, for
  the first pair with the small child on the right, it is the same memory as the small child's
  histogram being read. The code worked (each element is read before it is written), but a
  compiler was allowed to break it. The qualifier is gone; the built library is byte-identical
  on Apple clang (arm64), so there is no speed change there.

- **No CTR buffers when no CTR is possible.** With an explicit `max_ctr_complexity` (the default
  2) the per-thread CTR hash buffers, sized by the row count, were allocated even when no
  categorical column has more than `max(max_cat_to_onehot, ctr_min_cardinality)` categories and
  no pair of columns can form: about 1 KB per row at 8 threads (300,000 rows, one 3-level column:
  peak memory 578 MB -> 262 MB). They are now skipped then. Models do not change (60 fits with
  low-cardinality columns over all tasks and CTR settings, and the 62 `model_hashes`
  configurations, give identical model files).

- **`max_ctr_complexity="auto"` follows `ctr_min_cardinality`.** Its small-sample guard (under
  1,500 rows or 300 rows per class) turned CTRs on only for a feature with more than 16 categories,
  a constant from before `ctr_min_cardinality`; it now uses the CTR candidate bound,
  max(`max_cat_to_onehot`, `ctr_min_cardinality`) (default 4). Only the non-default "auto" mode
  changes. (audit 2026-12-05, CTR#6)
- **A category is the same category whatever dtype it arrives in.** Categories are matched by
  their text, and the text depended on the dtype: 0.1 fitted as float64 and predicted as float32
  (or a Categorical of float32 values) became "0.10000000149011612", so every row was an unseen
  category, with no warning; a datetime64 column and a Categorical of dates gave different texts;
  in numpy object columns float32 NaN, `pd.NA` and `NaT` were the categories "nan", "<NA>", "NaT"
  instead of missing (the pandas path treats them as missing). Floats that float32 holds exactly
  now print with float32's shortest digits ("0.1"), dates print as pandas Timestamp does, and those
  NaN-like objects are missing in every path. Models saved before keep predicting exactly as before:
  at predict, a row whose new text the model does not know takes the old text when the model knows
  it (old float texts also answer to the new ones, so an old model accepts float64 as well).
  New: `Model.cat_feature_categories(feature_idx)`. (audit 2026-12-05, BUGS B3, DATA#5, DATA#6)
- **One outlier no longer erases a numeric feature below 10,000 rows.** The linear
  quantizer clips at the 0.01% / 99.99% quantiles, which exclude nothing below 10,000 rows, so one
  extreme value (e.g. a 999999 sentinel) set the scale and every other row shared one or two codes:
  the feature disappeared for axis and oblique splits (y = 10x with one corrupted x: a flat
  prediction). Now values more than 32 bulk widths beyond the bulk (the values between the k-th
  smallest and k-th largest, k = max(1, 1% of rows)) count as outliers, and a range end past them
  moves to the most extreme inside value plus 1/64 of the inside range; the outliers saturate in the
  end code. Columns without such outliers keep exactly their codes. Unlike `quantizer="auto"` (which
  switches skewed columns to quantile codes), the coding stays linear. (audit 2026-12-05, DATA#1 /
  OBLIQUE#1)

- **Rare values of low-cardinality numeric features get their own bin.** Axis bins sit at
  quantiles of the codes, so a value held by fewer than about 1/255 of the rows had no border: a
  0/1 flag on 0.3% of the rows got one bin and no axis split could use it (a regressor on such a
  flag predicted the same value for 0 and 1). Features with at most `max_bin` distinct codes now
  also get a border at each distinct code the quantiles skipped, when both sides keep at least 3
  rows (LightGBM's `min_data_in_bin`). Existing borders are kept, so features whose values were
  already apart, and features with more than `max_bin` distinct codes, are unchanged. (audit
  2026-12-05, DATA#2) A feature never gets more than `max_bin` bins: with exactly `max_bin`
  distinct codes and a minimum held by more than 1/`max_bin` of the rows (a quantile border at
  the minimum, below which no row lies) the borders made `max_bin + 1` bins, the NaN bin wrapped
  to bin 0 (NaN rows trained as the smallest value, predicted by `nan_go_left`) and histograms ran
  past their buffers. Borders with no row below them are now dropped in that case only (outside
  audit 2026-12-07, Bug 1).

- **Multiclass CTR splits now use every CTR permutation.** The permutation was
  `tree_index % ctr_n_permutations` with multiclass tree index `t * K (+ k)`: shared rounds with `K`
  a multiple of 4 (the default from 4 classes up) always used permutation 0, so
  `ctr_n_permutations=4` acted as 1, and per-class trees used permutation `k` for class `k` for the
  whole fit. Per-class trees of round `t` now use `t % P`, shared rounds `(t // K) % P` (each class's
  CTR target meets every permutation). Binary and regression models are unchanged. (audit
  2026-12-05, CTR#2)

- **Bagging with CTR splits: out-of-bag rows no longer see their own label; models with
  `bagging_fraction < 1` and categorical CTR features change.** After each tree, the rows left out
  of the bag got their training score from the full-data CTR table, which counts each row's own
  label, so later trees learned from that leak (audit CTR#4). Out-of-bag rows now follow each CTR
  split by the ordered (online) CTR the split was chosen on, as the in-bag rows do. On pure noise
  with 2-row category levels, one tree on a 10% bag moved the training loss up to 0.05 from log 2;
  it now stays within 0.004. Models without bagging, or without CTR splits, are unchanged;
  how saved models predict is unchanged.

- **`predict(X, num_iteration=k)` with `k` above the rounds the model holds now raises
  `ValueError`.** Early stopping keeps only the rounds up to `best_iteration_`, and such a `k` was
  silently capped, so it returned the best-iteration prediction. CatBoost (which also keeps only
  the best model) and XGBoost raise in this case; miter now does too, in `predict`,
  `predict_proba`, the `_core` functions and C++ (`Evaluator::predict_raw*`, `to_lignum`,
  `export_raw_forest`; new `Model::rounds_to_predict`). Default predictions and any `k` up to
  the rounds held are unchanged.

- **Categories with fewer than 100 training rows were invisible on small data. Models with such
  categories change.**
  - **The encoder:** the estimators passed `min_data_per_group` (then 100) to the categorical
    encoder, which mapped every rarer category to `OTHER`. On small data this erased whole
    columns. The encoder now keeps the `max_categories` most frequent categories.
  - **The split search:** in columns with more than `max_cat_to_onehot` categories, categories
    with fewer than `min_data_per_group` rows were pooled into one group. Symmetric trees count
    rows over the whole level, so on small data every category was pooled and the column could not
    split. CTRs, off below 1,500 rows unless a column has more than 16 categories, did not cover
    this. **The default `min_data_per_group` is now 1:** no pooling. `cat_smooth` and `cat_l2`
    still regularise rare categories.
  - **Effect:**
    - BeyondArena heart_disease_cleveland / hungary, 1 − AUC: −30% / −25% (the encoder).
    - Synthetic, 300 to 1,000 rows, one column of 8 to 16 categories: −25% to −35% (the split
      search).
  - **Unchanged:** models without categorical features, and models whose categories all have at
    least 100 training rows.

- **Rows with `sample_weight` 0 are dropped before training,** so a weight of 0 is now the same as
  removing the row, as these notes already said.
  - **What was wrong:** such rows still shaped the bins, the categories kept, the CTR statistics,
    the row counts of `min_data_in_leaf` and the adaptive early-stopping patience.
  - **Classes:** a label seen only in such rows is no longer a class of the model. Before,
    `classes_` listed it while `predict_proba` had no column for it.
  - **Unchanged:** models trained without weights, or with all weights positive.
- **`feature_importances_` counts each level of a symmetric tree once.** A level's split is stored
  in each of the level's 2^d nodes, so it was counted 2^d times, and features chosen deep in the
  tree looked up to 32 times more important than the root's. Models and
  `feature_importances_gain_` are unchanged; the gain already counted each level once.
- **Fixes from an audit of the code. Models do not change:** all 62 reference configurations
  (`benchmarks/ci/model_hashes.py`) give the same model files and predictions, bit for bit. The
  one exception is the first item.
  - **`eval_set` with `early_stopping_rounds=None` cut the model to its best iteration** on the
    validation set, although early stopping was off (300 trees asked for, 5 kept in one example).
    Now the model keeps all its trees. Models with early stopping are unchanged.
  - **Non-ASCII text in model files written by other tools:** a `\uXXXX` escape kept only its
    low byte (`"\u017c"`, ż, was read as `|`), and UTF-16 surrogate pairs were not decoded. Files
    miter writes store UTF-8 directly and were not affected. Integers in model files are now read
    exactly up to 2^64 (`random_state` above 2^53 was rounded). Nesting deeper than 128 levels,
    more than 253 categories per feature and other values training never writes are rejected.
  - **Numeric DataFrames with nullable columns** (`Int64`, `Float64`, `boolean` holding `pd.NA`)
    raised `TypeError` in `fit` and `predict`; `pd.NA` now counts as missing, as NaN does.
  - **Errors inside parallel regions** (CTR scoring, dataset building, such as running out of
    memory) ended the process (`std::terminate`); they are now raised as Python exceptions.
  - **Inputs that overflowed:**
    - regression targets, or sample weights times targets, beyond float32's range gave infinite
      gradients and are now rejected;
    - `Inf` in classification labels is rejected like NaN;
    - a huge adaptive early-stopping patience overflowed `int`;
    - `n_rows × n_features` beyond `size_t` and CTR hash tables too large for `size_t` are rejected;
    - kurtosis (`quantizer="auto"`) of columns with values near 1e77 and beyond overflowed to NaN.
      It is now computed on rescaled values, and only for such columns.
  - **Invalid arguments are rejected:** a negative `random_state` or `num_iteration`, `True` or
    `False` in `categorical_feature`, a target whose length differs from the data's.
  - **Native calls with non-float arrays** (`miter._core`, not used by the Python API) kept a
    pointer to a temporary converted copy that was freed at once (use after free). Such arrays are
    now rejected.
  - **Categories that become the same text** (`3` and `"3"`) passed to `miter._core` directly
    counted as two categories.
  - **CTR:**
    - the cache of CTR columns, once full, stopped caching anything; it now evicts the oldest
      columns first (models unchanged);
    - CTR tables no tree uses after early stopping are dropped from the model;
    - data sets on which `max_ctr_complexity="auto"` turns CTR off no longer allocate CTR buffers.
  - **Thread safety:** predicting from several threads at once could build lignum's predictor
    twice. An estimator now keeps at most 8 predictors (one per `num_iteration`).
  - **`feature_names_in_`** is set only when fitting on a DataFrame, as scikit-learn specifies.
  - **TabArena adapter:** pandas `string` columns are treated as categorical; `sample_weight`,
    `early_stopping_rate` and `early_stopping_offset` are forwarded.

- **Model files a trained model never produces are rejected at load** (`load_model` and
  unpickling) instead of misbehaving. The new fuzzer found these in its first runs:
  - **Trees with cycles or shared nodes:** prediction never ended.
  - **A linear quantizer with scale 0:** undefined behaviour, and miter and lignum predicted
    differently.
  - **Integers outside int64 and float `ctr_threshold`s beyond float's range:** undefined
    behaviour, or a file miter could not read back.
  - **Axis or oblique splits on categorical features**, and **malformed CTR tables:** a lookup that
    never ended.

  Trained models load as before.

- **Models saved for lignum now carry their categories of training**, so `lignum.load(...)
  .predict(df)` gives miter's predictions bit for bit for models with categorical features
  (needs lignum 0.5.1). Before, lignum read the frame's own pandas category codes: predictions of
  such models outside miter were silently wrong, and models with CTR splits rejected frames.
  Predictions through miter itself were always right.
  - **Fuzzing:** `tests/fuzz/fuzz_model_json.cpp` (libFuzzer, ASan + UBSan) loads mutated model
    files and checks that a loaded model predicts the same after a JSON round trip and, through
    lignum, on both of its kernels and after a `.bin` round trip. CI (`fuzz.yml`) runs it for a
    minute on each push and 15 minutes every night; inputs that crashed once stay in
    `tests/fuzz/regressions/`.
  - **Tests:** `tests/python/test_lignum_parity.py` trains every task × grow policy × quantizer
    (numeric, axis-only, categorical, CTR and sparse feature sets in turn) and checks miter's
    predictions against its evaluator, and the saved model on lignum's binned, direct and compiled
    kernels, from pandas and Arrow; CI installs lignum's Python package and pyarrow for it.

- **`min_sum_hessian_in_leaf` is now applied in symmetric trees when `lambda_l2 != 0`.** It was
  checked only when `lambda_l2 == 0`, so with the default `lambda_l2=1.0` symmetric trees ignored it
  (leaf-wise trees always applied it). A side of a split that holds only zero-weight rows counts as
  empty, as a side without rows does, so `sample_weight=0` stays equivalent to removing the row.
  - **Effect at the default bound (1e-3):** none of the 62 cross-platform reference models changes;
    in experiment E8 the fix alone was neutral (median +0.02% over the datasets it changes,
    `benchmarks/results/exp_e8_defaults_summary.md` on branch `exp/e8`). It matters when the bound
    is raised.

### Changed

- **Symmetric trees are stored in the oblivious form, and their models are saved as JSON
  `format_version` 3.** A symmetric tree (the default `grow_policy`) is stored as one split per
  level and a table of 2^depth leaf values (K values per leaf for a shared multiclass round),
  instead of the full binary tree that repeats each level's split in all of its 2^d nodes.
  - **Exact:** training, predictions (miter's evaluator and lignum), `best_iteration`, the CTR
    tables and both feature importances are equal bit for bit to the full form. The model written
    in the full form gives the same file as before (all 62 reference configurations).
  - **Size:** 6 classes, 293 rows, depth 8, learning rate 0.01 (4898 rounds): model in memory
    322 MB → 64 MB, pickle 324 MB → 84 MB. lignum builds its predictor straight from the
    oblivious trees (its symmetric kernel only): 309 MB → about 61 MB, build peak +729 MB →
    +92 MB RSS. `LignumPredictor.save` rebuilds the full form and writes the same file as before.
  - **Model JSON:** symmetric models are written as `format_version` 3 (`depth`, `levels`,
    `leaf_values` per tree). Leaf-wise models stay format 1 or 2, byte for byte. Files of formats 1
    and 2 still load (their symmetric trees are converted). The reader refuses a tree with both
    `levels` and `nodes` / `n_leaves`, and child links inside a level.
  - **Migration:** older miter cannot read format 3. For such readers, save with
    `save_model(path, format_version=1)` (what miter 0.1.0 reads), or `2` for shared multiclass
    rounds, which format 1 cannot hold (C++: `model_to_json(model, format_version)`). The trees
    are written in the full form: the same file a full-form fit writes. Pickles always hold the
    newest format.
  - **Opt-out for this release:** `MITER_EXP_COMPACT_TREES=0` (read when a fit starts and when a
    model is loaded) stores full trees as before, loads every file in the full form and saves
    formats 1 and 2 again. It will be removed in a later release.
  - **lignum 0.6.0** is required (oblivious build).
- **The TabArena / AutoGluon adapter (`miter.tabarena.MiterModel`) does not keep a built lignum
  predictor between predictions.** AutoGluon holds every bagged child in memory; each child now
  holds only its model and builds the predictor for each call (same predictions). The estimators
  still cache it (up to 8 per model, one per `num_iteration`); `MITER_EXP_LIGNUM_CACHE=0` turns
  that off everywhere.
- **Shared multiclass rounds are stored once.** A shared round (`multiclass_trees="shared"`, and
  `"auto"` from 4 classes on) has one tree structure with K leaf values per leaf. It used to be
  stored as K copies of the tree, one per class; it is now one tree with vector leaves.
  - **Size:** models, saved files and pickles of shared fits shrink substantially (measured:
    K = 26, 400 rounds: pickle 141 MB → 19 MB, peak RSS 531 MB → 229 MB; K = 6: JSON 5.1 MB →
    1.2 MB). A bagged ensemble of such models (AutoGluon / TabArena) shrinks the same way.
  - **Prediction is unchanged bit for bit:** the evaluator walks a round once and adds each
    class's value; each class still sums its rounds in order. Feature importances count a round
    as its K class trees, as before.
  - **Model JSON:** such models are written as `format_version` 2 (a `leaf_values` array per
    tree). Other models are still written as format 1, byte for byte as before. Format 1 files
    of shared fits load into the compact form. An older miter cannot read format 2.
  - `Model.n_rounds` gives the number of rounds; `Model.n_trees` counts stored trees.
- **Large models predict in ranges of rounds, still bit for bit.** A model whose lignum build would
  exceed `MITER_LIGNUM_MAX_MB` (default 512) is built, predicted and freed one range of rounds at a
  time. Each range adds its trees to the raw scores of the ranges before it (lignum
  `predict_raw_from`), so the result equals the whole model's exactly. Smaller models are built at
  once, as before.
  The size estimate follows the model's shape (leaves per tree and values per leaf, measured on
  lignum's builds) instead of a fixed 45 KB per tree, so deep shared multiclass models
  (about 129 KB per tree in the full form) now split at about 3,970 rounds.

- **Multiclass with 4 or more classes grows one shared symmetric structure per round** (new
  parameter `multiclass_trees`, default `"auto"`).
  - **What changes:** each round grows one symmetric tree on a random projection of the K class
    gradients, then fits every class's leaf values on it. Each shared round is stored once as a
    vector tree with K leaf values (format 2 in JSON; see "Shared multiclass rounds are stored
    once" above).
  - **Scope of `"auto"`:** symmetric trees, `bagging_fraction=1`, 4 to 64 classes. Binary,
    regression, 3 classes, leaf-wise trees and bagging are unchanged: all 62 reference models and
    predictions are identical, bit for bit.
  - **Evidence** (pre-registered E24a, `benchmarks/results/exp_e24a_mc_shared_gated_prereg.md`):
    - 11 new data sets with K ≥ 4: 8 not near zero, 7 better, median log-loss −2.38%, worst
      +0.18%, training time 0.42×.
    - BeyondArena Lite, 13 tasks with K ≥ 4: 10 better, median −4.34%; miter's Elo among all
      methods (115 tasks) 1122 vs 1107.
    - TabArena: MIC −5.22%, anneal −0.86%.
  - **To keep the old behaviour:** `multiclass_trees="per_class"`. `"shared"` forces the shared
    structure for any K (3 classes included).
  - **Model files** store the parameter only when it is not `"auto"`; a file without it is read as
    `"auto"`. It affects training only.

- **Training with symmetric trees is a further ~5–10% faster; models are unchanged** — all 62
  reference models and predictions identical, bit for bit. One thread, 200 trees, Apple M4:
  1.06–1.14× faster on top of the previous speedup across small, medium, and large datasets
  (1.02× on the widest and smallest-feature cases), from faster binning of oblique projections,
  skipping empty leaves in histograms, and pruning losing split candidates.
- **Faster training of symmetric trees (the default); models unchanged** — all 62 reference
  models and predictions identical, bit for bit. One thread, 200 trees, Apple M4: about 1.3–1.5×
  faster below 1,000 rows, 1.1× at 1,000–5,000 rows, up to 1.1× above; up to 2× with many missing
  values.
  - The gain comes from a faster scan of split candidates across leaves, vectorized parent-minus-small
    histogram subtraction, and branch-free handling of missing values in oblique splits.
- **Faster prediction and data preparation; models unchanged** (all 62 reference model files and
  predictions identical, bit for bit). On 200,000 rows with 20 numeric and 4 categorical columns
  (default threads, macOS arm64), prediction took about 33 ms instead of 39 ms and training a
  regression 0.74 s instead of 0.83 s.
  - DataFrames go to lignum column by column (`lignum::predict_columns`, lignum 0.5.2) instead of
    through a row-major copy; float DataFrames of one block are used without a copy, in training
    too.
  - Categorical columns of integers, booleans, strings and float64 are turned into text once per
    distinct value instead of once per row; object, date and float32 columns still go row by row,
    which gives every row the same text as before (a test compares both on 16 kinds of column).
  - Symmetric trees skip summing hessians when every hessian is 1 (regression without weights).
  - The lignum predictor keeps only the inputs' metadata, not a copy of the model, and releases the
    GIL while it is built and while probabilities are computed.
- **Leaf-wise trees score categorical splits with one L2:** in the split on a sorted set of
  categories, the parent is now scored with `lambda_l2 + cat_l2` like both sides, as symmetric trees
  already did. Before, the extra `cat_l2` lowered the gain of every such split.
  - **Scope:** only `grow_policy="leafwise"` models with categorical features change. The default
    symmetric trees do not.
  - **Evidence** (pre-registered E19, `benchmarks/results/exp_e19_audit_summary.md`): non-inferior
    on 16 new OpenML data sets. Of the 4 that changed and are not near zero, 3 were better; median
    −0.10%, worst +0.04%.
  - **Rejected in the same experiment:**
    - exact bins for numeric features with at most `max_bin` values: better on new data, but
      TabArena Elo 1.4 lower;
    - a `min_data_per_group` fallback for categorical splits: no effect;
    - a lower category threshold on small data: worst data set +3.7%.
- **CTR splits on pairs of categorical features are now on by default** (symmetric trees, from
  1000 training rows): `max_ctr_complexity=2`, with the new `ctr_max_combo_partners=4` and
  `ctr_combo_min_rows=1000`.
  - **What changes:** a CTR or categorical split already in the tree can be extended with a second
    categorical feature. Only the 4 features with the most split gain in the earlier trees are tried
    as that second feature (the unbounded search cost up to 11× the time with 60 categorical
    features); below 1000 training rows, single features only, as before. Models without
    categorical features are unchanged.
  - **Evidence** (pre-registered E18, `benchmarks/results/exp_e18_ctr_combos_summary.md`): on 6
    new OpenML data sets, 5 better, median −0.20%, worst +0.04%, time 0.99×. TabArena (51 tasks):
    median unchanged (13 better, 32 identical, 6 worse; worst splice +2.25%), the 13 tasks with a
    feature above 16 categories median −0.79% (Amazon_employee_access −19.7%), tasks under 1000
    training rows identical; Elo 1072 vs 1050 among the GBDTs.
  - **To keep the old behaviour:** `max_ctr_complexity=1`.
  - **Model files** now always store the two new parameters; a file without them is read as before
    (no bound, no row gate).
  - **Not adopted:** CTR statistics over only the bagged rows when bagging (E18's H3): worse on all
    6 data sets and 1.4× slower.

- **CTR splits on high-cardinality categorical features are now on by default** (symmetric
  trees): `max_ctr_complexity=1`, `ctr_n_permutations=4` and the new `ctr_min_cardinality=16`.
  - **What changes:** categorical features with more than 16 categories also get CatBoost-style
    ordered target-statistic splits; features with fewer stay with categorical subset splits.
    Models without such features are unchanged (same predictions).
  - **Evidence** (pre-registered E9, `benchmarks/results/exp_e9_ctr_summary.md`): better on 12 of 13
    new OpenML data sets (median −0.53%, p = 0.0012; profb −34%, meta −21%, Traffic_violations
    −14%); 1.33× the default's time per tree. TabArena (51 tasks): median unchanged, the 13 tasks
    with such features median −0.55% (Amazon_employee_access −25%), Elo 1002.8 vs 1001.1.
  - **To keep the old behaviour:** `max_ctr_complexity=0`.
  - **Model files** now always store these three parameters; a file without them is read with the
    old defaults (CTR off).

- **Faster native CTR splits** (`max_ctr_complexity` > 0): same models, bit for bit.
  - **How it works:** the CTR histograms of a level are built only from the smaller child of every
    pair of leaves; the larger child is the parent's histogram minus the smaller one, as for numeric
    features. Several CTR histograms are filled in one pass over the rows.
  - **Speed** (100 trees, 50,000 rows, 24 categorical columns; CI Linux): 31–39% faster on x86 and
    ARM, 7–17% with 4 categorical columns. On the E9 data sets, CTR's time per tree fell from
    2.32× to 1.33× the default's.
  - **Identity:** all 62 reference model hashes unchanged on x86 and ARM, and the 130 E9 results
    identical.
- **Histogram subtraction on wider data:** symmetric trees now keep the previous level's
  histograms up to 256 MiB (was 2M bins, about 245 features at depth 6). Beyond the old limit
  models can change at rounding level; they stay deterministic.

- **Faster training on large data:** `oblique_sample_rows=65536` is now the default (symmetric
  trees).
  - **How it works:** above 65,536 rows, the oblique directions are chosen on a sample of the
    rows: one row from each block of rows, at a fixed pseudo-random offset per block, so the sample
    cannot follow a period in the row order. The winning direction's threshold and gain are then
    computed exactly on all rows, in parallel and deterministically.
  - **The sampled search agrees with the full one** (pre-registered E19b,
    `benchmarks/results/exp_e19b_oblique_sampled_summary.md`):
    - `lambda_l2` is scaled to the sample, as `min_data_in_leaf` and `min_sum_hessian_in_leaf`
      already were; before, L2 was relatively stronger on the sample;
    - a direction with a single value but missing rows is kept in the exact pass, since the
      missing rows can still be split off.
    - Only nodes above 65,536 rows change. Non-inferior on 8 new OpenML datasets with 77k–96k
      training rows (median +0.004%, worst +1.74%, 0.92× time); on TabArena 49 of 51 tasks are
      identical, Elo unchanged (1067.2), 0.90× training time.
  - **Speed:** training is about 2.4× faster on 500k rows (100 trees: 19.7 s → 8.3 s on one
    thread, 4.5 s → 2.2 s on 10 threads, Apple M4) and 2.4× faster on covertype.
  - **Quality:** the pre-registered quality checks, run with the much more aggressive 4,096-row
    sample, showed no loss: median 0.00% on 32 held-out OpenML datasets and on 51 TabArena tasks
    (`benchmarks/results/exp_speedups_e2_*`).

- **Faster training on one-hot and sparse columns:** `efb=True` is now the default (symmetric
  trees).
  - **How it works:** numeric features that are never non-default in the same row (e.g. one-hot
    columns) share one axis-histogram pass. Each feature's histogram is recovered exactly, so the
    models are unchanged (bit-identical on all 160 held-out folds and 51 TabArena tasks).
  - **Speed:** covertype (44 of 54 columns one-hot), 100 trees, trains 2.1× faster on one thread
    (22.5 s → 10.5 s). Together with the row sampling above, that is 5.4× faster than 0.1.0
    (57 s → 10.5 s).
- **Faster histograms, models unchanged:** up to four histograms are filled per sweep over the
  rows, the oblique row sample is gathered once per fit, and its refit is vectorized. Saved models
  and predictions are bit-identical to before. 100 trees, one thread: 30% faster on covertype and
  13–19% on 500k × 50 (x86_64 and aarch64 Linux, Apple M4).

### Removed

Options that did nothing, or that failed their pre-registered test and stayed off by default.
Models saved with them by 0.1.0 still load (the options only affected training).

- `robust` (raised for `True`) and `cat_mode` (accepted only `"k1"`).
- `cat_oblique_ts` and `cat_ts_smooth`: out-of-fold target statistics in oblique projections
  (median −0.04%, p = 0.52; `benchmarks/results/exp_cat_oblique_ts_summary.md`). Interactions
  between categories are covered by the CTR splits (`max_ctr_complexity`).
- `oblique_min_distinct` (E1), `oblique_binary_penalty` and `oblique_gain_margin` (E4): no
  effect on held-out quality (`benchmarks/results/exp_speedups_e{1,4}_summary.md`).
- `preset` (E6): `"accurate"` (twice the oblique candidates) gained nothing (median −0.00% on 32
  held-out datasets, 16/32 wins) for 1.2× the training time; `"fast"` (oblique splits at depth 0–1
  only) cost +0.6% error and saved only 17–26% of the time on large data
  (`benchmarks/results/exp_e6_presets_summary.md`). `m_mult` still sets the number of candidates.
- `k_proj` above 3: never tested; `k_proj` is now 0 (2 or 3 at random), 2 or 3, which lignum
  always holds.

### Added

- **Adaptive early-stopping patience:** `early_stopping_rate` and `early_stopping_offset`. Training
  stops after max(`early_stopping_rounds`, round(rate × best round + offset)) rounds without
  improvement, the rule AutoGluon applies to its GBDTs (rate 0.3, offset 20). The defaults (0, 0)
  keep the fixed patience, and models trained with them are unchanged.
- **`quantizer="auto_dataset"`**: one choice per dataset, quantile codes for every numeric feature
  when the median numeric feature is heavy-tailed (log1p(excess kurtosis) ≥ 3 on the training rows),
  else linear codes. Exploratory runs: taiwanese_bankruptcy −18.8%, polish_companies_bankruptcy −11.1%
  (1 − AUC); not the default: on fresh data (E17) it was 7/7 with two large losses.
- **`early_stopping_rounds="adaptive"`**: AutoGluon's patience rule for its GBDTs, from the number of
  training rows (`miter.booster.adaptive_early_stopping`).
- **TabArena adapter:** early stopping now uses the patience AutoGluon gives CatBoost, LightGBM and
  XGBoost (`get_early_stopping_rounds(..., strategy="adaptive")`) instead of a fixed 50 rounds, so
  miter runs under the same conditions as the other GBDTs. The library default is unchanged (E15:
  50 rounds kept). TabArena lite, 51 tasks: 35 wins, 12 ties, 4 losses against the old adapter.

## [0.1.0] — 2026-11-27

The first public release.

### Added

- **Gradient boosting with random sparse oblique splits.**
  - Every node tries axis thresholds, categorical splits and
    `m_mult · ceil(sqrt(p))` random 2–3-feature projections `w·x ≥ t`.
  - Projections use int16 weights on 16-bit feature codes with 64 equal-width bins on the node's
    own range, so training and prediction agree bit for bit.
- **Two tree shapes:** symmetric / oblivious (`grow_policy="symmetric"`, `max_depth` 1–8) and
  leaf-wise (`grow_policy="leafwise"`). Oblique and categorical splits work in both.
- **Default: symmetric trees of depth 6** with `min_data_in_leaf=1`, `lambda_l2=3` and `m_mult=4`.
  - **Why:** on 32 OpenML datasets with no overlap with TabArena, this beat the earlier leaf-wise
    default on 27 (median −3.2% error, p < 0.0001). It also beat CatBoost's default on 23 (median
    −1.6%, p = 0.005), in about 0.4× CatBoost's training time.
  - **Leaf-wise defaults:** `min_data_in_leaf`, `lambda_l2` and `m_mult` default to `None` and
    resolve per tree shape, so leaf-wise trees keep 20 / 1.0 / 2.
- **Objectives:** L2 regression, binary log-loss and multiclass softmax, all with sample weights.
- **Inputs:**
  - Native missing values.
  - Native categorical features: LightGBM-style K1 splits, and CatBoost-style online ordered CTRs
    with combinations of up to 3 features (`max_ctr_complexity`, `"auto"` picks it from the data).
- **Quantizers:** linear Q16r (default), `quantile` and per-feature `auto`.
- **Training options:**
  - Early stopping on `eval_set`, `time_limit`.
  - `preset="fast"` / `"accurate"`.
  - `feature_fraction`, `bagging_fraction`, `extra_trees`.
- **Determinism:** the same `random_state` gives a bit-identical model for any number of threads.
- **Prediction through [lignum](https://github.com/misterekkk/lignum) 0.5,** bit-identical to
  miter's own evaluator and faster than LightGBM's own `predict` on the same tree count.
- **Python package:**
  - `MiterRegressor` and `MiterClassifier`, scikit-learn compatible (they pass `check_estimator`).
  - Exact pickling and JSON `save_model` / `load_model`.
  - `miter.tabarena.MiterModel` for AutoGluon and TabArena.
- **Wheels** for Linux (x86_64, aarch64), macOS 15+ (arm64, x86_64) and Windows (x64), Python 3.10+ (abi3 from
  3.12).
- **License:** Apache License 2.0.
