---
title: TabArena and AutoGluon
description: miter as an AutoGluon model, with the search spaces used in the benchmarks.
---

`miter.tabarena` (needs `autogluon.tabular`) provides `MiterModel`, an AutoGluon model for
regression, binary and multiclass tasks. It is the wrapper used for the
[TabArena results](../../benchmarks/).

```python
from autogluon.tabular import TabularPredictor
from miter.tabarena import MiterModel

predictor = TabularPredictor(label="target").fit(
    train_df,
    hyperparameters={MiterModel: [{}, {"grow_policy": "leafwise"}]},
)
```

- **Inside AutoGluon.** `MiterModel` passes AutoGluon's validation fold as `eval_set`, so early
  stopping works. It uses AutoGluon's categorical columns, and its time limit becomes miter's
  `time_limit`.
- **`generate_configs_miter_v14(n, seed)` / `config_generator_v14(n)`.** The current search space
  (`miter.tuning_space`, numpy only): 2/3 symmetric, 1/3 leaf-wise configurations, deterministic in
  the seed, and the first k of n configurations are the same as a draw of k. It leaves out settings
  that are known to misbehave: symmetric `min_data_in_leaf` above 16 (in symmetric trees it vetoes
  whole levels), `min_data_per_group` above 1, symmetric `max_cat_to_onehot` above 8 (it would
  override `ctr_min_cardinality`), `quantizer="auto"`, `max_ctr_complexity` 3 or `"auto"`, and, for
  leaf-wise trees, parameters they ignore.
- **`generate_configs_miter_v12(n, seed)`.** The space of the v1.2 TabArena run: grow policy,
  depth / leaves, learning rate, L2, `m_mult`, the quantizer and CTR settings.
- **`generate_configs_miter(n, seed)`.** The earlier search space, without quantizer and CTR
  settings.
