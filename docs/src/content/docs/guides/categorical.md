---
title: Categorical features
description: K1 splits, ordered CTRs, and how unseen categories are handled.
---

miter handles categorical features natively. There is no need to one-hot or target-encode them.

## Marking features as categorical

```python
import pandas as pd
df["city"] = df["city"].astype("category")       # picked up automatically
clf.fit(df, y)

clf.fit(X, y, categorical_feature=[0, 3])         # or by index / column name
```

Values can be strings or integers. NaN is its own category (`MISSING`). The `max_categories` most
frequent categories of each feature get their own code; the rest, and categories never seen in
training, share one `OTHER` code. At prediction time both are handled exactly as in training.
`min_data_per_group` does not merge categories here: it applies in the split search below.

## K1 splits (both tree shapes)

LightGBM-style splits on a set of categories:

- **Few categories in a node** (at most `max_cat_to_onehot`): miter tries each category against the
  rest.
- **Otherwise:** categories are sorted by `G / (H + cat_smooth)` and miter scans prefixes of at most
  `max_cat_threshold` categories. Categories with fewer than `min_data_per_group` rows (default 1:
  none) are scanned as one group; symmetric trees count a category's rows over the whole level. The gain uses `lambda_l2 + cat_l2` for the node and both sides,
  which damps overfitting on rare categories.
- **Categories not in the node:** they go to the side with more data.

## Ordered CTRs (symmetric trees)

With `grow_policy="symmetric"` and `max_ctr_complexity` > 0, miter also uses CatBoost-style online
target statistics (CTRs):

- **Ordered statistics.** Each row's statistic is computed only from rows before it in a random
  permutation, so the model never sees its own target. `ctr_n_permutations` permutations are cycled
  across trees.
- **Combinations.** Splits can use combinations of up to `max_ctr_complexity` categorical features
  (default 2: pairs), built greedily: a CTR or categorical split already in the tree is extended with
  one more feature. Only the `ctr_max_combo_partners` features (default 4) with the most split gain
  in the earlier trees are tried as the extra feature, which keeps the search cheap with many
  categorical features. With fewer than `ctr_combo_min_rows` training rows (default 1000), single
  features only. `ctr_model_size_reg` penalises larger combinations.
- **`max_ctr_complexity="auto"`.** Picks the complexity from the data:
  - with a small sample (under 1500 rows, or under 300 rows per class), CTRs are on only if some
    feature is a CTR candidate (more categories than `max_cat_to_onehot` and `ctr_min_cardinality`);
  - with one categorical feature, single CTRs only;
  - otherwise 2, or 3 with at least 3 categorical features and 8000+ rows.

CTRs help most on high-cardinality features (IDs, ZIP codes, products) and their interactions. On
TabArena, adding them to symmetric trees improved binary classification the most.

## Categorical features and oblique splits

Oblique projections use numeric features only. Interactions between categories are covered by
the CTR splits below (`max_ctr_complexity`).
