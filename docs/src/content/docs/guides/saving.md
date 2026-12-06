---
title: Saving models
description: Pickle and JSON, both exact.
---

```python
import pickle
blob = pickle.dumps(clf)                    # exact: bit-identical predictions after loading
clf2 = pickle.loads(blob)

clf.save_model("model.json")                # miter's JSON format, also exact
clf3 = MiterClassifier.load_model("model.json")

clf.save_model("old.json", format_version=1)  # a file older miter can read (full trees)
```

- **What the files hold:** both formats store the full model. That is the quantizers (as 17-digit
  doubles), category maps, CTR tables and trees, with the integer weights and thresholds of oblique
  splits.
- **JSON format 3 (symmetric trees):** symmetric trees (the default `grow_policy`) are stored as
  one split per level and a leaf table (`depth`, `levels`, `leaf_values`), about 4 times smaller
  in files and pickles and 5 times in memory than the full binary tree, and written as
  `format_version` 3. Older versions of miter cannot read format 3.
- **JSON formats 1 and 2 (full trees):** leaf-wise models are written as `format_version` 1, or 2
  with shared multiclass rounds (`multiclass_trees="shared"`, or `"auto"` with 4 to 64 classes),
  where each round is one vector tree with a `leaf_values` array. Files of all three formats load;
  the symmetric trees of format 1 and 2 files are converted, and format 1 files of shared
  multiclass fits compact into vector trees.
- **Files for older miter:** `save_model(path, format_version=1)` writes the trees in the full
  form, the file a model trained before format 3 would give (same predictions). Models with shared
  multiclass rounds need `format_version=2`, which miter 0.1.0 cannot read; format 1 refuses them.
- **JSON format 4 (experimental):** only a model fitted with the research switch
  `MITER_EXP_CATROUTE` is written as `format_version` 4: format 3 (or 1 / 2) plus, on categorical
  splits, the codes the split never saw in training and their left weight (`absent_categories`,
  `absent_left`). Asking for an older format drops them, and the model then predicts as without the
  switch.
- **Opt-out (one release):** the environment variable `MITER_EXP_COMPACT_TREES=0`, set before a
  fit or a load, keeps full trees in memory and saves formats 1 and 2 as before.
- **Exactness:** predictions after loading equal the original bit for bit.
- **Labels:** a classifier's labels (`classes_`: strings, integers, floats or booleans) are stored
  in the file and restored by `load_model`. Files written before they were stored, and labels of
  other types (an object array of non-strings; `save_model` warns), load as `0..K-1`; pickle keeps
  any labels.
- **Parameters after `load_model`:** `get_params()` of a loaded model gives the parameters the
  estimator was fitted with, so `sklearn.base.clone(loaded)` refits with the same configuration.
  The file holds the values the fit used (`params`); settings those cannot give back, such as
  `honest_min_depth="off"` or `early_stopping_rounds="adaptive"`, are added under
  `"estimator_params"`, which is written only when needed (other files are unchanged).
  `record_train_loss` is not stored and loads as `False`.
  Files written before it load with the defaults where the values allow them (`None` for a
  tree-shape default, `"auto"` for `honest_min_depth`).
- **Security:** as with any pickle, unpickle only data you trust. A JSON file is data and safe to
  read.
