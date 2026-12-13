---
title: Getting started
description: Install miter and train your first model.
---

## Install

```bash
pip install miter                      # numpy only
pip install "miter[sklearn,pandas]"    # with scikit-learn and pandas support
```

Wheels exist for Linux (x86_64, aarch64), macOS 15+ (arm64, x86_64) and Windows (x64), Python 3.10+. To build
from source you need a C++20 compiler and CMake 3.20+; on macOS also `brew install libomp`.

## Regression

```python
from miter import MiterRegressor

reg = MiterRegressor()                                # symmetric trees, up to 5000, early stopping after 50 rounds
reg.fit(X_train, y_train, eval_set=[(X_val, y_val)])  # without eval_set: no early stopping
pred = reg.predict(X_test)

reg.best_iteration_          # trees kept
reg.feature_importances_     # split counts per feature
```

## Classification

```python
from miter import MiterClassifier

clf = MiterClassifier().fit(X_train, y_train, eval_set=[(X_val, y_val)])
proba = clf.predict_proba(X_test)     # (n, n_classes): binary log-loss or multiclass softmax
labels = clf.predict(X_test)          # original labels, strings included
```

Two classes train one log-loss model; more classes train a native softmax model (one tree per class
and iteration).

## Input

- `X` is a NumPy array (float32 or float64, C or Fortran order), a pandas DataFrame, or Arrow data:
  a pyarrow `Table` / `RecordBatch` / `RecordBatchReader`, a Polars DataFrame, a DuckDB relation or
  any object with `__arrow_c_stream__` (needs `pip install pyarrow`). Arrow input is read without a
  pandas copy and gives the same model as `table.to_pandas()`; dictionary columns (Polars
  `Categorical` / `Enum`, DuckDB `ENUM`) are categorical like pandas `category` columns.
- NaN is a missing value; every split learns where missing values go.
- pandas `category` columns are categorical automatically, or pass
  `categorical_feature=[...]` (indices or names) to `fit`. See [Categorical features](../categorical/).
- With a DataFrame, column names are stored and checked at prediction time.

## What to try next

- The default trains symmetric (oblivious) trees of depth 5, 6 or 8, by the number of training rows (below 5,000 / below 20,000 / more). `grow_policy="leafwise"` switches to
  LightGBM-style best-first trees, which train about twice as fast.
- CatBoost-style CTRs are on for categorical features with more than 4 categories, and for pairs
  of categorical features from 1000 training rows; `max_ctr_complexity=1` keeps single features,
  0 turns CTRs off.

All parameters are on the [Parameters](../parameters/) page.
