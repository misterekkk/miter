"""Scikit-learn-style GBDT estimators for miter."""

from __future__ import annotations

import inspect
import json
import os
import threading
import time
import warnings
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from miter import _core, _keyed, _l10

try:  # scikit-learn is optional: with it the estimators are real sklearn estimators
    from sklearn.base import BaseEstimator as _SklearnBase
    from sklearn.base import ClassifierMixin as _ClassifierMixin
    from sklearn.base import RegressorMixin as _RegressorMixin

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - exercised only without scikit-learn
    _HAS_SKLEARN = False

    class _SklearnBase:  # type: ignore[no-redef]
        pass

    class _ClassifierMixin:  # type: ignore[no-redef]
        pass

    class _RegressorMixin:  # type: ignore[no-redef]
        pass

try:
    from sklearn.exceptions import DataConversionWarning as _DataConversionWarning
    from sklearn.exceptions import NotFittedError
except ImportError:  # pragma: no cover

    class NotFittedError(ValueError, AttributeError):  # type: ignore[no-redef]
        """Raised when predicting with an estimator that has not been fitted."""

    class _DataConversionWarning(UserWarning):  # type: ignore[no-redef]
        pass


from miter.data import (
    Dataset,
    _arrow_predict_inputs,
    _ArrowFrame,
    _as_arrow_frame,
    _factorize_categorical_values,
    _is_named_frame,
    _is_pandas_dataframe,
    _match_legacy_categories,
    _numeric_frame_to_numpy,
    _numeric_matrix_f64,
    _prepare_numeric_1d,
    _try_zero_copy_df_2d,
)

_MAX_LIGNUM_CACHE = 8  # predictors kept per estimator (one per num_iteration)


def _check_input_X(X: Any, *, name: str) -> tuple[int, int]:
    """sklearn-style checks shared by fit and predict; returns (n_rows, n_features).

    The input itself is not converted here (DataFrames keep their columns and categoricals).
    """
    if X is None:
        raise ValueError(f"{name} requires X to be passed, but X is None")
    module = type(X).__module__
    if module.startswith("scipy.sparse") or hasattr(X, "tocsr"):
        raise TypeError(
            f"Sparse input is not supported by {name}; convert it with X.toarray() first"
        )
    if isinstance(X, _ArrowFrame):
        shape = X.shape
    elif _is_pandas_dataframe(X):
        if any(str(dt).startswith("complex") for dt in X.dtypes):
            raise ValueError("Complex data not supported")
        shape = tuple(X.shape)
    else:
        arr = np.asarray(X)
        if np.iscomplexobj(arr):
            raise ValueError("Complex data not supported")
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 2D array, got {arr.ndim}D array instead. Reshape your data either "
                "using array.reshape(-1, 1) if your data has a single feature or "
                "array.reshape(1, -1) if it contains a single sample."
            )
        shape = tuple(arr.shape)
    if shape[0] == 0:
        raise ValueError(f"Found array with 0 sample(s) (shape={shape}) while a minimum of 1 is required.")
    if shape[1] == 0:
        raise ValueError(f"Found array with 0 feature(s) (shape={shape}) while a minimum of 1 is required.")
    return int(shape[0]), int(shape[1])


def _check_target(y: Any, n_rows: int, *, name: str) -> NDArray[Any]:
    if y is None:
        raise ValueError(f"{name} requires y to be passed, but the target y is None")
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] == 1:
        warnings.warn(
            "A column-vector y was passed when a 1d array was expected. Please change the shape "
            "of y to (n_samples,), for example using ravel().",
            _DataConversionWarning,
            stacklevel=4,
        )
        arr = arr.ravel()
    elif arr.ndim != 1:
        raise ValueError(f"y should be a 1d array, got an array of shape {arr.shape} instead.")
    if arr.shape[0] != n_rows:
        raise ValueError(f"X has {n_rows} rows but y has {arr.shape[0]} values")
    if np.iscomplexobj(arr):
        raise ValueError("Complex data not supported")
    return arr


def _check_sample_weight(sample_weight: Any, n_rows: int) -> NDArray[np.float64] | None:
    if sample_weight is None:
        return None
    sw = np.asarray(sample_weight, dtype=np.float64)
    if sw.ndim == 0:
        sw = np.full(n_rows, float(sw))
    if sw.ndim != 1:
        raise ValueError("Sample weights must be 1D array or scalar")
    if sw.shape != (n_rows,):
        raise ValueError(f"sample_weight.shape == {sw.shape}, expected {(n_rows,)}!")
    if not np.all(np.isfinite(sw)) or np.any(sw < 0):
        raise ValueError("sample_weight must be finite and non-negative")
    if not np.any(sw > 0):
        raise ValueError("Sample weights must contain at least one non-zero weight")
    return np.ascontiguousarray(sw)


def _extract_mixed_predict_inputs(
    X: Any,
    model: _core.Model,
    *,
    fitted_on_dataframe: bool,
) -> tuple[
    int,
    list[NDArray[np.float64] | NDArray[np.float32]],
    list[list[str]],
    list[NDArray[np.int32]],
]:
    is_cat = model.is_categorical
    expected_features = model.n_features
    expected_feature_names = model.feature_names
    is_df = _is_pandas_dataframe(X)

    if is_df:
        n_rows, n_features = X.shape
        if n_features != expected_features:
            raise ValueError(
                f"X has {n_features} features, but the model is expecting {expected_features} features as input."
            )
        if fitted_on_dataframe:
            cols = [str(c) for c in X.columns]
            if cols != expected_feature_names:
                raise ValueError(
                    f"Feature names mismatch: expected {expected_feature_names}, got {cols}"
                )
        num_cols: list[NDArray[np.float64] | NDArray[np.float32]] = []
        cat_vocabs: list[list[str]] = []
        cat_indices: list[NDArray[np.int32]] = []
        for j in range(n_features):
            col = X.iloc[:, j]
            if is_cat[j]:
                vocab, codes = _factorize_categorical_values(col, is_pandas=True)
                vocab, codes = _match_legacy_categories(
                    col, vocab, codes, model.cat_feature_categories(j), is_pandas=True
                )
                cat_vocabs.append(vocab)
                cat_indices.append(codes)
            else:
                num_cols.append(_prepare_numeric_1d(col, is_pandas=True, name=expected_feature_names[j]))
        return n_rows, num_cols, cat_vocabs, cat_indices

    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    n_rows, n_features = arr.shape
    if n_features != expected_features:
        raise ValueError(
                f"X has {n_features} features, but the model is expecting {expected_features} features as input."
            )
    num_cols = []
    cat_vocabs = []
    cat_indices = []
    for j in range(n_features):
        col = arr[:, j]
        if is_cat[j]:
            vocab, codes = _factorize_categorical_values(col, is_pandas=False)
            vocab, codes = _match_legacy_categories(col, vocab, codes, model.cat_feature_categories(j), is_pandas=False)
            cat_vocabs.append(vocab)
            cat_indices.append(codes)
        else:
            num_cols.append(_prepare_numeric_1d(col, is_pandas=False, name=expected_feature_names[j], index=j))
    return n_rows, num_cols, cat_vocabs, cat_indices


def _to_numeric_matrix_view(
    X: Any,
    *,
    expected_features: int,
    fitted_on_dataframe: bool,
    expected_feature_names: list[str],
) -> NDArray[np.float64] | NDArray[np.float32]:
    if _is_pandas_dataframe(X):
        n_rows, n_features = X.shape
        if n_features != expected_features:
            raise ValueError(
                f"X has {n_features} features, but the model is expecting {expected_features} features as input."
            )
        if fitted_on_dataframe:
            cols = [str(c) for c in X.columns]
            if cols != expected_feature_names:
                raise ValueError(
                    f"Feature names mismatch: expected {expected_feature_names}, got {cols}"
                )
        arr = _numeric_frame_to_numpy(X)
    else:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        n_rows, n_features = arr.shape
        if n_features != expected_features:
            raise ValueError(
                f"X has {n_features} features, but the model is expecting {expected_features} features as input."
            )

    if arr.dtype == np.float64 and (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
        return arr
    if arr.dtype == np.float32 and (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
        return arr
    return _numeric_matrix_f64(arr, expected_feature_names)



def _lignum_kb_per_tree(model: Any) -> float:
    """Peak memory (KB) of building one tree into lignum, the unit of the budget below.

    Measured 2026-12-04 (RSS during the first predict and live heap of the built predictor) on
    symmetric trees of L leaves with W values each (W = K for shared multiclass rounds): built
    from full trees lignum holds about L * (8W + 64) bytes (nodes in three forms plus the leaf
    table) and peaks at about 4.5 times that while building; built straight from oblivious trees
    (how symmetric trees are stored by default) it holds the leaf table, L * 8W bytes, and peaks
    at about 1.5 times that. Depth 8, K = 6: about 130 KB per tree from full trees, 19 KB from oblivious ones. L is
    the most leaves of any tree of the model.
    """
    k = model.n_classes if (model.objective == _core.Objective.Multiclass and model.n_classes > 1) else 1
    width = k if model.shared_rounds else 1
    leaves, oblivious = _core._lignum_shape(model)
    if oblivious:
        return leaves * 8 * width * 1.5 / 1000 + 0.5
    return leaves * (8 * width + 64) * 4.5 / 1000


def _lignum_parts(model: Any, n_iter: int) -> list[tuple[int, int]] | None:
    """Ranges of rounds [first, last) to build one at a time, or None when the model fits the
    budget (env MITER_LIGNUM_MAX_MB, default 512; 0 = never split)."""
    budget_mb = _lignum_budget_mb()
    k = model.n_classes if (model.objective == _core.Objective.Multiclass and model.n_classes > 1) else 1
    rounds = min(model.best_iteration if n_iter == 0 else n_iter, model.n_rounds)
    built_per_round = 1 if model.shared_rounds else k
    kb_per_round = built_per_round * _lignum_kb_per_tree(model)
    if budget_mb <= 0 or rounds * kb_per_round <= budget_mb * 1000:
        return None
    step = max(1, int(budget_mb * 1000 // kb_per_round))
    return [(r, min(r + step, rounds)) for r in range(0, rounds, step)]


_MixedInputs = tuple[int, list[Any], list[list[str]], list[NDArray[np.int32]]]
_DenseInputs = NDArray[np.float32] | NDArray[np.float64]


def _prepare_predict_inputs(
    model: Any, X: Any, fitted_on_df: bool
) -> tuple[_MixedInputs | None, _DenseInputs | None]:
    """Prepare inputs uniformly for lignum and the fallback evaluator (zero-copy or columnar)."""
    if isinstance(X, _ArrowFrame):  # columns one by one, numeric ones as views of Arrow buffers
        return _arrow_predict_inputs(X, model, fitted_on_dataframe=fitted_on_df), None
    if any(model.is_categorical):
        return _extract_mixed_predict_inputs(X, model, fitted_on_dataframe=fitted_on_df), None
    arr_zc = _try_zero_copy_df_2d(X) if _is_pandas_dataframe(X) else None
    if _is_pandas_dataframe(X) and arr_zc is None:
        # Several blocks or dtypes: columns go to lignum one by one, without a 2D copy.
        return _extract_mixed_predict_inputs(X, model, fitted_on_dataframe=fitted_on_df), None
    if arr_zc is not None and fitted_on_df:
        cols = [str(c) for c in X.columns]
        if cols != model.feature_names:
            raise ValueError(f"Feature names mismatch: expected {model.feature_names}, got {cols}")
    arr = (
        arr_zc
        if arr_zc is not None
        else _to_numeric_matrix_view(
            X,
            expected_features=model.n_features,
            fitted_on_dataframe=fitted_on_df,
            expected_feature_names=model.feature_names,
        )
    )
    return None, arr


def _eval_raw(
    model: Any,
    mixed: _MixedInputs | None,
    dense: _DenseInputs | None,
    n_iter: int,
    n_jobs: int | None = None,
) -> NDArray[np.float64]:
    """Raw scores from miter's own evaluator; n_jobs None = the model's n_jobs."""
    if mixed is not None:
        n_rows, num_cols, cat_vocabs, cat_indices = mixed
        return _core.predict_raw_mixed(model, n_rows, num_cols, cat_vocabs, cat_indices, n_iter, n_jobs)
    assert dense is not None
    if dense.dtype == np.float32:
        return _core.predict_raw_f32(model, cast(NDArray[np.float32], dense), n_iter, n_jobs)
    return _core.predict_raw_f64(model, cast(NDArray[np.float64], dense), n_iter, n_jobs)


def _check_validation_fraction(value: Any) -> None:
    """validation_fraction must be None, a float in (0, 1) or an int >= 1 (a number of rows)."""
    if value is None:
        return
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"validation_fraction must be None, a float in (0, 1) or an int >= 1, got {value!r}")
    if isinstance(value, (int, np.integer)):
        if int(value) < 1:
            raise ValueError(f"validation_fraction as a number of rows must be >= 1, got {value!r}")
        return
    if isinstance(value, (float, np.floating)) and 0.0 < float(value) < 1.0:
        return
    raise ValueError(f"validation_fraction must be None, a float in (0, 1) or an int >= 1, got {value!r}")


def _validation_split(
    n_rows: int, value: float | int, random_state: int, classes: NDArray[np.float64] | None
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """(training rows, validation rows), each in the original row order, for validation_fraction.

    `value` is a fraction in (0, 1) or a number of rows. With `classes` (the encoded class of each
    row) the split is stratified: every class gets its share of the validation rows (largest
    remainder, so the total is exact) but keeps at least one training row. The rows are drawn with
    numpy's default generator seeded with `random_state`: the same data and seed give the same split
    on every platform, with or without scikit-learn.
    """
    if isinstance(value, (int, np.integer)):
        n_val = int(value)
    else:
        n_val = int(np.floor(float(value) * n_rows + 0.5))
    if n_val < 1 or n_val > n_rows - 1:
        raise ValueError(
            f"validation_fraction={value!r} gives {n_val} validation rows out of {n_rows}: at least "
            "one validation row and one training row are needed"
        )
    rng = np.random.default_rng(int(random_state))
    if classes is None:
        val = np.sort(rng.permutation(n_rows)[:n_val])
    else:
        labels, inverse, counts = np.unique(classes, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(-1)
        quota = counts * (n_val / n_rows)
        take = np.floor(quota).astype(np.int64)
        left = n_val - int(take.sum())
        if left > 0:  # largest remainders first; ties by class order (stable sort)
            order = np.argsort(-(quota - take), kind="stable")
            take[order[:left]] += 1
        take = np.minimum(take, counts - 1)  # every class keeps a training row
        if int(take.sum()) < 1:
            raise ValueError(
                f"validation_fraction={value!r} leaves no validation row: every class "
                f"({len(labels)}) has too few rows to give one and keep one for training"
            )
        parts = []
        for c in range(len(labels)):
            rows = np.flatnonzero(inverse == c)
            parts.append(rows[rng.permutation(len(rows))[: int(take[c])]])
        val = np.sort(np.concatenate(parts))
    is_val = np.zeros(n_rows, dtype=bool)
    is_val[val] = True
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def _resolve_honest_min_depth(value: Any) -> int:
    """honest_min_depth -> the core value: -1 off, -2 auto, 0..8 on.

    "auto" (the default) is stage 4's H3: honest split selection from depth 3 for binary fits of
    symmetric trees with at most 1,000 training rows, off elsewhere. None means "auto" too (the
    default), not "off" as for early_stopping_rounds and time_limit: pass "off" to turn it off.
    """
    if value is None:
        value = "auto"
    if value == "off":
        return -1
    if value == "auto":
        return -2
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= 8:
        raise ValueError(f"honest_min_depth must be None, 'off', 'auto' or an int in [0, 8], got {value!r}")
    return int(value)


_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
# Oblique direction search on fewer sampled rows is close to random (1 row: no oblique split).
_MIN_OBLIQUE_SAMPLE_ROWS = 64


def _int_param(name: str, value: Any, lo: int = _INT32_MIN, hi: int = _INT32_MAX) -> int:
    """An integer parameter: an int (or an integral float such as 100.0) in [lo, hi]. Bools,
    fractional floats and strings are refused (int() would turn True into 1 and 2.7 into 2)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if isinstance(value, (int, np.integer)):
        v = int(value)
    elif isinstance(value, (float, np.floating)) and float(value).is_integer():
        v = int(value)
    else:
        raise ValueError(f"{name} must be an int, got {value!r}")
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value!r}")
    return v


def _bool_param(name: str, value: Any) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return bool(value)


def _lignum_budget_mb() -> float:
    """MITER_LIGNUM_MAX_MB (default 512; 0 or less = never split), as a number of MB."""
    text = os.environ.get("MITER_LIGNUM_MAX_MB", "512")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"MITER_LIGNUM_MAX_MB must be a number of MB, got {text!r}") from None
    if not np.isfinite(value):
        raise ValueError(f"MITER_LIGNUM_MAX_MB must be a finite number of MB, got {text!r}")
    return value


def _default_feature_names(n_features: int) -> list[str]:
    """The names a model fitted on an array gets (a DataFrame's are its column names)."""
    return [f"f{j}" for j in range(n_features)]


def _class_labels_to_text(classes: NDArray[Any]) -> tuple[str, list[str]] | None:
    """(numpy dtype string, labels as text) that the model file keeps for `load_model`.

    ("", []) for the labels 0..K-1 as integers, which a model file without labels means; None
    for labels whose type cannot be written back exactly (they load as 0..K-1).
    """
    kind = classes.dtype.kind
    if kind in "iu" and np.array_equal(classes, np.arange(len(classes))):
        return "", []
    if kind == "b":
        return classes.dtype.str, ["True" if bool(v) else "False" for v in classes]
    if kind in "iu":
        return classes.dtype.str, [str(int(v)) for v in classes]
    if kind == "f" and classes.dtype.itemsize <= 8:
        return classes.dtype.str, [repr(float(v)) for v in classes]
    if kind == "U":
        return classes.dtype.str, [str(v) for v in classes]
    if kind == "O" and all(isinstance(v, str) for v in classes):
        return "object", [str(v) for v in classes]
    return None


def _class_labels_from_text(type_str: str, values: list[str]) -> NDArray[Any]:
    """Inverse of _class_labels_to_text."""
    if type_str == "object":
        return np.array(values, dtype=object)
    dtype = np.dtype(type_str)
    if dtype.kind == "b":
        return np.array([v == "True" for v in values], dtype=dtype)
    return np.array(values).astype(dtype)


def _warn_feature_names(est: Any, X: Any) -> None:
    """scikit-learn's warnings when fit and predict disagree on DataFrame versus array input
    (column names are checked only when both are DataFrames)."""
    is_df = _is_named_frame(X)
    fitted_on_df = getattr(est, "_fitted_on_dataframe", False)
    if fitted_on_df and not is_df:
        warnings.warn(
            f"X does not have valid feature names, but {type(est).__name__} was fitted with "
            "feature names",
            UserWarning,
            stacklevel=4,
        )
    elif is_df and not fitted_on_df:
        warnings.warn(
            f"X has feature names, but {type(est).__name__} was fitted without feature names",
            UserWarning,
            stacklevel=4,
        )


def _estimator_params_from_core(model: _core.Model) -> dict[str, Any]:
    """Estimator parameters read back from the fitted core parameters of `model`.

    The core holds the values the fit used. Where a default resolves to them, the default is
    given back: None for the tree-shape defaults (min_data_in_leaf, lambda_l2, m_mult) when they
    equal the shape's value, and "auto" for honest_min_depth when it is off or 3 on a binary
    symmetric fit. What this cannot recover is stored with the model (`_stored_estimator_params`).
    """
    p = model.params
    symmetric = p.grow_policy == _core.GrowPolicy.Symmetric

    def shape_default(value: Any, sym_value: Any, lw_value: Any) -> Any:
        return None if value == (sym_value if symmetric else lw_value) else value

    honest: int | str = p.honest_min_depth
    if p.honest_min_depth < 0 or (
        p.honest_min_depth == 3 and symmetric and model.objective == _core.Objective.Binary
    ):
        honest = "auto"
    return dict(
        n_estimators=p.n_estimators,
        learning_rate=p.learning_rate,
        num_leaves=p.num_leaves,
        max_depth=p.max_depth,
        grow_policy="symmetric" if p.grow_policy == _core.GrowPolicy.Symmetric else "leafwise",
        min_data_in_leaf=shape_default(p.min_data_in_leaf, 1, 20),
        min_sum_hessian_in_leaf=p.min_sum_hessian_in_leaf,
        lambda_l2=shape_default(p.lambda_l2, 3.0, 1.0),
        min_gain_to_split=p.min_gain_to_split,
        max_bin=p.max_bin,
        max_cat_to_onehot=p.max_cat_to_onehot,
        min_data_per_group=p.min_data_per_group,
        max_categories=p.max_categories,
        cat_smooth=p.cat_smooth,
        cat_l2=p.cat_l2,
        max_cat_threshold=p.max_cat_threshold,
        m_mult=shape_default(p.m_mult, 4, 2),
        k_proj=p.k_proj,
        early_stopping_rounds=None if p.early_stopping_rounds == 0 else p.early_stopping_rounds,
        early_stopping_rate=p.early_stopping_rate,
        early_stopping_offset=p.early_stopping_offset,
        time_limit=None if p.time_limit <= 0.0 else p.time_limit,
        n_jobs=p.n_jobs,
        random_state=p.random_state,
        feature_fraction=p.feature_fraction,
        bagging_fraction=p.bagging_fraction,
        extra_trees=p.extra_trees,
        oblique_sample_rows=p.oblique_sample_rows,
        efb=p.efb,
        max_ctr_complexity=("auto" if p.max_ctr_complexity == -1 else p.max_ctr_complexity),
        ctr_prior_weight=p.ctr_prior_weight,
        ctr_n_permutations=p.ctr_n_permutations,
        ctr_max_borders=p.ctr_max_borders,
        ctr_min_cardinality=p.ctr_min_cardinality,
        ctr_model_size_reg=p.ctr_model_size_reg,
        ctr_max_combo_partners=p.ctr_max_combo_partners,
        ctr_combo_min_rows=p.ctr_combo_min_rows,
        quantizer={
            _core.QuantizerMode.Quantile: "quantile",
            _core.QuantizerMode.Auto: "auto",
            _core.QuantizerMode.AutoDataset: "auto_dataset",
        }.get(p.quantizer_mode, "linear"),
        multiclass_trees={
            _core.MulticlassTrees.PerClass: "per_class",
            _core.MulticlassTrees.Shared: "shared",
        }.get(p.multiclass_trees, "auto"),
        honest_min_depth=honest,
        record_train_loss=False,
        # Not a core parameter: None (the default) is given back, so a default fit stores nothing
        # and its model file is unchanged; another value is stored (_estimator_params_to_store).
        validation_fraction=None,
    )


def _jsonable_param(value: Any) -> Any:
    """A parameter value as a JSON scalar, or a ValueError if it has none."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return float(value)
    raise ValueError(f"not a JSON scalar: {value!r}")


def _estimator_params_to_store(est: Any, model: _core.Model) -> str:
    """JSON of the estimator's parameters that the core parameters do not give back (empty when
    all do, so the model file of such a fit is unchanged): "auto" and "adaptive" settings that
    resolved to other values, an explicit value equal to a default. record_train_loss is not
    stored: it changes no model, and its model files stay identical."""
    from_core = _estimator_params_from_core(model)
    stored: dict[str, Any] = {}
    for name, value in est.get_params().items():
        if name == "record_train_loss" or (name in from_core and _same_param(value, from_core[name])):
            continue
        try:
            stored[name] = _jsonable_param(value)
        except ValueError:
            continue
    return json.dumps(stored, sort_keys=True) if stored else ""


def _same_param(a: Any, b: Any) -> bool:
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return type(a) is type(b) and a == b
    return bool(a == b) and isinstance(a, (bool, np.bool_)) == isinstance(b, (bool, np.bool_))


def _stored_estimator_params(model: _core.Model) -> dict[str, Any]:
    """The parameters stored with `model` (see `_estimator_params_to_store`); unknown names, from
    a newer miter, are skipped."""
    text = model.estimator_params
    if not text:
        return {}
    try:
        stored = json.loads(text)
    except ValueError:
        warnings.warn("The model file's estimator_params are not valid JSON; ignored", UserWarning, stacklevel=3)
        return {}
    if not isinstance(stored, dict):
        return {}
    return {k: v for k, v in stored.items() if k in _ESTIMATOR_PARAM_NAMES}


_EXP_SYMMETRIC_SWITCHES = (
    "MITER_EXP_UGAIN",
    "MITER_EXP_A2",
    "MITER_EXP_LOO_F",
    "MITER_EXP_MAXT",
    "MITER_EXP_PSEL",
    "MITER_EXP_A1",
    "MITER_EXP_B2",
    "MITER_EXP_OBL_QBINS",
    "MITER_EXP_SMALLH",
    "MITER_EXP_BRD",
    "MITER_EXP_MC",
)


def _warn_exp_switches_leafwise() -> None:
    """One warning per fit when a research switch is set but the trees are leaf-wise (it has no effect
    there; its value is still validated by the core, so an invalid value raises)."""
    on = [k for k in _EXP_SYMMETRIC_SWITCHES if os.environ.get(k, "") not in ("", "0")]
    # MITER_EXP_STEP=refit is Python-side and runs for every grow policy; "snr" needs the symmetric
    # trees' statistics. MITER_EXP_EBCAT acts on leaf-wise categorical splits too (with "smooth"),
    # but its "pen" and "ctr" tokens are symmetric only (outside audit 2026-12-07, Bug 8).
    if os.environ.get("MITER_EXP_STEP", "") == "snr":
        on.append("MITER_EXP_STEP=snr")
    eb = [t.strip() for t in os.environ.get("MITER_EXP_EBCAT", "").split(",")]
    if "full" in eb or "pen" in eb or "ctr" in eb:
        on.append("MITER_EXP_EBCAT's pen/ctr tokens")
    if on:
        warnings.warn(
            f"{', '.join(on)} set but grow_policy='leafwise': these research switches act on symmetric "
            "trees only and are ignored for this fit",
            RuntimeWarning,
            stacklevel=4,  # _warn -> _fit_impl -> fit -> caller
        )


def _shared_multiclass(objective: Any, n_classes: int, params: Any) -> bool:
    """Whether a fit grows one shared symmetric structure per round (the core's use_shared_multiclass)."""
    mode = params.multiclass_trees
    return bool(
        objective == _core.Objective.Multiclass
        and params.grow_policy == _core.GrowPolicy.Symmetric
        and params.bagging_fraction >= 1.0
        and n_classes <= 64
        and (
            mode == _core.MulticlassTrees.Shared
            or (mode == _core.MulticlassTrees.Auto and n_classes >= 4)
        )
    )


def _mc_exact(objective: Any, n_classes: int, params: Any, n_rows: int) -> bool:
    """MITER_EXP_MC=shex (core/exp_mc.hpp): whether this fit's shared trees are scored exactly, on K
    stacked class copies of the rows; that needs K * 2^depth <= 65536 (16-bit leaf ids; every shared fit, K <= 64)."""
    if os.environ.get("MITER_EXP_MC", "") != "shex" or not _shared_multiclass(objective, n_classes, params):
        return False
    depth = params.max_depth if params.max_depth > 0 else (5 if n_rows < 5000 else (6 if n_rows < 20000 else 8))
    depth = min(max(depth, 1), 8)
    return n_classes * 2**depth <= 65536


def _brd_tokens() -> set[str]:
    return {t.strip() for t in os.environ.get("MITER_EXP_BRD", "").split(",")}


def _v4_unit_prior() -> bool:
    """MITER_EXP_BRD with ``units`` (research switch: the V4 engine's leaves use the unit prior). V4 is defined
    at lambda_l2 = 1 (R2 diag 2026-12-07; owner 2026-12-16): an unset lambda_l2 of symmetric trees is 1 there,
    not 3, and the TabArena wrapper does not tune it."""
    return "units" in _brd_tokens()


def _v4_no_lambda() -> bool:
    """MITER_EXP_BRD with ``units`` and ``nolam`` (research switch): the engine reads no lambda_l2; every
    statistic uses the leaves' unit prior (lambda_l2 = 1)."""
    t = _brd_tokens()
    return "units" in t and "nolam" in t


def _warn_mc_noops(objective: Any, n_classes: int, params: Any, n_rows: int) -> None:
    """MITER_EXP_MC=shex (research switch): one warning when it does not act on this fit."""
    if os.environ.get("MITER_EXP_MC", "") != "shex":
        return  # unset/"0"; any other value is rejected by the core at fit
    if objective != _core.Objective.Multiclass:
        return
    if os.environ.get("MITER_EXP_MCR6", "") not in ("", "0") and n_classes >= 3:
        return  # MC_R6 grows one stacked tree per round for every K >= 3 (booster.cpp mcr6_on)
    if not _shared_multiclass(objective, n_classes, params):
        why = "per-class trees (multiclass_trees='per_class', or 'auto' below 4 classes)"
    elif not _mc_exact(objective, n_classes, params, n_rows):
        why = (
            f"{n_classes} classes x 2^max_depth leaves exceed the 65536 (class, leaf) cells of the exact "
            "scorer; this fit grows the shared trees on the random-projection sketch"
        )
    else:
        return
    warnings.warn(f"MITER_EXP_MC=shex has no effect on this fit: {why}", RuntimeWarning, stacklevel=4)


def _warn_brd_noops(
    objective: Any,
    n_classes: int,
    params: Any,
    weighted: bool,
    has_eval: bool,
    has_cats: bool,
    n_rows: int = 0,
) -> None:
    """MITER_EXP_BRD (research switch): one warning per fit naming the tokens that do nothing for this
    fit (their scope, notes/miter_v2/PORT_W1.md). The value itself is validated by the core."""
    raw = os.environ.get("MITER_EXP_BRD", "")
    if raw in ("", "0"):
        return
    toks = set(raw.split(","))
    if "all" in toks:
        toks = {"units", "phi", "sparsebin", "stop", "mccal", "catsc", "obl"}
    reg = objective == _core.Objective.Regression
    mc = objective == _core.Objective.Multiclass
    shared = _shared_multiclass(objective, n_classes, params)
    # MITER_EXP_MC=shex: the shared structure sees the classes' own g and h (phi, catsc act).
    sketch = shared and not _mc_exact(objective, n_classes, params, n_rows)
    why: list[str] = []
    if "units" in toks and reg and not weighted:
        why.append("units (squared loss, unit weights: lambda is already in one row's units)")
    if "phi" in toks and (reg or weighted or sketch):
        why.append("phi (classification without sample weights, not sketch-scored shared trees)")
    if "sparsebin" in toks and not has_cats:
        why.append("sparsebin (no categorical columns)")
    if "stop" in toks and (has_eval or shared):
        why.append("stop (no eval_set, no shared multiclass trees)")
    if "stopv" in toks and shared:
        why.append("stopv (no shared multiclass trees)")
    smallh = os.environ.get("MITER_EXP_SMALLH", "") not in ("", "0")
    if "mccal" in toks and (not mc or shared or smallh):
        why.append("mccal (per-class multiclass trees without SMALLH, whose streams are per class already)")
    if "catsc" in toks and (reg or sketch or not has_cats):
        why.append("catsc (classification with categorical columns, not sketch-scored shared trees)")
    if ("bp" in toks or "core" in toks) and shared and ("shexbp" not in toks or sketch):
        why.append("bp (shared multiclass trees keep the booster's K Newton leaf vectors; shexbp under MC=shex)")
    if "shexbp" in toks and not (shared and not sketch):
        why.append("shexbp (shared multiclass trees under MITER_EXP_MC=shex only)")
    if "sbtau" in toks and shared and ("shexbp" not in toks or sketch):
        why.append("sbtau (tau^2 feeds the bp leaves; shared trees have them only with shexbp under MC=shex)")
    if "obl" in toks and params.m_mult == 0:
        why.append("obl (m_mult=0: no oblique candidates)")
    if ("obldual0" in toks or "oblfaith" in toks) and os.environ.get("MITER_EXP_QB", "") in ("", "0"):
        why.append("obldual0 (no MITER_EXP_QB dual copies to leave out of the oblique pool)")
    if why:
        warnings.warn(
            "MITER_EXP_BRD tokens with no effect on this fit: " + "; ".join(why),
            RuntimeWarning,
            stacklevel=4,  # _warn -> _fit_impl -> fit -> caller
        )
    if "obl" in toks and os.environ.get("MITER_EXP_OBLW", "") in ("g", "wg"):
        warnings.warn(
            "MITER_EXP_BRD=obl with MITER_EXP_OBLW=g: obl whitens the Newton direction of the gradient "
            "weights as if it were a random draw (the BRD v2.1 prototype whitens a random u only)",
            RuntimeWarning,
            stacklevel=4,
        )


# MITER_EXP_ES=pz0: one-sided 2.5 % normal quantile, as kLimitZ in src/core/exp_step.hpp.
_LIMIT_Z = 1.959963984540054


def _exp_step_attributes(est: Any, result: _core.TrainResult) -> None:
    """Research switches MITER_EXP_ES / MITER_EXP_STEP / MITER_EXP_ESPICK (off by default; nothing is
    set when off).

    MITER_EXP_ES=pz0: ``limit_improvement_z_`` is the paired z of the per-row validation-loss
    improvement over the last patience window when the fit ran all ``n_estimators`` rounds (NaN
    otherwise) and ``still_improving_at_limit_`` whether it is above the one-sided 2.5 % bar; then
    one warning suggests a larger round budget or learning rate. MITER_EXP_STEP=snr: ``step_lr_`` is
    the learning rate of every round trained (MITER_EXP_STEP=refit: see ``_fit_impl``).
    MITER_EXP_ESPICK=auc: a binary fit with a validation set and early stopping keeps the round with
    the best validation AUC up to the stop (the stop rule stays on the log-loss; with
    MITER_EXP_STEP=refit the pick is on the refit's curve). ``best_iteration_metric_`` names the
    metric that chose ``best_iteration_``: "auc", the loss ("logloss" / "l2") when the AUC is
    undefined (single-class validation) or the switch does not apply, None when no round was chosen
    (no validation set or no early stopping). ``val_auc_``: the validation AUC of every round
    trained (NaN off the AUC schedule; empty when the switch does not apply).
    """
    if os.environ.get("MITER_EXP_ES", "") not in ("", "0"):
        z = float(result.es_limit_z)
        est.limit_improvement_z_ = z
        est.still_improving_at_limit_ = bool(z > _LIMIT_Z)
        if est.still_improving_at_limit_:
            warnings.warn(
                f"the validation loss was still improving significantly when training reached "
                f"n_estimators={est.n_estimators} (paired z = {z:.1f} over the last "
                f"{result.es_limit_window} rounds): raise n_estimators or learning_rate",
                UserWarning,
                stacklevel=4,  # _exp_step_attributes -> _fit_impl -> fit -> caller
            )
    if os.environ.get("MITER_EXP_STEP", "") == "snr":
        est.step_lr_ = list(result.step_lr)
    if os.environ.get("MITER_EXP_ESPICK", "") not in ("", "0"):
        est.best_iteration_metric_ = result.best_iteration_metric or None
        est.val_auc_ = list(result.valid_auc)


# Parameters added since miter 0.1.0, with the value that reproduces the behaviour of a model
# fitted before each was added (audit 2026-12-07 M1). Used for pickles that lack them.
_PICKLE_PARAM_DEFAULTS: dict[str, Any] = {
    "efb": False,
    "ctr_min_cardinality": 0,
    "ctr_max_combo_partners": 0,
    "ctr_combo_min_rows": 0,
    "multiclass_trees": "per_class",
    "honest_min_depth": "off",
    "early_stopping_rate": 0.0,
    "early_stopping_offset": 0,
    "record_train_loss": True,
}


class _BaseMiterEstimator(_SklearnBase):
    """Shared training, prediction, parameter, and JSON I/O logic."""

    _objective: _core.Objective

    def __init__(
        self,
        *,
        n_estimators: int = 5000,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = -1,
        grow_policy: str = "symmetric",
        min_data_in_leaf: int | None = None,
        min_sum_hessian_in_leaf: float = 1e-3,
        lambda_l2: float | None = None,
        min_gain_to_split: float = 0.0,
        max_bin: int = 255,
        max_cat_to_onehot: int = 4,
        min_data_per_group: int = 1,
        max_categories: int = 253,
        cat_smooth: float = 10.0,
        cat_l2: float = 10.0,
        max_cat_threshold: int = 32,
        m_mult: int | None = None,
        k_proj: int = 0,
        feature_fraction: float = 1.0,
        bagging_fraction: float = 1.0,
        extra_trees: bool = False,
        oblique_sample_rows: int = 65536,
        efb: bool = True,
        max_ctr_complexity: int | str = 2,
        ctr_prior_weight: float = 1.0,
        ctr_n_permutations: int = 4,
        ctr_max_borders: int = 15,
        ctr_min_cardinality: int = 4,
        ctr_model_size_reg: float = 0.5,
        ctr_max_combo_partners: int = 4,
        ctr_combo_min_rows: int = 1000,
        quantizer: str = "linear",
        multiclass_trees: str = "auto",
        honest_min_depth: int | str | None = "auto",
        early_stopping_rounds: int | str | None = 50,
        early_stopping_rate: float = 0.0,
        early_stopping_offset: int = 0,
        validation_fraction: float | int | None = None,
        time_limit: float | None = None,
        record_train_loss: bool = False,
        n_jobs: int = -1,
        random_state: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.grow_policy = grow_policy
        self.min_data_in_leaf = min_data_in_leaf
        self.min_sum_hessian_in_leaf = min_sum_hessian_in_leaf
        self.lambda_l2 = lambda_l2
        self.min_gain_to_split = min_gain_to_split
        self.max_bin = max_bin
        self.max_cat_to_onehot = max_cat_to_onehot
        self.min_data_per_group = min_data_per_group
        self.max_categories = max_categories
        self.cat_smooth = cat_smooth
        self.cat_l2 = cat_l2
        self.max_cat_threshold = max_cat_threshold
        self.m_mult = m_mult
        self.k_proj = k_proj
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.extra_trees = extra_trees
        self.oblique_sample_rows = oblique_sample_rows
        self.efb = efb
        self.max_ctr_complexity = max_ctr_complexity
        self.ctr_prior_weight = ctr_prior_weight
        self.ctr_n_permutations = ctr_n_permutations
        self.ctr_max_borders = ctr_max_borders
        self.ctr_min_cardinality = ctr_min_cardinality
        self.ctr_model_size_reg = ctr_model_size_reg
        self.ctr_max_combo_partners = ctr_max_combo_partners
        self.ctr_combo_min_rows = ctr_combo_min_rows
        self.quantizer = quantizer
        self.multiclass_trees = multiclass_trees
        self.honest_min_depth = honest_min_depth
        self.early_stopping_rounds = early_stopping_rounds
        self.early_stopping_rate = early_stopping_rate
        self.early_stopping_offset = early_stopping_offset
        self.validation_fraction = validation_fraction
        self.time_limit = time_limit
        self.record_train_loss = record_train_loss
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _build_params(self) -> _core.Params:
        for name in ("feature_fraction", "bagging_fraction"):
            value = float(getattr(self, name))
            if not (0.0 < value <= 1.0):  # also rejects NaN
                raise ValueError(f"{name} must be in (0, 1], got {getattr(self, name)!r}")
        p = _core.Params()
        p.n_estimators = _int_param("n_estimators", self.n_estimators)
        p.learning_rate = float(self.learning_rate)
        p.num_leaves = _int_param("num_leaves", self.num_leaves)
        p.max_depth = _int_param("max_depth", self.max_depth)
        if p.max_depth == 0 or p.max_depth < -1:
            # 0 and other negatives silently meant 6 (symmetric) or no split (leaf-wise).
            raise ValueError(f"max_depth must be -1 (the default depth: 5 / 6 / 8 by training rows for symmetric trees, no limit for leaf-wise) or >= 1, got {self.max_depth!r}")
        if self.grow_policy == "leafwise":
            p.grow_policy = _core.GrowPolicy.Leafwise
        elif self.grow_policy == "symmetric":
            p.grow_policy = _core.GrowPolicy.Symmetric
        else:
            raise ValueError(
                f"Unknown grow_policy: {self.grow_policy!r} (expected 'leafwise' or 'symmetric')"
            )
        # None = the default of the tree shape: symmetric trees (the default) use the
        # S6_M4 setting (min_data_in_leaf 1, lambda_l2 3, m_mult 4); leaf-wise trees keep 20 / 1 / 2.
        symmetric = self.grow_policy == "symmetric"
        p.min_data_in_leaf = (
            (1 if symmetric else 20)
            if self.min_data_in_leaf is None
            else _int_param("min_data_in_leaf", self.min_data_in_leaf)
        )
        p.min_sum_hessian_in_leaf = float(self.min_sum_hessian_in_leaf)
        # Under the V4 engine (MITER_EXP_BRD=units, research switch) the unset value is 1: V4 is defined
        # at lambda_l2 = 1 (the leaves use the unit prior; lambda still enters the level noise and the
        # cut ranking, V4 audit #7). Without the switch nothing changes.
        p.lambda_l2 = (
            ((1.0 if _v4_unit_prior() else 3.0) if symmetric else 1.0)
            if self.lambda_l2 is None
            else float(self.lambda_l2)
        )
        if symmetric and _v4_no_lambda():
            # MITER_EXP_BRD=nolam: the engine reads no lambda (its unit prior is lambda_l2 = 1).
            if self.lambda_l2 is not None and float(self.lambda_l2) != 1.0:
                warnings.warn(
                    f"miter: lambda_l2={self.lambda_l2!r} is ignored under MITER_EXP_BRD=nolam (the V4 "
                    "statistics use the leaves' unit prior, lambda_l2 = 1)",
                    UserWarning,
                    stacklevel=3,
                )
            p.lambda_l2 = 1.0
        p.min_gain_to_split = float(self.min_gain_to_split)
        p.max_bin = _int_param("max_bin", self.max_bin)
        p.max_cat_to_onehot = _int_param("max_cat_to_onehot", self.max_cat_to_onehot)
        p.min_data_per_group = _int_param("min_data_per_group", self.min_data_per_group)
        p.max_categories = _int_param("max_categories", self.max_categories)
        p.cat_smooth = float(self.cat_smooth)
        p.cat_l2 = float(self.cat_l2)
        p.max_cat_threshold = _int_param("max_cat_threshold", self.max_cat_threshold)
        p.m_mult = (4 if symmetric else 2) if self.m_mult is None else _int_param("m_mult", self.m_mult)
        p.oblique_max_depth = -1
        if isinstance(self.k_proj, (bool, np.bool_)) or self.k_proj not in (0, 2, 3):
            raise ValueError(f"k_proj must be 0 (2 or 3 at random), 2 or 3, got {self.k_proj!r}")
        p.k_proj = int(self.k_proj)
        if self.early_stopping_rounds == "adaptive":
            p.early_stopping_rounds = 50  # replaced in fit, once the number of training rows is known
        elif isinstance(self.early_stopping_rounds, str):
            raise ValueError(f"early_stopping_rounds must be an int, None or 'adaptive', got {self.early_stopping_rounds!r}")
        else:
            p.early_stopping_rounds = (
                0
                if self.early_stopping_rounds is None
                else _int_param("early_stopping_rounds", self.early_stopping_rounds)
            )
        if not (np.isfinite(self.early_stopping_rate) and self.early_stopping_rate >= 0.0):
            raise ValueError(f"early_stopping_rate must be finite and >= 0, got {self.early_stopping_rate!r}")
        p.early_stopping_rate = float(self.early_stopping_rate)
        p.early_stopping_offset = _int_param("early_stopping_offset", self.early_stopping_offset, lo=0)
        _check_validation_fraction(self.validation_fraction)
        if self.time_limit is None:
            p.time_limit = 0.0
        else:
            tl = float(self.time_limit)
            if isinstance(self.time_limit, bool) or not (np.isfinite(tl) and tl >= 0.0):
                # inf / nan cannot be written to the model file (it could not be loaded again).
                raise ValueError(f"time_limit must be None or a finite number >= 0, got {self.time_limit!r}")
            p.time_limit = tl
        if not isinstance(self.record_train_loss, (bool, np.bool_)):
            raise ValueError(f"record_train_loss must be a bool, got {self.record_train_loss!r}")
        p.record_train_loss = bool(self.record_train_loss)
        p.n_jobs = _int_param("n_jobs", self.n_jobs)
        p.random_state = _int_param("random_state", self.random_state, lo=0, hi=2**64 - 1)
        p.feature_fraction = float(self.feature_fraction)
        p.bagging_fraction = float(self.bagging_fraction)
        p.extra_trees = _bool_param("extra_trees", self.extra_trees)  # bool("False") is True
        osr = _int_param("oblique_sample_rows", self.oblique_sample_rows, lo=0)
        if 0 < osr < _MIN_OBLIQUE_SAMPLE_ROWS:
            raise ValueError(
                f"oblique_sample_rows must be 0 (off) or >= {_MIN_OBLIQUE_SAMPLE_ROWS}, got {self.oblique_sample_rows!r}"
            )
        p.oblique_sample_rows = osr
        p.efb = _bool_param("efb", self.efb)
        if isinstance(self.max_ctr_complexity, str):
            if self.max_ctr_complexity != "auto":
                raise ValueError(
                    "max_ctr_complexity must be 'auto' or an int in [-1, 3], "
                    f"got {self.max_ctr_complexity!r}"
                )
            p.max_ctr_complexity = _core.CTR_COMPLEXITY_AUTO
        elif isinstance(self.max_ctr_complexity, bool) or not isinstance(
            self.max_ctr_complexity, (int, np.integer)
        ):
            raise ValueError(
                "max_ctr_complexity must be 'auto' or an int in [-1, 3], "
                f"got {self.max_ctr_complexity!r}"
            )
        else:
            mcc = int(self.max_ctr_complexity)
            if mcc < -1 or mcc > 3:
                raise ValueError(f"max_ctr_complexity must be -1 (auto) or in [0, 3], got {mcc}")
            p.max_ctr_complexity = mcc
        p.ctr_prior_weight = float(self.ctr_prior_weight)
        p.ctr_n_permutations = _int_param("ctr_n_permutations", self.ctr_n_permutations)
        p.ctr_max_borders = _int_param("ctr_max_borders", self.ctr_max_borders)
        p.ctr_min_cardinality = _int_param("ctr_min_cardinality", self.ctr_min_cardinality, lo=0)
        reg = float(self.ctr_model_size_reg)
        if not np.isfinite(reg) or reg < 0.0:
            raise ValueError(
                f"ctr_model_size_reg must be finite and >= 0, got {self.ctr_model_size_reg!r}"
            )
        p.ctr_model_size_reg = reg
        p.ctr_max_combo_partners = _int_param("ctr_max_combo_partners", self.ctr_max_combo_partners, lo=0)
        p.ctr_combo_min_rows = _int_param("ctr_combo_min_rows", self.ctr_combo_min_rows, lo=0)
        if self.quantizer == "linear":
            p.quantizer_mode = _core.QuantizerMode.Linear
        elif self.quantizer == "quantile":
            p.quantizer_mode = _core.QuantizerMode.Quantile
        elif self.quantizer == "auto":
            p.quantizer_mode = _core.QuantizerMode.Auto
        elif self.quantizer == "auto_dataset":
            p.quantizer_mode = _core.QuantizerMode.AutoDataset
        else:
            raise ValueError(
                f"quantizer must be 'linear', 'quantile', 'auto' or 'auto_dataset', got {self.quantizer!r}"
            )
        # Multiclass: "per_class" grows one tree per class per round; "shared" one symmetric
        # structure per round (random projection of the class gradients) with per-class leaf
        # values; "auto" is "shared" for symmetric trees without bagging and 4 to 64 classes (E24a).
        mt = {
            "auto": _core.MulticlassTrees.Auto,
            "per_class": _core.MulticlassTrees.PerClass,
            "shared": _core.MulticlassTrees.Shared,
        }.get(self.multiclass_trees)
        if mt is None:
            raise ValueError(
                f"multiclass_trees must be 'auto', 'per_class' or 'shared', got {self.multiclass_trees!r}"
            )
        p.multiclass_trees = mt
        p.honest_min_depth = _resolve_honest_min_depth(self.honest_min_depth)
        return p

    def _check_fitted(self) -> _core.Model:
        model = getattr(self, "_model", None)
        if model is None:
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. Call 'fit' with "
                "appropriate arguments before using this estimator."
            )
        return model

    def _encode_targets(self, y: Any, *, is_fit: bool) -> NDArray[np.float64]:
        arr = np.asarray(y)
        if arr.ndim != 1:
            arr = arr.ravel()
        return np.ascontiguousarray(arr, dtype=np.float64)

    def _fit_impl(
        self,
        X: Any,
        y: Any,
        *,
        sample_weight: Any = None,
        eval_set: Sequence[tuple[Any, Any]] | None = None,
        eval_sample_weight: Sequence[Any] | None = None,
        categorical_feature: str | Sequence[int | str] | None = "infer",
        groups: Any = None,
        time_key: Any = None,
        init_score: Any = None,
        eval_init_score: Sequence[Any] | None = None,
        _lr_scale: float = 1.0,
        _time_limit: float | None = None,
    ) -> _core.TrainResult:
        X = _as_arrow_frame(X)  # Arrow input is read once (a stream cannot be read again)
        given = (X, y, sample_weight)
        t_start = time.monotonic()
        params = self._build_params()
        params.learning_rate *= _lr_scale  # MITER_EXP_STEP=refit's second fit (research switch)
        if _time_limit is not None:
            params.time_limit = _time_limit  # the refit gets what is left of time_limit
        name = type(self).__name__
        n_rows, _ = _check_input_X(X, name=name)
        y = _check_target(y, n_rows, name=name)
        sw_arr = _check_sample_weight(sample_weight, n_rows)
        if sw_arr is not None and os.environ.get("MITER_EXP_WNORM", "") not in ("", "0"):
            # MITER_EXP_WNORM=1 (research switch, off by default; audit7-split-weights, V4 triage): the
            # weights scaled to mean 1 over the rows that hold weight. The engine's noise statistics
            # (UGAIN=pq, BRD phi / units / WY) assume Var(g) = h at unit weights, so without this the
            # model depends on the weights' overall scale (x10 moves V4 predictions ~5 % of their sd).
            if os.environ["MITER_EXP_WNORM"] != "1":
                raise ValueError("MITER_EXP_WNORM: expected 0 or 1")
            sw_arr = sw_arr * (np.count_nonzero(sw_arr) / sw_arr.sum())
        # fit(groups=) / fit(time=): checked and encoded before any row is dropped (_keyed.py).
        keys = _keyed.resolve(X, groups, time_key, n_rows)
        self._fitted_on_dataframe = _is_named_frame(X)
        if self._fitted_on_dataframe:
            cols = [str(c) for c in X.columns]
            if len(set(cols)) != len(cols):
                dup = sorted({c for c in cols if cols.count(c) > 1})
                # Columns are matched by name at predict: duplicates would let two of them swap
                # places unnoticed.
                raise ValueError(f"Feature names must be unique, got duplicates {dup}")
        if sw_arr is not None and not np.all(sw_arr > 0.0):
            # A row with weight 0 is the same as no row: it must not shape the bins, the
            # categories kept, the CTR statistics, the row counts of min_data_in_leaf or the
            # classes (a label seen only in such rows is not a class of the model).
            keep = sw_arr > 0.0
            X = X.iloc[keep] if self._fitted_on_dataframe else np.asarray(X)[keep]
            y = y[keep]
            sw_arr = np.ascontiguousarray(sw_arr[keep])
            n_rows = int(keep.sum())
            keys = _keyed.subset(keys, keep)
        y_arr = self._encode_targets(y, is_fit=True)
        if keys is not None and self._objective == _core.Objective.Multiclass:
            raise ValueError(
                "groups= / time= are not supported for multiclass fits (binary and regression only)"
            )
        self._fit_keyed = keys is not None
        # validation_fraction: hold out part of the training rows as the validation set of early
        # stopping when no eval_set is given (scikit-learn's Pipeline, cross_val_score and
        # GridSearchCV cannot pass one). Off by default. The split comes before the bins are
        # fitted, so the held-out rows shape nothing but the stopping round.
        X_holdout: Any = None
        y_holdout: NDArray[np.float64] | None = None
        w_holdout: NDArray[np.float64] | None = None
        if self.validation_fraction is not None:
            if eval_set:
                pass  # the given eval_set is the validation set; nothing is held out
            elif params.early_stopping_rounds <= 0:
                warnings.warn(
                    f"validation_fraction={self.validation_fraction!r} has no effect with "
                    "early_stopping_rounds=None: no rows are held out and all n_estimators rounds "
                    "are built on every training row",
                    UserWarning,
                    stacklevel=3,
                )
            else:
                classes = y_arr if self._objective != _core.Objective.Regression else None
                tr, va = _validation_split(n_rows, self.validation_fraction, params.random_state, classes)
                if self._fitted_on_dataframe:
                    X_holdout, X = X.iloc[va], X.iloc[tr]
                else:
                    X_arr = np.asarray(X)
                    X_holdout, X = X_arr[va], X_arr[tr]
                y_holdout, y_arr = y_arr[va], np.ascontiguousarray(y_arr[tr])
                y = np.asarray(y)[tr]  # the original labels follow the rows too (MITER_EXP_L10 reads them)
                if sw_arr is not None:
                    w_holdout, sw_arr = np.ascontiguousarray(sw_arr[va]), np.ascontiguousarray(sw_arr[tr])
                n_rows = len(tr)
                if keys is not None:
                    trm = np.zeros(len(tr) + len(va), dtype=bool)
                    trm[tr] = True
                    keys = _keyed.subset(keys, trm)
        self.n_validation_rows_ = 0 if y_holdout is None else len(y_holdout)
        self.lambda_l2_ = float(params.lambda_l2)  # the value the fit used (lambda_l2=None: the default)
        if self.early_stopping_rounds == "adaptive":
            params.early_stopping_rounds, params.early_stopping_rate, params.early_stopping_offset = (
                adaptive_early_stopping(n_rows)
            )

        ds = Dataset(
            X,
            categorical_feature=categorical_feature,
            max_bin=self.max_bin,
            # The encoder keeps every category (up to max_categories): min_data_per_group applies to
            # the categorical split search, not here. Passing it to the encoder mapped categories with
            # fewer rows to OTHER, which on small data erased whole categorical columns.
            min_data_per_group=1,
            max_categories=self.max_categories,
            n_jobs=int(self.n_jobs),
            quantizer_mode=self.quantizer,
        )
        if keys is not None:
            _keyed.install(ds._inner, keys)
            if self.grow_policy == "leafwise":
                warnings.warn(
                    "groups= / time= act on symmetric trees only (grow_policy='symmetric'): with "
                    "grow_policy='leafwise' they change nothing",
                    UserWarning,
                    stacklevel=3,
                )

        if not eval_set and X_holdout is None and params.early_stopping_rounds > 0:
            warnings.warn(
                f"early_stopping_rounds={self.early_stopping_rounds!r} has no effect without an "
                f"eval_set: all n_estimators={self.n_estimators} rounds are built (or until "
                "time_limit). Pass eval_set=[(X_val, y_val)] or set validation_fraction (e.g. 0.1, "
                "rows held out of X) to stop early, or early_stopping_rounds=None to train every "
                "round without this warning.",
                UserWarning,
                stacklevel=3,
            )

        valid_ds_inner = None
        y_val_arr = None
        if eval_sample_weight is not None and not eval_set:
            raise ValueError("eval_sample_weight needs eval_set")
        if eval_set:
            if len(eval_set) != 1:
                raise ValueError("eval_set supports a single (X_val, y_val) pair")
            X_val, y_val = eval_set[0]
            X_val = _as_arrow_frame(X_val)
            n_val, _ = _check_input_X(X_val, name=name)
            y_val = _check_target(y_val, n_val, name=name)
            valid_ds_inner = ds.transform(X_val)._inner
            y_val_arr = self._encode_targets(y_val, is_fit=False)
            # BOOST B5: the validation rows' weights (LightGBM's eval_sample_weight: one array per
            # eval_set pair), used by the validation loss, early stopping and the round pick.
            if eval_sample_weight is not None:
                if len(eval_sample_weight) != 1:
                    raise ValueError("eval_sample_weight must be a list of one array (one per eval_set pair)")
                if eval_sample_weight[0] is not None:
                    w_holdout = _check_sample_weight(eval_sample_weight[0], n_val)
        elif X_holdout is not None:
            valid_ds_inner = ds.transform(X_holdout)._inner
            y_val_arr = y_holdout

        if self.grow_policy == "leafwise" and _lr_scale == 1.0:  # once per fit, not again for a refit
            _warn_exp_switches_leafwise()
        elif _lr_scale == 1.0:
            n_cls = len(getattr(self, "classes_", ()))
            if os.environ.get("MITER_EXP_BRD", "") not in ("", "0"):
                _warn_brd_noops(
                    self._objective,
                    n_cls,
                    params,
                    sw_arr is not None,
                    bool(eval_set) or X_holdout is not None,
                    any(ds.is_categorical),
                    n_rows,
                )
            _warn_mc_noops(self._objective, n_cls, params, n_rows)
        is_arr = (
            None
            if init_score is None
            else np.ascontiguousarray(np.asarray(init_score, dtype=np.float64).ravel())
        )
        isv_arr = None
        if eval_init_score is not None and len(eval_init_score) > 0:
            isv_arr = np.ascontiguousarray(np.asarray(eval_init_score[0], dtype=np.float64).ravel())
        result = _core.fit_booster(
            ds._inner,
            self._objective,
            y_arr,
            sw_arr,
            valid_ds_inner,
            y_val_arr,
            w_holdout,
            params,
            is_arr,
            isv_arr,
        )
        self._model = result.model
        # The parameters the model file cannot give back otherwise ("auto" settings and the like),
        # so that load_model restores this estimator's configuration; usually none.
        self._model.estimator_params = _estimator_params_to_store(self, result.model)
        self._lignum_cache: dict[int, _core.LignumPredictor | None] = {}
        self._lignum_lock = threading.Lock()
        self.best_iteration_ = result.model.best_iteration
        self.n_features_in_ = result.model.n_features
        if self._fitted_on_dataframe:
            self.feature_names_in_ = np.array(result.model.feature_names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")
        self.feature_importances_ = result.model.feature_importances_split()
        self.feature_importances_gain_ = result.model.feature_importances_gain()
        self.train_loss_ = list(result.train_loss)
        self.val_loss_ = list(result.valid_loss)
        _exp_step_attributes(self, result)
        self._l10 = None
        self._hyb: dict[str, Any] | None = None
        for a in ("l10_info_", "hyb_info_"):
            if hasattr(self, a):
                delattr(self, a)
        l10 = _l10.tokens()
        hyb_on = bool(l10 & {"hyb2", "hyb3", "hyb4"})
        if l10 and not getattr(self, "_l10_inner", False) and not getattr(self, "_hyb_inner", False):
            # V4 audit: say when the switch is set but does nothing (b1, b2, f1, f5 only refine cf2's
            # blend; the blend has no weighted form; multiclass fits blend only with mc).
            is_mc = self._objective == _core.Objective.Multiclass
            l10_only = l10 - {"hyb2", "hyb3", "hyb4", "tau2"}
            why = (
                f"{sorted(l10_only - {'cf2'})} only refine cf2's blend and cf2 is not set"
                if l10_only and "cf2" not in l10_only
                else "the blend has no sample-weighted form"
                if l10_only and sw_arr is not None and (not is_mc or "mc" in l10_only)
                else ""
            )
            if why:
                warnings.warn(f"MITER_EXP_L10 has no effect on this fit: {why}", UserWarning, stacklevel=3)
        allow_mc_l10 = self._objective == _core.Objective.Multiclass and "mc" in l10
        if (
            "cf2" in l10
            and _lr_scale == 1.0
            and not getattr(self, "_l10_inner", False)
            and not getattr(self, "_hyb_inner", False)
            and sw_arr is None
            and (self._objective in (_core.Objective.Binary, _core.Objective.Regression) or allow_mc_l10)
        ):
            # MITER_EXP_L10 (research switch): R6 lever 10's cross-fitted kernel blend (_l10.py).
            task = (
                "bin"
                if self._objective == _core.Objective.Binary
                else ("mc" if self._objective == _core.Objective.Multiclass else "reg")
            )
            n_cls_l10 = len(self.classes_) if task == "mc" else 0
            self._v41_outer_k = int(result.raw_depth)  # MITER_EXP_V41=l10k (research)
            self._l10 = _l10.run(
                self, task, X, y, y_arr, list(ds.is_categorical)[: _check_input_X(X, name='L10')[1]],
                eval_set, l10, categorical_feature=categorical_feature,
                eval_sample_weight=eval_sample_weight, n_classes=n_cls_l10,
            )
            self.l10_info_: dict[str, Any] = {
                k: v for k, v in (self._l10 or {}).items() if k not in ("feats", "prior")
            }
        if (
            hyb_on
            and _lr_scale == 1.0
            and not getattr(self, "_l10_inner", False)
            and not getattr(self, "_hyb_inner", False)
            and sw_arr is None
            and eval_set
        ):
            task_h = (
                "bin"
                if self._objective == _core.Objective.Binary
                else ("mc" if self._objective == _core.Objective.Multiclass else "reg")
            )
            n_cls_h = len(self.classes_) if task_h == "mc" else 0
            self._hyb = _l10.run_hybrid(
                self, task_h, X, y, y_arr, list(ds.is_categorical)[: _check_input_X(X, name='HYB')[1]],
                eval_set, l10, categorical_feature=categorical_feature,
                eval_sample_weight=eval_sample_weight, n_classes=n_cls_h,
            )
            self.hyb_info_: dict[str, Any] = {
                k: v for k, v in (self._hyb or {}).items() if k not in ("lw_est", "feats", "nys_priors")
            }
        if keys is not None:
            # fit(groups=) / fit(time=): which nulls used the projected (keyed) draws.
            self.keyed_info_ = _keyed.parse_info(str(result.keyed_info))
        elif hasattr(self, "keyed_info_"):
            del self.keyed_info_
        if int(result.raw_depth) > 0:
            # MITER_EXP_BRD=raw (research switch): the fit's RELAY RAW depth and its selection log.
            self.raw_depth_ = int(result.raw_depth)
            self.raw_info_ = str(result.raw_info)
        else:
            for a in ("raw_depth_", "raw_info_"):
                if hasattr(self, a):
                    delattr(self, a)
        if os.environ.get("MITER_EXP_STEP", "") == "refit" and _lr_scale == 1.0:
            # Research switch: a fit still improving significantly at the round limit was limited by
            # its round budget, not by noise (Friedman 2001 sec. 5: then raise nu or M): refit once at
            # twice the learning rate with the same budget, and keep that fit.
            z = float(result.es_limit_z)
            self.step_first_limit_z_ = z
            self.step_refit_ = bool(z > _LIMIT_Z)
            # With time_limit the two fits share it: the refit runs only when what is left covers
            # another fit as long as the first, and gets only that (it took up to 2 x time_limit).
            left = None
            if self.step_refit_ and params.time_limit > 0.0:
                spent = time.monotonic() - t_start
                left = params.time_limit - spent
                self.step_refit_ = left >= spent
            if self.step_refit_:
                result = self._fit_impl(
                    given[0],
                    given[1],
                    sample_weight=given[2],
                    eval_set=eval_set,
                    eval_sample_weight=eval_sample_weight,
                    categorical_feature=categorical_feature,
                    groups=groups,
                    time_key=time_key,
                    _lr_scale=2.0,
                    _time_limit=left,
                )
                self.step_refit_ = True
                self.step_first_limit_z_ = z
        # The training scores (result.final_train_scores(), n x K floats) are not kept: they were
        # pickled with every estimator (4 MB for 50k rows x 10 classes, per AutoGluon bagged
        # child) and, after early stopping, included the rounds that were cut.
        return result

    def _lignum(self, n_iter: int) -> _core.LignumPredictor | None:
        """The lignum model for `n_iter` trees (0 = best iteration), built once per fitted model.

        None when lignum cannot hold the model: miter's own
        evaluator predicts it then, with the same results.

        Not cached when the estimator's `_cache_predictor` is False (set by the AutoGluon adapter,
        whose bagged children each hold a model) or with MITER_EXP_LIGNUM_CACHE=0: the predictor
        is then built for this call only and freed after it, which trades a rebuild per predict
        for memory.
        """
        model = self._check_fitted()
        if not getattr(self, "_cache_predictor", True) or os.environ.get("MITER_EXP_LIGNUM_CACHE") == "0":
            try:
                return _core.LignumPredictor(model, n_iter)
            except ValueError:
                return None
        lock: threading.Lock | None = getattr(self, "_lignum_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._lignum_lock = lock
        with lock:  # predict from several threads: build each predictor once
            cache: dict[int, _core.LignumPredictor | None] | None = getattr(self, "_lignum_cache", None)
            if cache is None:
                cache = {}
                self._lignum_cache = cache
            if n_iter not in cache:
                if len(cache) >= _MAX_LIGNUM_CACHE:
                    cache.pop(next(iter(cache)))
                try:
                    cache[n_iter] = _core.LignumPredictor(model, n_iter)
                except ValueError:
                    cache[n_iter] = None
            return cache[n_iter]

    def _predict_raw(self, X: Any, num_iteration: int | None = None) -> NDArray[np.float64]:
        """Raw scores (the trees', plus MITER_EXP_L10's kernel blend when it was accepted)."""
        X = _as_arrow_frame(X)
        raw = self._predict_raw_trees(X, num_iteration=num_iteration)
        state = getattr(self, "_l10", None)
        if state and state.get("accepted"):
            model = self._check_fitted()
            n_iter = 0 if num_iteration is None else int(num_iteration)
            if 0 < n_iter < model.n_rounds:
                # The blend's weight was cross-fitted for the full model's raw scores; a truncated
                # model is a different (weaker) predictor it was never calibrated for (V4 audit).
                warnings.warn(
                    f"num_iteration={n_iter} truncates the model: MITER_EXP_L10's kernel blend is "
                    f"calibrated for all {model.n_rounds} rounds and is left out of this prediction",
                    UserWarning,
                    stacklevel=3,
                )
                return raw
            raw = _l10.apply(state, X, np.asarray(raw, dtype=np.float64))
        hyb = getattr(self, "_hyb", None)
        if hyb is not None and hyb.get("accepted"):
            n_iter = 0 if num_iteration is None else int(num_iteration)
            if n_iter > 0 and n_iter < model.n_rounds:
                return raw
            raw = _l10.apply_hybrid(hyb, X, np.asarray(raw, dtype=np.float64))
        return raw

    def _predict_raw_trees(self, X: Any, num_iteration: int | None = None) -> NDArray[np.float64]:
        """Raw scores through lignum (M6); bitwise equal to miter's own evaluator."""
        model = self._check_fitted()
        X = _as_arrow_frame(X)
        _, n_features = _check_input_X(X, name=type(self).__name__)
        if n_features != model.n_features:
            raise ValueError(
                f"X has {n_features} features, but {type(self).__name__} is expecting "
                f"{model.n_features} features as input."
            )
        if num_iteration is not None and (isinstance(num_iteration, bool) or int(num_iteration) < 0):
            raise ValueError(f"num_iteration must be a non-negative integer or None, got {num_iteration!r}")
        n_iter = 0 if num_iteration is None else int(num_iteration)
        if n_iter > model.n_rounds:
            # Early stopping keeps only the rounds up to best_iteration_; more rounds than the
            # model holds is an error (as in CatBoost and XGBoost), not the best model again.
            raise ValueError(
                f"num_iteration={n_iter} is more than the {model.n_rounds} boosting rounds the "
                f"model holds (best_iteration_={model.best_iteration}; early stopping keeps only "
                f"the rounds up to the best iteration); use a value <= {model.n_rounds}, or "
                "num_iteration=None for the best iteration"
            )
        _warn_feature_names(self, X)
        # The estimator's current n_jobs (set_params after fit or load), not the one in the model.
        n_jobs = int(self.n_jobs)
        parts = _lignum_parts(model, n_iter)
        fitted_on_df = getattr(self, "_fitted_on_dataframe", False)
        if parts is not None:
            return self._predict_raw_parts(model, X, parts, n_iter, fitted_on_df, n_jobs)
        mixed, dense = _prepare_predict_inputs(model, X, fitted_on_df)
        predictor = self._lignum(n_iter)
        if predictor is None:
            return _eval_raw(model, mixed, dense, n_iter, n_jobs)
        if mixed is not None:
            n_rows, num_cols, cat_vocabs, cat_indices = mixed
            return predictor.predict_raw_mixed(n_rows, num_cols, cat_vocabs, cat_indices, n_jobs=n_jobs)
        assert dense is not None
        if dense.dtype == np.float32:
            return predictor.predict_raw_f32(cast(NDArray[np.float32], dense), n_jobs=n_jobs)
        return predictor.predict_raw_f64(cast(NDArray[np.float64], dense), n_jobs=n_jobs)

    def _predict_raw_parts(
        self, model: Any, X: Any, parts: list[tuple[int, int]], n_iter: int, fitted_on_df: bool, n_jobs: int
    ) -> NDArray[np.float64]:
        """Raw scores of a model too large to hold built in lignum at once (see _lignum_parts):
        each range of rounds is built, predicted and freed in turn. Each range adds its trees to
        the raw scores of the ranges before it (from_raw), in model order, so the result equals
        the whole model's bit for bit. Nothing is cached."""
        mixed, dense = _prepare_predict_inputs(model, X, fitted_on_df)
        total: NDArray[np.float64] | None = None
        for first, last in parts:
            try:
                lp = _core.LignumPredictor(model, last, first)
            except ValueError:
                return _eval_raw(model, mixed, dense, n_iter, n_jobs)
            start = None if total is None else np.ascontiguousarray(total).reshape(-1)
            if mixed is not None:
                n_rows, num_cols, cat_vocabs, cat_indices = mixed
                total = lp.predict_raw_mixed(n_rows, num_cols, cat_vocabs, cat_indices, from_raw=start, n_jobs=n_jobs)
            else:
                assert dense is not None
                if dense.dtype == np.float32:
                    total = lp.predict_raw_f32(cast(NDArray[np.float32], dense), from_raw=start, n_jobs=n_jobs)
                else:
                    total = lp.predict_raw_f64(cast(NDArray[np.float64], dense), from_raw=start, n_jobs=n_jobs)
            del lp
        assert total is not None
        return total

    def __getstate__(self) -> dict[str, Any]:
        base = getattr(super(), "__getstate__", None)
        state = dict(base()) if _HAS_SKLEARN and base is not None else self.__dict__.copy()
        state.pop("_lignum_cache", None)  # rebuilt on the next prediction
        state.pop("_lignum_lock", None)
        model = state.pop("_model", None)
        if model is not None:
            # The fitted model travels as miter's JSON, which round-trips bit for bit.
            state["_model_json"] = _core.model_to_json(model)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        state.pop("_train_scores_", None)  # held by pickles of earlier versions; no longer kept
        # Pickled before validation_fraction existed: None is the behaviour such a fit had.
        if "n_estimators" in state:
            state.setdefault("validation_fraction", None)
        model_json = state.pop("_model_json", None)
        # An estimator pickled by an older miter lacks the parameters added since; without them
        # repr, get_params, clone and fit raise AttributeError. Each gets the value that gives the
        # old behaviour (not today's default: "off", not "auto", for honest_min_depth).
        for name, value in _PICKLE_PARAM_DEFAULTS.items():
            state.setdefault(name, value)
        base = getattr(super(), "__setstate__", None)
        if _HAS_SKLEARN and base is not None:
            base(state)
        else:
            self.__dict__.update(state)
        if model_json is not None:
            self._model = _core.model_from_json(model_json)
        self._lignum_cache = {}
        self._lignum_lock = threading.Lock()

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()  # type: ignore[misc]
        tags.input_tags.allow_nan = True
        # categorical_feature="infer" (the default) reads text columns as categorical.
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        return tags

    def _more_tags(self) -> dict[str, Any]:  # scikit-learn < 1.6
        return {"allow_nan": True, "X_types": ["2darray", "string", "categorical"]}

    def save_model(self, path: str, format_version: int | None = None) -> None:
        """Save the fitted model as JSON.

        format_version: None (default) writes the newest format the model needs: 3 for symmetric
        trees (stored in the oblivious form), else 2 for shared multiclass rounds, else 1. Pass 1
        (or 2) for a file that an older miter can read: oblivious trees are written in the full
        form, the same file a full-form fit writes. Format 1 is what miter 0.1.0 reads; it is
        refused for shared multiclass rounds (vector leaves), which need format 2.
        """
        model = self._check_fitted()
        # MITER_EXP_L10: an accepted kernel blend goes into the file (versioned "kernel_prior").
        l10 = getattr(self, "_l10", None) or {}
        model.kernel_prior = _l10.to_json(l10) if l10.get("accepted") else ""
        if format_version is not None and (
            isinstance(format_version, bool)
            or not isinstance(format_version, (int, np.integer))
            or format_version not in (1, 2, 3)
        ):
            raise ValueError(f"format_version must be 1, 2, 3 or None, got {format_version!r}")
        _core.save_model_json(model, str(path), 0 if format_version is None else int(format_version))

    @classmethod
    def _from_core_model(cls, model: _core.Model) -> Any:
        kwargs = _estimator_params_from_core(model)
        kwargs.update(_stored_estimator_params(model))
        est = cls(**kwargs)
        est._model = model
        est._lignum_cache = {}
        est._lignum_lock = threading.Lock()
        # A model fitted on a DataFrame keeps its column names; one fitted on an array has the
        # names f0, f1, ... (a DataFrame with exactly those column names loads as array-fitted).
        names = list(model.feature_names)
        est._fitted_on_dataframe = names != _default_feature_names(len(names))
        if est._fitted_on_dataframe:
            est.feature_names_in_ = np.array(names, dtype=object)
        est.best_iteration_ = model.best_iteration
        est.n_features_in_ = model.n_features
        est.feature_importances_ = model.feature_importances_split()
        est.feature_importances_gain_ = model.feature_importances_gain()
        if model.kernel_prior:
            # MITER_EXP_L10: the stored kernel blend (python/miter/_l10.py) predicts again.
            est._l10 = _l10.from_json(model.kernel_prior)
            est.l10_info_ = {k: v for k, v in est._l10.items() if k not in ("feats", "prior")}
        return est

_ESTIMATOR_PARAM_NAMES = frozenset(inspect.signature(_BaseMiterEstimator.__init__).parameters) - {"self"}

if not _HAS_SKLEARN:  # pragma: no cover - minimal parameter API without scikit-learn

    _PARAM_NAMES = [n for n in inspect.signature(_BaseMiterEstimator.__init__).parameters if n != "self"]

    def _get_params(self: _BaseMiterEstimator, deep: bool = True) -> dict[str, Any]:
        del deep
        return {n: getattr(self, n) for n in _PARAM_NAMES}

    def _set_params(self: _BaseMiterEstimator, **params: Any) -> _BaseMiterEstimator:
        for key, value in params.items():
            if key not in _PARAM_NAMES:
                raise ValueError(f"Invalid parameter {key!r} for {type(self).__name__}")
            setattr(self, key, value)
        return self

    _BaseMiterEstimator.get_params = _get_params  # type: ignore[attr-defined]
    _BaseMiterEstimator.set_params = _set_params  # type: ignore[attr-defined]


def adaptive_early_stopping(n_train: int) -> tuple[int, float, int]:
    """(rounds, rate, offset) of AutoGluon's adaptive patience for its GBDTs.

    Patience is max(rounds, round(0.3 * best round + 20)), with rounds 300 up to 10,000 training rows
    and max(20, round(300 * 10,000 / n)) above (``autogluon.core.models._utils.get_early_stopping_rounds``
    with ``strategy="adaptive"``).
    """
    rounds = 300 if n_train <= 10000 else max(20, round(300 * 10000 / n_train))
    return int(rounds), 0.3, 20


_CLASS_DOC = """{summary}

    Symmetric (oblivious) trees of depth 5, 6 or 8 (by training rows) with oblique splits by default; leaf-wise trees with
    ``grow_policy="leafwise"``. Categorical features (pandas ``category`` columns, or
    ``categorical_feature`` in ``fit``) are handled natively, missing values (NaN) need no
    imputation, and the model is the same for any ``n_jobs``.

    The parameters most worth setting: ``n_estimators`` (5000) with ``eval_set`` in ``fit`` and
    ``early_stopping_rounds`` (50), or ``validation_fraction`` (e.g. 0.1) where ``fit`` gets no
    ``eval_set`` (scikit-learn ``Pipeline``, ``cross_val_score``, ``GridSearchCV``);
    ``learning_rate`` (0.05); ``max_depth`` (-1: 5 / 6 / 8 for symmetric
    trees below 5,000 / below 20,000 / from 20,000 training rows); ``grow_policy``; ``n_jobs`` (-1: all cores); ``random_state``. Every parameter is
    listed in the Parameters guide (https://misterekkk.github.io/miter/guides/parameters/).

    Attributes (after ``fit``)
    --------------------------
{attributes}    best_iteration_ : int
        Rounds used by ``predict`` (the best round with early stopping, else all rounds).
    n_validation_rows_ : int
        Training rows held out by ``validation_fraction`` (0 without it).
    n_features_in_ : int
    feature_names_in_ : ndarray of str
        Column names, when fitted on a DataFrame.
    feature_importances_ : ndarray
        Number of splits on each feature; ``feature_importances_gain_`` sums their gains.
    val_loss_, train_loss_ : list of float
        Loss per round on ``eval_set``; on the training rows only with ``record_train_loss``.

    Examples
    --------
    >>> est = {name}().fit(X_train, y_train, eval_set=[(X_val, y_val)])  # doctest: +SKIP
    >>> est.{predict_method}(X_test)  # doctest: +SKIP
    """

_FIT_DOC = """Fit the model.

        Parameters
        ----------
        X : array-like, pandas DataFrame or Arrow data of shape (n_samples, n_features)
            Numeric columns (NaN = missing; nullable and datetime columns are read as numbers) and
            categorical columns. Arrow data (pyarrow Table / RecordBatch / RecordBatchReader,
            Polars DataFrame, DuckDB relation, any ``__arrow_c_stream__`` object; needs pyarrow)
            is read without a pandas copy, its dictionary columns as categorical. A string column
            must be marked as categorical (``categorical_feature``, ``categorical_feature="infer"``
            or ``astype("category")``).
        y : array-like of shape (n_samples,)
            {target}
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative row weights, used as given (not normalised). Rows of weight 0 are dropped.
        eval_sample_weight : list of one array-like, optional
            Weights of the ``eval_set`` rows (as LightGBM: one array per ``eval_set`` pair), used by
            the validation loss, early stopping and the choice of the kept round.
        eval_set : list of one (X_val, y_val) pair, optional
            Validation data for early stopping (``early_stopping_rounds``) and ``val_loss_``.
            Without it, ``validation_fraction`` (off by default) holds out part of ``X`` (stratified
            by class for a classifier, drawn with ``random_state``) for the same purpose; with
            neither, every one of ``n_estimators`` rounds is built, and ``fit`` warns if
            ``early_stopping_rounds`` is set. A given ``eval_set`` takes precedence over
            ``validation_fraction``.
        categorical_feature : "infer" (default), "auto", list of int or str, or None
            "auto": pandas ``category`` columns; "infer": those and every text column (pandas
            string dtype, or str / object values that cannot be read as numbers; numeric strings,
            booleans and dates stay numeric); a list: those columns (by index or name); None: no
            categorical feature.
        groups : array-like of shape (n_samples,) or column name, optional
            Group of each row (patient, site, user, ...): "prediction rows come from groups not
            seen in training". Binary and regression only; not together with ``time``. Missing
            values are rejected; a column name keeps the column as a feature. The ordered target
            statistics of categoricals never use a row's own group, honest split selection splits
            by whole groups, and the RELAY RAW / WY permutation nulls (``MITER_EXP_BRD=raw`` /
            ``wy``) flip residual signs by whole group (``keyed_info_``). No holdout is created:
            pass a group-wise ``eval_set``.
        time : array-like of shape (n_samples,) or column name, optional
            Time of each row (numeric or datetime): "prediction rows come later". Binary and
            regression only; not together with ``groups``. Target statistics of categoricals use
            only earlier rows (ties in random order), and the RELAY RAW / WY nulls flip residual
            signs by blocks of consecutive eras (equal times; Politis-White block length).

        Returns
        -------
        self
        """

_PREDICT_DOC = """{summary}

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Same columns as in ``fit`` (by name for a DataFrame fit).
        num_iteration : int, optional
            Use the first ``num_iteration`` rounds; None or 0: ``best_iteration_``.

        Returns
        -------
        {returns}
        """

_LOAD_DOC = """Load a model saved with ``save_model`` (JSON) as a fitted {name}.

        Predictions equal the saved model's bit for bit; ``get_params()`` gives the parameters it
        was fitted with{labels}.
        """


class MiterRegressor(_RegressorMixin, _BaseMiterEstimator):
    __doc__ = _CLASS_DOC.format(
        summary="Gradient-boosted decision tree regressor (squared error).",
        attributes="",
        name="MiterRegressor",
        predict_method="predict",
    )

    _objective = _core.Objective.Regression

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        sample_weight: Any = None,
        eval_set: Sequence[tuple[Any, Any]] | None = None,
        eval_sample_weight: Sequence[Any] | None = None,
        categorical_feature: str | Sequence[int | str] | None = "infer",
        groups: Any = None,
        time: Any = None,
        init_score: Any = None,
        eval_init_score: Sequence[Any] | None = None,
    ) -> MiterRegressor:
        self._fit_impl(
            X,
            y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            eval_sample_weight=eval_sample_weight,
            categorical_feature=categorical_feature,
            groups=groups,
            time_key=time,
            init_score=init_score,
            eval_init_score=eval_init_score,
        )
        return self

    fit.__doc__ = _FIT_DOC.format(target="Target values (finite).")

    def predict(self, X: Any, num_iteration: int | None = None) -> NDArray[np.float64]:
        return self._predict_raw(X, num_iteration=num_iteration)

    predict.__doc__ = _PREDICT_DOC.format(
        summary="Predicted values.", returns="ndarray of shape (n_samples,)"
    )

    @classmethod
    def load_model(cls, path: str) -> MiterRegressor:
        model = _core.load_model_json(str(path))
        if model.objective != _core.Objective.Regression:
            raise ValueError("Loaded model is not a regression model")
        est: MiterRegressor = cls._from_core_model(model)
        return est

    load_model.__func__.__doc__ = _LOAD_DOC.format(name="MiterRegressor", labels="")  # type: ignore[attr-defined]


class MiterClassifier(_ClassifierMixin, _BaseMiterEstimator):
    __doc__ = _CLASS_DOC.format(
        summary="Gradient-boosted decision tree classifier (binary log-loss, multiclass softmax).",
        attributes="    classes_ : ndarray\n        The class labels, sorted.\n",
        name="MiterClassifier",
        predict_method="predict_proba",
    )

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        return tags

    def _more_tags(self) -> dict[str, Any]:  # scikit-learn < 1.6
        return {"allow_nan": True, "X_types": ["2darray", "string", "categorical"]}

    _objective = _core.Objective.Binary

    def _encode_targets(self, y: Any, *, is_fit: bool) -> NDArray[np.float64]:
        arr = np.asarray(y)
        if arr.ndim != 1:
            arr = arr.ravel()
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise ValueError("Input y contains NaN or Inf.")
        if arr.dtype.kind == "O" and any(
            v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(float(v)))
            for v in arr
        ):
            raise ValueError("Input y contains NaN or Inf.")
        if arr.dtype.kind == "f" and not np.array_equal(arr, np.round(arr)):
            raise ValueError("Unknown label type: continuous. Discrete class labels are expected.")
        if is_fit:
            classes = np.unique(arr)
            if len(classes) < 2:
                unit = "class" if len(classes) == 1 else "classes"
                raise ValueError(
                    f"MiterClassifier requires at least 2 distinct classes; got {len(classes)} {unit}"
                )
            self.classes_ = classes
            self._objective = _core.Objective.Binary if len(classes) == 2 else _core.Objective.Multiclass
        if len(self.classes_) == 2:
            if np.array_equal(self.classes_, np.array([0, 1])) or np.array_equal(
                self.classes_, np.array([0.0, 1.0])
            ):
                if not is_fit and not np.all(np.isin(arr, self.classes_)):
                    raise ValueError("Validation target y contains unseen class labels")
                return np.ascontiguousarray(arr, dtype=np.float64)
            if not is_fit and not np.all(np.isin(arr, self.classes_)):
                raise ValueError("Validation target y contains unseen class labels")
            mapping = {self.classes_[0]: 0.0, self.classes_[1]: 1.0}
            return np.array([mapping[v] for v in arr], dtype=np.float64)
        if not is_fit and not np.all(np.isin(arr, self.classes_)):
            raise ValueError("Validation target y contains unseen class labels")
        idx = np.searchsorted(self.classes_, arr)
        return np.ascontiguousarray(idx, dtype=np.float64)

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        sample_weight: Any = None,
        eval_set: Sequence[tuple[Any, Any]] | None = None,
        eval_sample_weight: Sequence[Any] | None = None,
        categorical_feature: str | Sequence[int | str] | None = "infer",
        groups: Any = None,
        time: Any = None,
        init_score: Any = None,
        eval_init_score: Sequence[Any] | None = None,
    ) -> MiterClassifier:
        self._fit_impl(
            X,
            y,
            sample_weight=sample_weight,
            eval_set=eval_set,
            eval_sample_weight=eval_sample_weight,
            categorical_feature=categorical_feature,
            groups=groups,
            time_key=time,
            init_score=init_score,
            eval_init_score=eval_init_score,
        )
        # The class labels go into the model file, so that load_model restores classes_.
        labels = _class_labels_to_text(np.asarray(self.classes_))
        if labels is not None:
            self._model.class_label_type, self._model.class_labels = labels
        return self

    fit.__doc__ = _FIT_DOC.format(target="Class labels (integers, strings, booleans; at least 2 classes).")

    def save_model(self, path: str, format_version: int | None = None) -> None:
        model = self._check_fitted()
        classes = getattr(self, "classes_", None)
        if (
            classes is not None
            and not model.class_labels
            and not np.array_equal(classes, np.arange(len(classes)))
        ):
            warnings.warn(
                f"The class labels {classes!r} cannot be stored in the model file (labels of dtype "
                f"{np.asarray(classes).dtype}); load_model gives the labels 0..{len(classes) - 1} "
                "in their place. Pickle keeps them.",
                UserWarning,
                stacklevel=2,
            )
        super().save_model(path, format_version)

    save_model.__doc__ = _BaseMiterEstimator.save_model.__doc__

    def predict_proba(self, X: Any, num_iteration: int | None = None) -> NDArray[np.float64]:
        """Class probabilities, one column per class of ``classes_``.

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Same columns as in ``fit`` (by name for a DataFrame fit).
        num_iteration : int, optional
            Use the first ``num_iteration`` rounds; None or 0: ``best_iteration_``.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
        """
        # Raw scores through lignum; transformed via miter sigmoid or softmax.
        model = self._check_fitted()
        raw = self._predict_raw(X, num_iteration=num_iteration)
        if model.objective == _core.Objective.Multiclass:
            return _core.proba_softmax_from_raw(np.ascontiguousarray(raw, dtype=np.float64))
        return _core.proba_from_raw(np.ascontiguousarray(raw, dtype=np.float64))

    def predict(self, X: Any, num_iteration: int | None = None) -> NDArray[Any]:
        proba = self.predict_proba(X, num_iteration=num_iteration)
        classes = getattr(self, "classes_", np.arange(proba.shape[1]))
        return classes[np.argmax(proba, axis=1)]

    predict.__doc__ = _PREDICT_DOC.format(
        summary="Predicted class labels (the most probable class).", returns="ndarray of shape (n_samples,)"
    )

    @classmethod
    def load_model(cls, path: str) -> MiterClassifier:
        model = _core.load_model_json(str(path))
        if model.objective not in (_core.Objective.Binary, _core.Objective.Multiclass):
            raise ValueError("Loaded model is not a classification model")
        est: MiterClassifier = cls._from_core_model(model)
        est._objective = model.objective
        k = int(model.n_classes) if model.objective == _core.Objective.Multiclass else 2
        # Files written before the labels were stored, or for the labels 0..K-1, hold none.
        labels = list(model.class_labels)
        est.classes_ = _class_labels_from_text(model.class_label_type, labels) if labels else np.arange(k)
        return est

    load_model.__func__.__doc__ = _LOAD_DOC.format(  # type: ignore[attr-defined]
        name="MiterClassifier", labels=", and ``classes_`` the labels it was trained on"
    )
