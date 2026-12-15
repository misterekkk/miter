"""Dataset and input preprocessing helpers for miter."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from miter import _core


def _is_pandas_dataframe(obj: Any) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.DataFrame)


def _canonical_cat_str_v1(val: Any) -> str:
    """Category text before the canonical text below (audit 2026-12-05 B3 / DATA#5 / DATA#6); kept
    to match the categories of models fitted with it (see _match_legacy_categories)."""
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val)


def _canonical_cat_str(val: Any) -> str:
    """Category text: the same category gets the same text whatever dtype it arrives in.

    - Integer-valued floats print as integers (3.0 -> "3").
    - Other floats that are exactly a float32 print with float32's shortest digits, so 0.1 fitted as
      float64 and predicted as float32 (0.10000000149011612) is the same category "0.1"; floats
      that float32 cannot hold exactly keep Python's shortest float64 text, as before.
    - Dates (numpy datetime64, Timestamp, datetime) print as pandas Timestamp does
      ("2020-01-01 00:00:00"), so a datetime64 column and a Categorical of dates agree.
    """
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if f.is_integer():
            return str(int(f))
        f32 = np.float32(f)
        if np.isfinite(f32) and float(f32) == f:
            return str(float(np.format_float_scientific(f32, unique=True)))
        return str(f)
    if isinstance(val, np.datetime64):
        pd = sys.modules.get("pandas")
        if pd is not None:
            return str(pd.Timestamp(val))
        return str(np.datetime_as_string(val, unit="s")).replace("T", " ")
    return str(val)


def _is_missing_obj(v: Any) -> bool:
    """Missing in an object column: None, any float NaN (float32 too), NaT and pandas NA, as the
    pandas path (pd.isna) treats them."""
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(np.isnan(v))
    if isinstance(v, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(v))
    pd = sys.modules.get("pandas")
    return pd is not None and (v is pd.NA or v is pd.NaT)


def _factorize_rows(
    raw: Any, isna: NDArray[np.bool_], text: Any = _canonical_cat_str
) -> tuple[list[str], NDArray[np.int32]]:
    """Row by row: each value's own text (object columns: True stays "True" and 1 is "1")."""
    vocab: list[str] = []
    seen: dict[str, int] = {}
    codes = np.empty(len(raw), dtype=np.int32)
    for i in range(len(raw)):
        if isna[i]:
            codes[i] = -1
        else:
            key = text(raw[i])
            idx = seen.get(key)
            if idx is None:
                idx = len(vocab)
                seen[key] = idx
                vocab.append(key)
            codes[i] = idx
    return vocab, codes


def _by_distinct_value(dtype: Any) -> bool:
    """Whether a column of this dtype can be factorized once per distinct value with the same text
    as row by row: integers, booleans, strings and float64. Not float32/float16 (a Python float
    prints more digits than numpy's float32), object columns (True == 1 == 1.0 for hashing) nor
    dates (a Timestamp prints differently from numpy's datetime64)."""
    kind = getattr(dtype, "kind", "O")
    return kind in "iubUS" or (kind == "f" and getattr(dtype, "itemsize", 0) == 8)


def _factorize_categorical_values(
    values: Any, *, is_pandas: bool, legacy: bool = False
) -> tuple[list[str], NDArray[np.int32]]:
    """(distinct categories as text, codes into them; -1 = missing). Typed columns are factorized
    once per distinct value, others row by row; both give each row the same text.
    legacy=True gives the old text and missing rule (_canonical_cat_str_v1)."""
    text = _canonical_cat_str_v1 if legacy else _canonical_cat_str
    if is_pandas:
        import pandas as pd

        if isinstance(values.dtype, pd.CategoricalDtype):
            raw_cats = values.cat.categories.tolist()
            raw_codes = np.ascontiguousarray(values.cat.codes.to_numpy(dtype=np.int32))
        elif _by_distinct_value(values.dtype) or isinstance(values.dtype, pd.StringDtype):
            codes_i, uniques = pd.factorize(values, sort=False, use_na_sentinel=True)
            raw_cats = uniques.tolist()
            raw_codes = np.ascontiguousarray(codes_i, dtype=np.int32)
        else:
            return _factorize_rows(values.to_numpy(), pd.isna(values).to_numpy(dtype=bool), text)
    else:
        arr = np.asarray(values)
        if np.issubdtype(arr.dtype, np.floating):
            isna = np.isnan(arr)
        elif legacy:
            isna = np.array([v is None or (isinstance(v, float) and math.isnan(v)) for v in arr], dtype=bool)
        elif arr.dtype.kind in "mM":
            isna = np.isnat(arr)
        else:
            isna = np.array([_is_missing_obj(v) for v in arr], dtype=bool)
        if not _by_distinct_value(arr.dtype) or arr.size == 0:
            return _factorize_rows(arr, isna, text)
        valid = ~isna
        uniques, inv = np.unique(arr[valid], return_inverse=True)
        raw_cats = uniques.tolist()
        raw_codes = np.full(len(arr), -1, dtype=np.int32)
        raw_codes[valid] = inv.astype(np.int32, copy=False)

    # Text once per distinct value; values with the same text (3 and 3.0 -> "3") share a code.
    vocab: list[str] = []
    seen: dict[str, int] = {}
    remap = np.empty(len(raw_cats) + 1, dtype=np.int32)
    need_remap = False
    for k, v in enumerate(raw_cats):
        key = text(v)
        idx = seen.get(key)
        if idx is None:
            idx = len(vocab)
            seen[key] = idx
            vocab.append(key)
        need_remap |= idx != k
        remap[k] = idx
    remap[-1] = -1  # code -1 (missing) stays -1
    if need_remap:
        raw_codes = np.ascontiguousarray(remap[raw_codes], dtype=np.int32)
    return vocab, raw_codes


_V1_MISSING_TEXTS = frozenset({"nan", "<NA>", "NaT"})


def _match_legacy_categories(
    values: Any,
    vocab: list[str],
    codes: NDArray[np.int32],
    known: list[str],
    *,
    is_pandas: bool,
    legacy_factorize: Any = None,
) -> tuple[list[str], NDArray[np.int32]]:
    """Predict rows of a model fitted with the old category text keep their categories.

    Such a model may hold old texts (_canonical_cat_str_v1): float32 values with all their float64
    digits ("0.10000000149011612"), datetime64 objects as "2020-01-01", and NaN-like objects
    (float32 NaN, pd.NA, NaT) in numpy object columns as the categories "nan" / "<NA>" / "NaT".
    Rows whose new text the model knows are left alone, so a model fitted with the new text
    predicts as it was fitted. Otherwise a row takes the model's old float text with the same new
    text (so an old model also matches the same categories given as float64), else its own old
    text when the model knows it.
    """
    known_set = set(known)
    v2_unknown = np.fromiter((k not in known_set for k in vocab), dtype=bool, count=len(vocab))
    has_missing = bool((codes < 0).any())
    if not v2_unknown.any() and not (has_missing and known_set & _V1_MISSING_TEXTS):
        return vocab, codes
    alias: dict[str, str] = {}
    for k in known:
        try:
            canon = _canonical_cat_str(float(k))
        except ValueError:
            continue
        if canon != k and canon not in known_set:
            alias.setdefault(canon, k)
    if alias and v2_unknown.any():
        vocab = [alias.get(k, k) if unk else k for k, unk in zip(vocab, v2_unknown, strict=True)]
        v2_unknown = np.fromiter((k not in known_set for k in vocab), dtype=bool, count=len(vocab))
        if not v2_unknown.any() and not (has_missing and known_set & _V1_MISSING_TEXTS):
            return vocab, codes
    if legacy_factorize is not None:  # Arrow input: the old text of its column
        v1_vocab, v1_codes = legacy_factorize()
    else:
        v1_vocab, v1_codes = _factorize_categorical_values(values, is_pandas=is_pandas, legacy=True)
    v1_known = np.fromiter((k in known_set for k in v1_vocab), dtype=bool, count=len(v1_vocab))
    take = np.append(v2_unknown, True)[codes] & np.append(v1_known, False)[v1_codes]
    if not take.any():
        return vocab, codes
    out_vocab = list(vocab)
    index = {k: i for i, k in enumerate(out_vocab)}
    remap = np.empty(len(v1_vocab), dtype=np.int32)
    for i, k in enumerate(v1_vocab):
        if k not in index:
            index[k] = len(out_vocab)
            out_vocab.append(k)
        remap[i] = index[k]
    out_codes = np.where(take, remap[np.maximum(v1_codes, 0)], codes).astype(np.int32)
    return out_vocab, np.ascontiguousarray(out_codes)


def _is_text_column(col: Any, *, is_pandas: bool) -> bool:
    """Whether categorical_feature="infer" takes this column as categorical: a column of text
    (pandas string dtype, or a plain numpy/object column of str / bytes / mixed values) that cannot
    be read as numbers. Columns the default "auto" reads as numbers (numbers, numeric strings,
    booleans, dates) stay numeric, and extension dtypes such as periods keep their error."""
    if is_pandas:
        import pandas as pd

        dtype = col.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            return False
        if not isinstance(dtype, (pd.StringDtype, np.dtype)) or dtype.kind not in "OUS":
            return False
        try:
            col.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            return True
        return False
    arr = np.asarray(col)
    if arr.dtype.kind not in "OUS":
        return False
    try:
        np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError):
        return True
    return False


def _resolve_categorical_indices(
    n_features: int,
    feature_names: list[str],
    categorical_feature: str | Sequence[int | str] | None,
    auto_indices: list[int],
) -> list[int]:
    if categorical_feature in ("auto", "infer"):  # auto_indices are the columns of that mode
        return sorted(set(auto_indices))
    if categorical_feature is None:
        return []
    if isinstance(categorical_feature, str):
        if categorical_feature in feature_names:
            return [feature_names.index(categorical_feature)]
        raise ValueError(f"Unknown categorical_feature string: {categorical_feature!r}")

    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    resolved: set[int] = set()
    for item in categorical_feature:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(f"Invalid categorical feature specifier: {item!r}")
        if isinstance(item, (int, np.integer)):
            idx = int(item)
            if idx < 0 or idx >= n_features:
                raise ValueError(f"Categorical feature index {idx} out of range [0, {n_features})")
            resolved.add(idx)
        elif isinstance(item, str):
            if item not in name_to_idx:
                raise ValueError(f"Unknown categorical feature name: {item!r}")
            resolved.add(name_to_idx[item])
        else:
            raise TypeError(f"Invalid categorical feature specifier: {item!r}")
    return sorted(resolved)


def _not_numeric_error(name: str, dtype: Any, exc: BaseException, *, index: int | None) -> Exception:
    """The error of a column that cannot be read as numbers, naming it and the fix.

    Same class as the conversion error (ValueError for strings, TypeError for other objects such
    as periods), with its message kept. `index` is the column index for array input, None for a
    DataFrame column."""
    if index is None:
        fix = (
            f"pass categorical_feature=[{name!r}] or convert the column with "
            f"X[{name!r}].astype('category'), or pass categorical_feature='infer' to take every "
            "text column as categorical"
        )
    else:
        fix = (
            f"pass categorical_feature=[{index}] (its column index), or categorical_feature='infer' "
            "to take every text column as categorical"
        )
    cls = TypeError if isinstance(exc, TypeError) else ValueError
    return cls(
        f"Column {name!r} (dtype {dtype}) is not numeric and cannot be converted to float "
        f"({type(exc).__name__}: {exc}). Only pandas 'category' columns are treated as categorical "
        f"by default: for a categorical feature, {fix}; otherwise encode it as numbers."
    )


def _datetime_to_float(values: Any) -> NDArray[np.float64]:
    """datetime64 / timedelta64 values (any unit) as float64 nanoseconds; NaT becomes NaN."""
    arr = np.asarray(values)
    arr = arr.astype("datetime64[ns]" if arr.dtype.kind == "M" else "timedelta64[ns]")
    out = arr.view(np.int64).astype(np.float64)
    out[np.isnat(arr)] = np.nan
    return out


def _pandas_datetime_to_float(col: Any) -> NDArray[np.float64]:
    """A pandas datetime (naive or tz-aware, as UTC) or timedelta column as float64 nanoseconds."""
    dtype = col.dtype
    if dtype.kind == "M":
        if getattr(dtype, "tz", None) is not None:
            col = col.dt.tz_convert("UTC").dt.tz_localize(None)
        return _datetime_to_float(col.to_numpy(dtype="datetime64[ns]"))
    return _datetime_to_float(col.to_numpy(dtype="timedelta64[ns]"))


def _numeric_frame_to_numpy(X: Any) -> NDArray[Any]:
    """A numeric DataFrame as a 2D array. Float frames convert as before; nullable and other
    non-float columns (Int64, Float64, boolean with pd.NA) become float64 with NA as NaN,
    datetimes float64 nanoseconds."""
    if all(dt == np.float64 or dt == np.float32 for dt in X.dtypes):
        return np.asarray(X.to_numpy())
    cols = [_prepare_numeric_1d(X.iloc[:, j], is_pandas=True, name=str(X.columns[j])) for j in range(X.shape[1])]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


def _numeric_matrix_f64(arr: NDArray[Any], names: Sequence[str] | None = None) -> NDArray[np.float64]:
    """A 2D array as contiguous float64. datetime64 / timedelta64 become nanoseconds (NaT = NaN);
    a column that cannot be converted raises a ValueError naming it."""
    if arr.dtype.kind in "Mm":
        return np.ascontiguousarray(_datetime_to_float(arr.reshape(-1)).reshape(arr.shape))
    try:
        return np.ascontiguousarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        for j in range(arr.shape[1]):
            try:
                np.asarray(arr[:, j], dtype=np.float64)
            except (TypeError, ValueError) as col_exc:
                name = names[j] if names is not None else f"f{j}"
                raise _not_numeric_error(name, arr.dtype, col_exc, index=j) from exc
        raise


def _try_zero_copy_df_2d(X: Any) -> NDArray[np.float64] | NDArray[np.float32] | None:
    """A single-block float64/float32 DataFrame as a 2D view without a copy, else None."""
    mgr = getattr(X, "_mgr", None)
    blocks = getattr(mgr, "blocks", None) if mgr is not None else None
    if blocks is None or len(blocks) != 1:
        return None
    dtype = blocks[0].dtype
    if dtype != np.float64 and dtype != np.float32:
        return None
    arr = X.to_numpy(copy=False)
    n_rows, n_features = arr.shape
    if (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
        return arr
    return None


def _prepare_numeric_1d(
    col: Any, *, is_pandas: bool, name: str | None = None, index: int | None = None
) -> NDArray[np.float64] | NDArray[np.float32]:
    label = name if name is not None else (str(col.name) if is_pandas else "?")
    if is_pandas and col.dtype != np.float64 and col.dtype != np.float32:
        if getattr(col.dtype, "kind", None) in ("M", "m"):
            return _pandas_datetime_to_float(col)
        # Nullable and other non-float columns (Int64, Float64, boolean with pd.NA): NA is NaN.
        try:
            return np.ascontiguousarray(col.to_numpy(dtype=np.float64, na_value=np.nan))
        except (TypeError, ValueError) as exc:
            raise _not_numeric_error(label, col.dtype, exc, index=None) from exc
    arr = col.to_numpy() if is_pandas else np.asarray(col)
    if arr.dtype == np.float64 or arr.dtype == np.float32:
        if arr.ndim == 1 and (len(arr) <= 1 or arr.strides[0] > 0):
            return arr
        return np.ascontiguousarray(arr)
    if arr.dtype.kind in "Mm":
        return _datetime_to_float(arr)
    try:
        return np.ascontiguousarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise _not_numeric_error(label, arr.dtype, exc, index=None if is_pandas else index) from exc


# ---- Arrow input (pyarrow Table / RecordBatch / RecordBatchReader, Polars, DuckDB, ...) ----------
# Any object with the Arrow PyCapsule interface (__arrow_c_stream__ / __arrow_c_array__) is read
# through pyarrow, imported only then (an optional dependency, as for LightGBM). The columns go to
# the same entry points as a pandas DataFrame's, with the same values: an Arrow table gives the
# same model and predictions as its table.to_pandas(). Numeric columns without nulls in one chunk
# are passed as views of the Arrow buffers (no copy); dictionary (categorical) columns map their
# dictionary once to miter's category text and their indices to codes.


class _ArrowFrame:
    """A pyarrow Table seen as named columns: what fit / predict / Dataset read from Arrow input.

    `iloc[rows]` selects rows (boolean mask or indices), as the pandas paths do for rows with
    sample weight 0 and held-out validation rows."""

    __slots__ = ("table", "columns", "shape")

    def __init__(self, table: Any) -> None:
        self.table = table
        self.columns = [str(c) for c in table.column_names]
        self.shape = (int(table.num_rows), int(table.num_columns))

    @property
    def iloc(self) -> _ArrowRows:
        return _ArrowRows(self)

    def is_dictionary(self, j: int) -> bool:
        import pyarrow as pa

        return bool(pa.types.is_dictionary(self.table.schema.field(j).type))

    def numeric(self, j: int, name: str) -> NDArray[np.float64] | NDArray[np.float32]:
        return _arrow_numeric_column(self.table.column(j), name)

    def categorical(self, j: int, *, legacy: bool = False) -> tuple[list[str], NDArray[np.int32]]:
        return _arrow_categorical_column(self.table.column(j), legacy=legacy)


class _ArrowRows:
    __slots__ = ("_frame",)

    def __init__(self, frame: _ArrowFrame) -> None:
        self._frame = frame

    def __getitem__(self, rows: Any) -> _ArrowFrame:
        import pyarrow as pa

        idx = np.asarray(rows)
        if idx.dtype == np.bool_:
            return _ArrowFrame(self._frame.table.filter(pa.array(idx)))
        return _ArrowFrame(self._frame.table.take(pa.array(idx.astype(np.int64, copy=False))))


def _import_pyarrow() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Arrow input (pyarrow, Polars, DuckDB or another object with __arrow_c_stream__) needs "
            "pyarrow: pip install 'miter[arrow]' (or pip install pyarrow)"
        ) from exc
    return pa


def _is_arrow_like(obj: Any) -> bool:
    """Whether obj is Arrow data miter reads through pyarrow (not pandas, which has
    __arrow_c_stream__ since 2.2 but keeps its own path, nor numpy)."""
    if isinstance(obj, (_ArrowFrame, np.ndarray)) or _is_pandas_dataframe(obj):
        return False
    cls = type(obj)
    if cls.__module__.split(".")[0] == "pandas":
        return False
    if hasattr(cls, "__arrow_c_stream__") or hasattr(cls, "__arrow_c_array__"):
        return True
    pa = sys.modules.get("pyarrow")  # pyarrow < 14 has no PyCapsule methods
    return pa is not None and isinstance(obj, (pa.Table, pa.RecordBatch, pa.RecordBatchReader))


def _as_arrow_frame(X: Any) -> Any:
    """X as an _ArrowFrame when it is Arrow data (read once: a stream can be consumed only once),
    otherwise X itself."""
    if isinstance(X, _ArrowFrame) or not _is_arrow_like(X):
        return X
    pa = _import_pyarrow()
    if isinstance(X, pa.Table):
        table = X
    elif isinstance(X, pa.RecordBatch):
        table = pa.Table.from_batches([X])
    elif isinstance(X, pa.RecordBatchReader):
        table = X.read_all()
    elif hasattr(X, "__arrow_c_stream__"):
        if not hasattr(pa.RecordBatchReader, "from_stream"):
            raise ImportError(
                f"Reading {type(X).__name__} through the Arrow PyCapsule interface needs pyarrow >= 15 "
                f"(found {pa.__version__}); pass a pyarrow Table instead"
            )
        table = pa.RecordBatchReader.from_stream(X).read_all()
    else:
        batch = pa.record_batch(X)
        table = pa.Table.from_batches([batch])
    if not isinstance(table, pa.Table):  # pragma: no cover - defensive
        raise TypeError(f"Expected tabular Arrow data, got {type(X).__name__}")
    return _ArrowFrame(table)


def _is_named_frame(X: Any) -> bool:
    """Input with column names (pandas DataFrame or Arrow table): names are kept and checked."""
    return isinstance(X, _ArrowFrame) or _is_pandas_dataframe(X)


def _arrow_numeric_column(col: Any, name: str) -> NDArray[np.float64] | NDArray[np.float32]:
    """A numeric Arrow column as the array the pandas path gives for its to_pandas() column:
    float64 / float32 as they are (a view without nulls in one chunk; nulls become NaN),
    integers, booleans, decimals and nulls as float64 (null = NaN), timestamps (as UTC),
    dates and durations as float64 nanoseconds."""
    import pyarrow as pa
    import pyarrow.compute as pc

    typ = col.type
    if pa.types.is_dictionary(typ):  # a categorical column read as numbers
        col = col.cast(typ.value_type)
        typ = typ.value_type
    if pa.types.is_float64(typ) or pa.types.is_float32(typ):
        if col.num_chunks == 1 and col.null_count == 0:
            return cast(NDArray[np.float64], col.chunk(0).to_numpy(zero_copy_only=True))
        out = col.to_numpy()
        if out.dtype != np.float64 and out.dtype != np.float32:  # pragma: no cover - defensive
            out = out.astype(np.float64)
        return cast(NDArray[np.float64], np.ascontiguousarray(out))
    if pa.types.is_timestamp(typ) or pa.types.is_date(typ) or pa.types.is_duration(typ):
        return _datetime_to_float(col.to_numpy())
    if (
        pa.types.is_integer(typ)
        or pa.types.is_boolean(typ)
        or pa.types.is_floating(typ)
        or pa.types.is_decimal(typ)
        or pa.types.is_null(typ)
    ):
        return np.ascontiguousarray(pc.cast(col, pa.float64(), safe=False).to_numpy(), dtype=np.float64)
    exc: Exception = TypeError(f"Arrow type {typ} cannot be converted to float")
    if _arrow_is_string_type(typ):
        # Text columns of numbers are read as numbers, with Python's float() as for pandas
        # string columns.
        try:
            return _arrow_text_to_float(col)
        except (TypeError, ValueError) as parse_exc:
            exc = parse_exc
    raise _not_numeric_error(name, typ, exc, index=None)


def _arrow_is_string_type(typ: Any) -> bool:
    import pyarrow as pa

    return bool(pa.types.is_string(typ) or pa.types.is_large_string(typ) or str(typ) == "string_view")


def _arrow_text_to_float(col: Any) -> NDArray[np.float64]:
    values = col.to_numpy(zero_copy_only=False)  # object array, None for nulls
    values[np.equal(values, None)] = np.nan
    return np.ascontiguousarray(values, dtype=np.float64)


def _arrow_is_text_column(col: Any) -> bool:
    """Whether categorical_feature="infer" takes an Arrow column as categorical: a text column
    that cannot be read as numbers (as for a pandas string column)."""
    if not _arrow_is_string_type(col.type):
        return False
    try:
        _arrow_text_to_float(col)
    except (TypeError, ValueError):
        return True
    return False


def _arrow_values_as_python(values: Any) -> list[Any]:
    """Arrow values as the Python objects pandas gives for them (categories.tolist() of the
    column of table.to_pandas()), so that their category text is the same."""
    import pyarrow as pa

    typ = values.type
    if (
        pa.types.is_string(typ)
        or pa.types.is_large_string(typ)
        or str(typ) == "string_view"
        or pa.types.is_integer(typ)
        or pa.types.is_boolean(typ)
        or pa.types.is_float64(typ)
        or pa.types.is_float32(typ)
        or pa.types.is_null(typ)
    ):
        return cast(list[Any], values.to_pylist())
    if sys.modules.get("pandas") is not None:
        return cast(list[Any], values.to_pandas().tolist())
    return list(values.to_numpy(zero_copy_only=False))


def _arrow_categorical_column(col: Any, *, legacy: bool = False) -> tuple[list[str], NDArray[np.int32]]:
    """(distinct categories as text, codes into them; -1 = missing) of an Arrow column, as
    _factorize_categorical_values gives them for the column of table.to_pandas(): a dictionary
    column by its dictionary (each chunk's dictionary is read once), any other column after
    dictionary_encode (categories in order of first appearance, as pd.factorize). Nulls, NaN and
    null dictionary values are missing."""
    import pyarrow as pa
    import pyarrow.compute as pc

    text = _canonical_cat_str_v1 if legacy else _canonical_cat_str
    if not pa.types.is_dictionary(col.type):
        col = pc.dictionary_encode(col)
    vocab: list[str] = []
    seen: dict[str, int] = {}
    codes = np.empty(len(col), dtype=np.int32)
    prev_dict: Any = None
    remap = np.full(1, -1, dtype=np.int32)  # remap[-1] = -1: a null index stays missing
    pos = 0
    for chunk in col.chunks:
        n = len(chunk)
        if n == 0:
            continue
        dictionary = chunk.dictionary
        if prev_dict is None or not dictionary.equals(prev_dict):
            # Chunks often share one dictionary (dictionary_encode, Polars) or extend the one
            # before (streams): only new values get their text.
            start = 0
            if (
                prev_dict is not None
                and len(dictionary) >= len(prev_dict)
                and dictionary.slice(0, len(prev_dict)).equals(prev_dict)
            ):
                start = len(prev_dict)
            new = np.empty(len(dictionary) + 1, dtype=np.int32)
            new[:start] = remap[:start]
            for k, v in enumerate(_arrow_values_as_python(dictionary.slice(start)), start=start):
                if _is_missing_obj(v):
                    new[k] = -1
                    continue
                key = text(v)
                idx = seen.get(key)
                if idx is None:
                    idx = len(vocab)
                    seen[key] = idx
                    vocab.append(key)
                new[k] = idx
            new[-1] = -1
            remap, prev_dict = new, dictionary
        indices = chunk.indices
        if indices.null_count:
            ind = pc.fill_null(indices.cast(pa.int64()), -1).to_numpy()
        else:
            ind = indices.to_numpy(zero_copy_only=False)
            if ind.dtype.kind == "u":
                ind = ind.astype(np.int64)
        codes[pos : pos + n] = remap[ind]
        pos += n
    return vocab, codes


def _arrow_columns(
    frame: _ArrowFrame, is_cat: Sequence[bool], names: Sequence[str]
) -> tuple[list[NDArray[np.float64] | NDArray[np.float32]], list[list[str]], list[NDArray[np.int32]]]:
    """Numeric columns, category texts and codes of an Arrow frame, for fit_mixed /
    transform_mixed."""
    num_cols: list[NDArray[np.float64] | NDArray[np.float32]] = []
    cat_vocabs: list[list[str]] = []
    cat_indices: list[NDArray[np.int32]] = []
    for j in range(frame.shape[1]):
        if is_cat[j]:
            vocab, codes = frame.categorical(j)
            cat_vocabs.append(vocab)
            cat_indices.append(codes)
        else:
            num_cols.append(frame.numeric(j, names[j]))
    return num_cols, cat_vocabs, cat_indices


def _arrow_predict_inputs(
    frame: _ArrowFrame, model: Any, *, fitted_on_dataframe: bool
) -> tuple[int, list[Any], list[list[str]], list[NDArray[np.int32]]]:
    """The columns of an Arrow frame for predict_raw_mixed (also for a model without categorical
    features: one view per column, no 2D copy). Categories of a model fitted with the old
    category text are matched as for pandas input (_match_legacy_categories)."""
    n_rows, n_features = frame.shape
    if n_features != model.n_features:
        raise ValueError(
            f"X has {n_features} features, but the model is expecting {model.n_features} features as input."
        )
    names = model.feature_names
    if fitted_on_dataframe and frame.columns != names:
        raise ValueError(f"Feature names mismatch: expected {names}, got {frame.columns}")
    is_cat = model.is_categorical
    num_cols, cat_vocabs, cat_indices = _arrow_columns(frame, is_cat, names)
    k = 0
    for j in range(n_features):
        if is_cat[j]:
            cat_vocabs[k], cat_indices[k] = _match_legacy_categories(
                None, cat_vocabs[k], cat_indices[k], model.cat_feature_categories(j),
                is_pandas=False, legacy_factorize=lambda j=j: frame.categorical(j, legacy=True),
            )
            k += 1
    return n_rows, num_cols, cat_vocabs, cat_indices


def _parse_quantizer_mode(mode: str | _core.QuantizerMode) -> _core.QuantizerMode:
    if isinstance(mode, _core.QuantizerMode):
        return mode
    if mode == "linear":
        return _core.QuantizerMode.Linear
    if mode == "quantile":
        return _core.QuantizerMode.Quantile
    if mode == "auto":
        return _core.QuantizerMode.Auto
    if mode == "auto_dataset":
        return _core.QuantizerMode.AutoDataset
    raise ValueError(
        f"quantizer_mode must be 'linear', 'quantile', 'auto' or 'auto_dataset', got {mode!r}"
    )


class TransformedData:
    """Quantized codes and binned features returned by ``Dataset.transform``."""

    def __init__(self, inner: _core.TransformedData) -> None:
        self._inner = inner

    @property
    def n_rows(self) -> int:
        return self._inner.n_rows

    @property
    def n_features(self) -> int:
        return self._inner.n_features

    @property
    def n_num_features(self) -> int:
        return self._inner.n_num_features

    @property
    def codes(self) -> NDArray[np.int16]:
        return self._inner.codes()

    def unsigned_codes(self) -> NDArray[np.uint16]:
        return self._inner.unsigned_codes()

    @property
    def bins(self) -> NDArray[np.uint8]:
        return self._inner.bins()


class Dataset:
    """Preprocessed tabular dataset with Q16r codes and axis/categorical bins."""

    def __init__(
        self,
        X: Any,
        *,
        categorical_feature: str | Sequence[int | str] | None = "auto",
        max_bin: int = 255,
        min_data_per_group: int = 1,
        max_categories: int = 253,
        feature_names: Sequence[str] | None = None,
        n_jobs: int = 1,
        quantizer_mode: str | _core.QuantizerMode = "linear",
    ) -> None:
        X = _as_arrow_frame(X)
        is_df = _is_named_frame(X)
        self._fitted_on_dataframe = is_df
        self._n_jobs = int(n_jobs)
        qmode = _parse_quantizer_mode(quantizer_mode)

        if isinstance(X, _ArrowFrame):
            self._init_arrow(
                X, categorical_feature, max_bin, min_data_per_group, max_categories, feature_names, qmode
            )
            return

        if is_df:
            n_rows, n_features = X.shape
            resolved_names = (
                [str(name) for name in feature_names]
                if feature_names is not None
                else [str(c) for c in X.columns]
            )
            if len(resolved_names) != n_features:
                raise ValueError("feature_names length must match X.shape[1]")
            auto_cats = [j for j in range(n_features) if str(X.dtypes.iloc[j]) == "category"]
            if categorical_feature == "infer":
                auto_cats += [j for j in range(n_features) if _is_text_column(X.iloc[:, j], is_pandas=True)]
            cat_idx = _resolve_categorical_indices(
                n_features, resolved_names, categorical_feature, auto_cats
            )
            if not cat_idx:
                arr_zc = _try_zero_copy_df_2d(X)
                if arr_zc is not None:
                    if arr_zc.dtype == np.float64:
                        self._inner = _core.fit_numeric_f64(
                            cast(NDArray[np.float64], arr_zc), max_bin, resolved_names, self._n_jobs, qmode
                        )
                    else:
                        self._inner = _core.fit_numeric_f32(
                            cast(NDArray[np.float32], arr_zc), max_bin, resolved_names, self._n_jobs, qmode
                        )
                    return
                # Several blocks or dtypes: one view per column instead of a 2D copy of the frame.
                num_cols_only = [
                    _prepare_numeric_1d(X.iloc[:, j], is_pandas=True, name=resolved_names[j])
                    for j in range(n_features)
                ]
                self._inner = _core.fit_mixed(
                    n_rows, [False] * n_features, resolved_names, num_cols_only, [], [], max_bin,
                    min_data_per_group, max_categories, self._n_jobs, qmode,
                )
                return

            cat_set = set(cat_idx)
            is_cat = [j in cat_set for j in range(n_features)]
            num_cols: list[NDArray[np.float64] | NDArray[np.float32]] = []
            cat_vocabs: list[list[str]] = []
            cat_indices: list[NDArray[np.int32]] = []
            for j in range(n_features):
                col = X.iloc[:, j]
                if j in cat_set:
                    vocab, codes = _factorize_categorical_values(col, is_pandas=True)
                    cat_vocabs.append(vocab)
                    cat_indices.append(codes)
                else:
                    num_cols.append(_prepare_numeric_1d(col, is_pandas=True, name=resolved_names[j]))
            self._inner = _core.fit_mixed(
                n_rows,
                is_cat,
                resolved_names,
                num_cols,
                cat_vocabs,
                cat_indices,
                max_bin,
                min_data_per_group,
                max_categories,
                self._n_jobs,
                qmode,
            )
            return

        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {arr.shape}")
        n_rows, n_features = arr.shape
        resolved_names = (
            [str(name) for name in feature_names]
            if feature_names is not None
            else [f"f{j}" for j in range(n_features)]
        )
        if len(resolved_names) != n_features:
            raise ValueError("feature_names length must match X.shape[1]")

        text_cats = (
            [j for j in range(n_features) if _is_text_column(arr[:, j], is_pandas=False)]
            if categorical_feature == "infer"
            else []
        )
        cat_idx = _resolve_categorical_indices(n_features, resolved_names, categorical_feature, text_cats)
        if not cat_idx:
            if arr.dtype == np.float64 and (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
                self._inner = _core.fit_numeric_f64(arr, max_bin, resolved_names, self._n_jobs, qmode)
            elif arr.dtype == np.float32 and (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
                self._inner = _core.fit_numeric_f32(arr, max_bin, resolved_names, self._n_jobs, qmode)
            else:
                arr_f64 = _numeric_matrix_f64(arr, resolved_names)
                self._inner = _core.fit_numeric_f64(arr_f64, max_bin, resolved_names, self._n_jobs, qmode)
            return

        cat_set = set(cat_idx)
        is_cat = [j in cat_set for j in range(n_features)]
        num_cols = []
        cat_vocabs = []
        cat_indices = []
        for j in range(n_features):
            col = arr[:, j]
            if j in cat_set:
                vocab, codes = _factorize_categorical_values(col, is_pandas=False)
                cat_vocabs.append(vocab)
                cat_indices.append(codes)
            else:
                num_cols.append(_prepare_numeric_1d(col, is_pandas=False, name=resolved_names[j], index=j))
        self._inner = _core.fit_mixed(
            n_rows,
            is_cat,
            resolved_names,
            num_cols,
            cat_vocabs,
            cat_indices,
            max_bin,
            min_data_per_group,
            max_categories,
            self._n_jobs,
            qmode,
        )

    def _init_arrow(
        self,
        X: _ArrowFrame,
        categorical_feature: str | Sequence[int | str] | None,
        max_bin: int,
        min_data_per_group: int,
        max_categories: int,
        feature_names: Sequence[str] | None,
        qmode: _core.QuantizerMode,
    ) -> None:
        """Dataset of Arrow input: dictionary columns are categorical with "auto" (as pandas
        'category' columns), columns go to fit_mixed one by one (numeric ones as views)."""
        n_rows, n_features = X.shape
        names = [str(n) for n in feature_names] if feature_names is not None else list(X.columns)
        if len(names) != n_features:
            raise ValueError("feature_names length must match X.shape[1]")
        auto_cats = [j for j in range(n_features) if X.is_dictionary(j)]
        if isinstance(categorical_feature, str) and categorical_feature == "infer":
            # "infer" (feat/fit-ux): dictionary columns and text columns that are not numbers
            auto_cats += [j for j in range(n_features) if _arrow_is_text_column(X.table.column(j))]
            categorical_feature = "auto"
        cat_set = set(_resolve_categorical_indices(n_features, names, categorical_feature, auto_cats))
        is_cat = [j in cat_set for j in range(n_features)]
        num_cols, cat_vocabs, cat_indices = _arrow_columns(X, is_cat, names)
        self._inner = _core.fit_mixed(
            n_rows, is_cat, names, num_cols, cat_vocabs, cat_indices, max_bin,
            min_data_per_group, max_categories, self._n_jobs, qmode,
        )

    def _transform_arrow(self, X: _ArrowFrame) -> TransformedData:
        n_rows, n_features = X.shape
        if n_features != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {n_features}")
        if self._fitted_on_dataframe and X.columns != self.feature_names:
            raise ValueError(f"Feature names mismatch: expected {self.feature_names}, got {X.columns}")
        num_cols, cat_vocabs, cat_indices = _arrow_columns(X, self.is_categorical, self.feature_names)
        return TransformedData(self._inner.transform_mixed(n_rows, num_cols, cat_vocabs, cat_indices, self._n_jobs))

    @property
    def n_rows(self) -> int:
        return self._inner.n_rows

    @property
    def n_features(self) -> int:
        return self._inner.n_features

    @property
    def n_num_features(self) -> int:
        return self._inner.n_num_features

    @property
    def n_cat_features(self) -> int:
        return self._inner.n_cat_features

    @property
    def feature_names(self) -> list[str]:
        return self._inner.feature_names

    @property
    def is_categorical(self) -> list[bool]:
        return self._inner.is_categorical

    @property
    def codes(self) -> NDArray[np.int16]:
        return self._inner.codes()

    def unsigned_codes(self) -> NDArray[np.uint16]:
        return self._inner.unsigned_codes()

    @property
    def bins(self) -> NDArray[np.uint8]:
        return self._inner.bins()

    def quantizer_params(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint8]]:
        return self._inner.quantizer_params()

    def bin_edges(self, feature_idx: int) -> NDArray[np.uint16]:
        return self._inner.bin_edges(feature_idx)

    def num_bins_for_feature(self, feature_idx: int) -> int:
        return self._inner.num_bins_for_feature(feature_idx)

    def cat_categories(self, feature_idx: int) -> list[str]:
        return self._inner.cat_categories(feature_idx)

    def cat_other_code(self, feature_idx: int) -> int:
        return self._inner.cat_other_code(feature_idx)

    def cat_missing_code(self, feature_idx: int) -> int:
        return self._inner.cat_missing_code(feature_idx)

    def transform(self, X: Any) -> TransformedData:
        X = _as_arrow_frame(X)
        if isinstance(X, _ArrowFrame):
            return self._transform_arrow(X)
        is_df = _is_pandas_dataframe(X)
        if is_df:
            n_rows, n_features = X.shape
            if n_features != self.n_features:
                raise ValueError(f"Expected {self.n_features} features, got {n_features}")
            if self._fitted_on_dataframe:
                cols = [str(c) for c in X.columns]
                if cols != self.feature_names:
                    raise ValueError(
                        f"Feature names mismatch: expected {self.feature_names}, got {cols}"
                    )
            if self.n_cat_features == 0:
                arr_zc = _try_zero_copy_df_2d(X)
                if arr_zc is not None:
                    if arr_zc.dtype == np.float64:
                        return TransformedData(
                            self._inner.transform_numeric_f64(cast(NDArray[np.float64], arr_zc), self._n_jobs)
                        )
                    return TransformedData(
                        self._inner.transform_numeric_f32(cast(NDArray[np.float32], arr_zc), self._n_jobs)
                    )
                num_cols_only = [
                    _prepare_numeric_1d(X.iloc[:, j], is_pandas=True, name=self.feature_names[j])
                    for j in range(n_features)
                ]
                return TransformedData(self._inner.transform_mixed(n_rows, num_cols_only, [], [], self._n_jobs))

            is_cat = self.is_categorical
            num_cols: list[NDArray[np.float64] | NDArray[np.float32]] = []
            cat_vocabs: list[list[str]] = []
            cat_indices: list[NDArray[np.int32]] = []
            for j in range(n_features):
                col = X.iloc[:, j]
                if is_cat[j]:
                    vocab, codes = _factorize_categorical_values(col, is_pandas=True)
                    cat_vocabs.append(vocab)
                    cat_indices.append(codes)
                else:
                    num_cols.append(_prepare_numeric_1d(col, is_pandas=True, name=self.feature_names[j]))
            return TransformedData(
                self._inner.transform_mixed(n_rows, num_cols, cat_vocabs, cat_indices, self._n_jobs)
            )

        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D input array, got shape {arr.shape}")
        n_rows, n_features = arr.shape
        if n_features != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {n_features}")
        if self.n_cat_features == 0:
            if arr.dtype == np.float64 and (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
                return TransformedData(self._inner.transform_numeric_f64(arr, self._n_jobs))
            if arr.dtype == np.float32 and (n_rows <= 1 or arr.strides[0] > 0) and (n_features <= 1 or arr.strides[1] > 0):
                return TransformedData(self._inner.transform_numeric_f32(arr, self._n_jobs))
            return TransformedData(
                self._inner.transform_numeric_f64(_numeric_matrix_f64(arr, self.feature_names), self._n_jobs)
            )

        is_cat = self.is_categorical
        num_cols = []
        cat_vocabs = []
        cat_indices = []
        for j in range(n_features):
            col = arr[:, j]
            if is_cat[j]:
                vocab, codes = _factorize_categorical_values(col, is_pandas=False)
                cat_vocabs.append(vocab)
                cat_indices.append(codes)
            else:
                num_cols.append(_prepare_numeric_1d(col, is_pandas=False, name=self.feature_names[j], index=j))
        return TransformedData(
            self._inner.transform_mixed(n_rows, num_cols, cat_vocabs, cat_indices, self._n_jobs)
        )
