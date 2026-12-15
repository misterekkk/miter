"""Arrow input (prod-arrow-train): fit / predict / Dataset read pyarrow Tables, RecordBatches,
RecordBatchReaders, Polars DataFrames and DuckDB relations (Arrow PyCapsule interface) without
converting them to pandas. The reference is the same data as pandas (table.to_pandas()): the
model file and the predictions must be identical, category codes included."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import tracemalloc
import warnings

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from miter import Dataset, MiterClassifier, MiterRegressor  # noqa: E402
from miter.data import _arrow_numeric_column  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _legacy_cat_data import FIXTURE_DF, legacy_f32_df  # noqa: E402

KW = dict(n_estimators=25, early_stopping_rounds=None, random_state=3, n_jobs=2)
LETTERS = np.array([f"c{i}" for i in range(40)])  # > ctr_min_cardinality: CTR features are used


def _model_bytes(est):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.json")
        est.save_model(path)
        with open(path, "rb") as fh:
            return fh.read()


def _mixed_table(n=2000, seed=0, chunks=1):
    """Numeric, nullable integer, boolean, low- and high-cardinality dictionary columns with
    nulls; `chunks` > 1 splits it into record batches whose dictionaries differ."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    x[rng.random(n) < 0.05] = np.nan
    i = rng.integers(0, 7, n)
    hi = rng.choice(LETTERS, n)
    lo = rng.choice(np.array(["red", "green", "blue"]), n)
    lo_mask = rng.random(n) < 0.1
    hi_mask = rng.random(n) < 0.05
    i_mask = rng.random(n) < 0.05
    b = rng.random(n) < 0.5
    y = x * (lo == "red") + (np.char.str_len(hi.astype(str)) == 2) + 0.3 * i + 0.1 * rng.normal(size=n)
    y = np.nan_to_num(y)
    batches = []
    for idx in np.array_split(np.arange(n), chunks):
        batches.append(
            pa.record_batch(
                {
                    "x": pa.array(x[idx]),
                    "i": pa.array(i[idx], mask=i_mask[idx]),
                    "b": pa.array(b[idx]),
                    "lo": pa.array(lo[idx], mask=lo_mask[idx]).dictionary_encode(),
                    "hi": pa.array(hi[idx], mask=hi_mask[idx]).dictionary_encode(),
                }
            )
        )
    return pa.Table.from_batches(batches), y


def _fit_both(cls, table, y, **fit_kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_pd = cls(**KW).fit(table.to_pandas(), y, **fit_kw)
        m_pa = cls(**KW).fit(table, y, **fit_kw)
    return m_pd, m_pa


def test_numeric_table_same_model_and_predictions_as_pandas_and_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 6))
    X[rng.random(X.shape) < 0.03] = np.nan
    y = np.nan_to_num(X[:, 0]) - 2 * np.nan_to_num(X[:, 1]) + rng.normal(size=1500) * 0.1
    table = pa.table({f"f{j}": X[:, j] for j in range(6)})
    m_pd, m_pa = _fit_both(MiterRegressor, table, y)
    m_np = MiterRegressor(**KW).fit(X, y)
    assert _model_bytes(m_pa) == _model_bytes(m_pd)
    assert m_pa._model.n_rounds == m_np._model.n_rounds
    exp = m_pd.predict(table.to_pandas())
    np.testing.assert_array_equal(m_pa.predict(table), exp)
    np.testing.assert_array_equal(m_np.predict(X), exp)
    assert list(m_pa.feature_names_in_) == [f"f{j}" for j in range(6)]


@pytest.mark.parametrize("chunks", [1, 4])
def test_mixed_table_with_dictionaries_and_nulls(chunks):
    table, y = _mixed_table(chunks=chunks)
    assert table.column("hi").num_chunks == chunks
    m_pd, m_pa = _fit_both(MiterRegressor, table, y)
    assert _model_bytes(m_pa) == _model_bytes(m_pd)
    assert m_pa._model.is_categorical == [False, False, False, True, True]
    # Predict on new data with unseen categories and nulls, both ways and crossed.
    test, _ = _mixed_table(n=700, seed=9, chunks=3)
    unseen = pa.array(np.where(np.arange(700) % 5 == 0, "never_seen", test.column("lo").to_numpy(zero_copy_only=False).astype(object))).dictionary_encode()
    test = test.set_column(3, "lo", unseen)
    exp = m_pd.predict(test.to_pandas())
    np.testing.assert_array_equal(m_pa.predict(test), exp)
    np.testing.assert_array_equal(m_pd.predict(test), exp)
    np.testing.assert_array_equal(m_pa.predict(test.to_pandas()), exp)


def test_chunked_table_equals_one_chunk():
    one, y = _mixed_table(chunks=1)
    many, _ = _mixed_table(chunks=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = MiterRegressor(**KW).fit(one, y)
        b = MiterRegressor(**KW).fit(many, y)
    assert _model_bytes(a) == _model_bytes(b)
    np.testing.assert_array_equal(a.predict(many), b.predict(one))


@pytest.mark.parametrize("n_classes", [2, 4])
def test_classifier_with_ctr_categories(n_classes):
    table, y = _mixed_table(n=2500, seed=4)
    yc = np.digitize(y, np.quantile(y, np.linspace(0, 1, n_classes + 1)[1:-1]))
    m_pd, m_pa = _fit_both(MiterClassifier, table, yc)
    assert _model_bytes(m_pa) == _model_bytes(m_pd)
    np.testing.assert_array_equal(m_pa.predict_proba(table), m_pd.predict_proba(table.to_pandas()))
    np.testing.assert_array_equal(m_pa.predict(table), m_pd.predict(table.to_pandas()))


def test_record_batch_and_reader_and_eval_set():
    table, y = _mixed_table(n=1600, seed=2, chunks=3)
    tr, va = table.slice(0, 1200), table.slice(1200)
    kw = dict(KW, early_stopping_rounds=5, n_estimators=60)
    ref = MiterRegressor(**kw).fit(tr.to_pandas(), y[:1200], eval_set=[(va.to_pandas(), y[1200:])])
    reader = pa.RecordBatchReader.from_batches(tr.schema, tr.to_batches())
    m = MiterRegressor(**kw).fit(reader, y[:1200], eval_set=[(va.combine_chunks().to_batches()[0], y[1200:])])
    assert _model_bytes(m) == _model_bytes(ref)
    assert m.best_iteration_ == ref.best_iteration_
    exp = ref.predict(va.to_pandas())
    np.testing.assert_array_equal(m.predict(pa.RecordBatchReader.from_batches(va.schema, va.to_batches())), exp)
    np.testing.assert_array_equal(m.predict(va.combine_chunks().to_batches()[0]), exp)


def test_sample_weight_zero_rows_are_dropped_as_for_pandas():
    table, y = _mixed_table(n=1200, seed=5)
    w = np.ones(len(y))
    w[::3] = 0.0
    m_pd, m_pa = _fit_both(MiterRegressor, table, y, sample_weight=w)
    assert _model_bytes(m_pa) == _model_bytes(m_pd)


def test_string_and_integer_columns_as_categorical_feature():
    rng = np.random.default_rng(6)
    n = 1500
    s = rng.choice(LETTERS, n).astype(object)
    s[rng.random(n) < 0.05] = None
    k = rng.integers(0, 30, n)
    f = rng.choice(np.array([0.5, 1.25, 3.0, 7.0]), n)
    f[rng.random(n) < 0.05] = np.nan
    table = pa.table({"s": pa.array(s, pa.string()), "k": k, "f": f, "x": rng.normal(size=n)})
    y = (k % 3) + (np.nan_to_num(f) > 2) + rng.normal(size=n) * 0.1
    m_pd, m_pa = _fit_both(MiterRegressor, table, y, categorical_feature=["s", "k", "f"])
    assert _model_bytes(m_pa) == _model_bytes(m_pd)
    np.testing.assert_array_equal(m_pa.predict(table), m_pd.predict(table.to_pandas()))


def test_dataset_codes_match_pandas():
    table, _ = _mixed_table(n=800, seed=7, chunks=2)
    a = Dataset(table)
    b = Dataset(table.to_pandas())
    np.testing.assert_array_equal(a.codes, b.codes)
    np.testing.assert_array_equal(a.bins, b.bins)
    assert a.is_categorical == b.is_categorical
    for j in (3, 4):
        assert a.cat_categories(j) == b.cat_categories(j)
    test, _ = _mixed_table(n=300, seed=8)
    np.testing.assert_array_equal(a.transform(test).codes, b.transform(test.to_pandas()).codes)


def test_dictionary_edge_cases_null_and_duplicate_dictionary_values():
    """Null / NaN dictionary entries are missing; values with the same text share a code;
    unused entries are kept like unused pandas categories."""
    idx = pa.array([0, 1, 2, 3, 4, None, 1], pa.int16())
    dct = pa.array([1.0, None, float("nan"), 3.0, 1.0, 9.0])
    col = pa.DictionaryArray.from_arrays(idx, dct)
    table = pa.table({"c": col, "x": np.arange(7.0)})
    ds = Dataset(table)
    assert ds.is_categorical == [True, False]
    from miter.data import _arrow_categorical_column

    vocab, codes = _arrow_categorical_column(table.column("c"))
    assert vocab == ["1", "3", "9"]
    assert codes.tolist() == [0, -1, -1, 1, 0, -1, -1]


def test_numeric_types_like_pandas():
    n = 6
    table = pa.table(
        {
            "i8": pa.array([1, 2, None, 4, 5, 6], pa.int8()),
            "u64": pa.array([1, 2, 3, 4, 5, 2**53 + 1], pa.uint64()),
            "b": pa.array([True, False, None, True, False, True]),
            "f32": pa.array([0.5, None, 1.5, 2.5, 3.5, 4.5], pa.float32()),
            "ts": pa.array([0, 1000, None, 3000, 4000, 5000], pa.timestamp("ms", tz="Europe/Warsaw")),
            "dur": pa.array([1, 2, 3, None, 5, 6], pa.duration("s")),
        }
    )
    df = table.to_pandas()
    from miter.data import _prepare_numeric_1d

    for name in table.column_names:
        got = _arrow_numeric_column(table.column(name), name)
        exp = _prepare_numeric_1d(df[name], is_pandas=True, name=name)
        assert got.dtype == exp.dtype, name
        np.testing.assert_array_equal(got, exp, err_msg=name)
    assert len(got) == n
    # dates: pandas gives datetime.date objects (not numeric); Arrow input reads them as datetimes
    dates = pa.array([0, 1, None], pa.date32())
    np.testing.assert_array_equal(
        _arrow_numeric_column(pa.chunked_array([dates]), "d"), [0.0, 86400e9, np.nan]
    )


def test_string_column_not_categorical_raises_naming_it():
    table = pa.table({"x": [1.0, 2.0, 3.0], "s": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="Column 's'"):
        MiterRegressor(**KW).fit(table, [1.0, 2.0, 3.0], categorical_feature="auto")


def test_feature_names_checked_and_warned():
    table, y = _mixed_table(n=600, seed=11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MiterRegressor(**KW).fit(table, y)
    bad = table.rename_columns(["x", "i", "b", "hi", "lo"])
    with pytest.raises(ValueError, match="Feature names mismatch"):
        m.predict(bad)
    m_np = MiterRegressor(**KW).fit(np.random.default_rng(0).normal(size=(50, 2)), np.arange(50.0))
    with pytest.warns(UserWarning, match="has feature names"):
        m_np.predict(pa.table({"a": [1.0], "b": [2.0]}))
    with pytest.raises(ValueError, match="unique"):
        MiterRegressor(**KW).fit(pa.Table.from_arrays([pa.array([1.0, 2.0])] * 2, names=["a", "a"]), [1.0, 2.0])


def test_legacy_model_predicts_arrow_as_pandas():
    df, _ = legacy_f32_df()
    reg = MiterRegressor.load_model(str(FIXTURE_DF))
    exp = np.array(json.loads(FIXTURE_DF.with_suffix(".expected.json").read_text()))
    np.testing.assert_allclose(reg.predict(pa.Table.from_pandas(df, preserve_index=False)), exp, rtol=1e-12, atol=0)


def test_numeric_columns_are_views_and_fit_does_not_copy_the_table():
    """One-chunk float columns without nulls are passed as views of the Arrow buffers: fitting
    the Dataset of a 160 MB table allocates (numpy, Python) far less than one copy of it."""
    rng = np.random.default_rng(0)
    n, p = 1_000_000, 20
    table = pa.table({f"f{j}": rng.normal(size=n) for j in range(p)})
    col = table.column(0)
    view = _arrow_numeric_column(col, "f0")
    assert view.ctypes.data == col.chunk(0).buffers()[1].address
    tracemalloc.start()
    try:
        ds = Dataset(table, n_jobs=2)
        tr = ds.transform(table)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert tr.n_rows == n
    assert peak < 0.05 * table.nbytes, (peak, table.nbytes)


def test_arrow_capsule_object_without_pyarrow_types():
    """Any object with __arrow_c_stream__ (as Polars / DuckDB / nanoarrow give) is accepted."""

    class Stream:
        def __init__(self, t):
            self._t = t

        def __arrow_c_stream__(self, requested_schema=None):
            return self._t.__arrow_c_stream__(requested_schema)

    if not hasattr(pa.RecordBatchReader, "from_stream"):
        pytest.skip("pyarrow < 15")
    table, y = _mixed_table(n=600, seed=12)
    m_pd, m_pa = _fit_both(MiterRegressor, table, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_s = MiterRegressor(**KW).fit(Stream(table), y)
    assert _model_bytes(m_s) == _model_bytes(m_pd)
    np.testing.assert_array_equal(m_s.predict(Stream(table)), m_pd.predict(table.to_pandas()))


def test_polars_categorical_enum_and_nulls():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(13)
    n = 1500
    hi = rng.choice(LETTERS, n).tolist()
    for k in range(0, n, 23):
        hi[k] = None
    lo = rng.choice(np.array(["s", "m", "l"]), n).tolist()
    x = rng.normal(size=n)
    df = pl.DataFrame(
        {
            "x": x,
            "i": pl.Series(rng.integers(0, 5, n)).cast(pl.Int32),
            "hi": pl.Series(hi, dtype=pl.Categorical),
            "lo": pl.Series(lo, dtype=pl.Enum(["l", "m", "s"])),
        }
    )
    y = x + np.array([v == "s" for v in lo]) + rng.normal(size=n) * 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_pd = MiterRegressor(**KW).fit(df.to_pandas(), y)
        m_pl = MiterRegressor(**KW).fit(df, y)
    assert m_pl._model.is_categorical == [False, False, True, True]
    assert _model_bytes(m_pl) == _model_bytes(m_pd)
    test = df.slice(0, 300).with_columns(pl.Series("hi", ["unseen"] * 300, dtype=pl.Categorical))
    np.testing.assert_array_equal(m_pl.predict(test), m_pd.predict(test.to_pandas()))
    # chunked Polars frame (vstack without rechunk)
    stacked = pl.concat([df.slice(0, 700), df.slice(700)], rechunk=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_st = MiterRegressor(**KW).fit(stacked, y)
    assert _model_bytes(m_st) == _model_bytes(m_pd)


def test_duckdb_relation():
    """DuckDB hands dictionary columns back as plain strings (ENUM columns as dictionaries):
    strings need categorical_feature, as for pandas string columns."""
    duckdb = pytest.importorskip("duckdb")
    table, y = _mixed_table(n=1200, seed=14)
    con = duckdb.connect()
    con.register("t", table)
    con.sql("CREATE TYPE size AS ENUM ('blue', 'green', 'red')")
    query = "SELECT x, i, b, lo::size AS lo, hi FROM t"
    ref_table = pa.table(con.sql(query))
    assert pa.types.is_dictionary(ref_table.schema.field("lo").type)
    assert pa.types.is_string(ref_table.schema.field("hi").type)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_pd = MiterRegressor(**KW).fit(ref_table.to_pandas(), y, categorical_feature=["lo", "hi"])
        m_db = MiterRegressor(**KW).fit(con.sql(query), y, categorical_feature=["lo", "hi"])
    assert _model_bytes(m_db) == _model_bytes(m_pd)
    np.testing.assert_array_equal(m_db.predict(con.sql(query)), m_pd.predict(ref_table.to_pandas()))


def test_text_columns_of_numbers_are_numbers_like_pandas():
    from miter.data import _prepare_numeric_1d

    col = pa.chunked_array([pa.array(["1.5", None, " 2", "1e3", "nan"]), pa.array(["-0.25"])])
    table = pa.table({"s": col})
    exp = _prepare_numeric_1d(table.to_pandas()["s"], is_pandas=True, name="s")
    np.testing.assert_array_equal(_arrow_numeric_column(table.column("s"), "s"), exp)


def test_infer_takes_text_columns_not_numeric_strings():
    """categorical_feature="infer" (feat/fit-ux) on Arrow input: dictionary columns and text
    columns that are not numbers are categorical; text columns of numbers stay numeric."""
    table = pa.table(
        {
            "d": pa.array(["u", "v", "u", "w"]).dictionary_encode(),
            "t": pa.array(["a", "b", None, "a"]),
            "n": pa.array(["1", "2.5", None, "4"]),
            "x": [0.0, 1.0, 2.0, 3.0],
        }
    )
    assert Dataset(table, categorical_feature="infer").is_categorical == [True, True, False, False]
    assert Dataset(table, categorical_feature=["d", "t"]).is_categorical == [True, True, False, False]
