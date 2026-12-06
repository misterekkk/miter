"""Bug classes from other GBDT libraries, each checked on miter with a tiny reproducer.

From the 2026-12-05 audit (notes/audit_2026-12-05/BUGS.md: 72 classes collected from closed or
confirmed LightGBM, XGBoost, CatBoost and scikit-learn HistGradientBoosting issues). Each case
returns (ok, detail): True = PASS, False = FAIL, None = INFO (behaviour recorded, no rule).
tests/python/test_bug_classes.py runs them; ``python _bug_classes.py [name-substring ...]`` prints them.
"""

from __future__ import annotations

import copy
import os
import pickle
import sys
import tempfile
import threading
import traceback
import warnings

import numpy as np
import pandas as pd
from miter import MiterClassifier, MiterRegressor

NJ = 2
CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def rng(seed=0):
    return np.random.default_rng(seed)


def reg(**kw):
    p = dict(n_estimators=30, n_jobs=NJ, early_stopping_rounds=None, random_state=0)
    p.update(kw)
    return MiterRegressor(**p)


def clf(**kw):
    p = dict(n_estimators=30, n_jobs=NJ, early_stopping_rounds=None, random_state=0)
    p.update(kw)
    return MiterClassifier(**p)


def data(n=300, d=4, seed=0, task="reg"):
    r = rng(seed)
    X = r.normal(size=(n, d))
    s = X[:, 0] + 0.5 * X[:, 1] ** 2 - X[:, 2] * (X[:, 3] > 0)
    if task == "reg":
        return X, s + 0.1 * r.normal(size=n)
    if task == "bin":
        return X, (s + 0.3 * r.normal(size=n) > np.median(s)).astype(int)
    q = np.quantile(s, [1 / 3, 2 / 3])
    return X, np.digitize(s, q)


def eq(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return bool(np.all(a == b))


def maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


# ---------------------------------------------------------------- missing values / NaN


@case
def c01_nan_only_at_predict():
    """sklearn#28772, LightGBM#2921/#6139: NaN seen only at predict time."""
    X, y = data()
    m = reg().fit(X, y)
    Xt = X[:5].copy()
    Xt[:, 0] = np.nan
    p = m.predict(Xt)
    ok = np.all(np.isfinite(p))
    # Also: numpy vs pandas give the same for NaN rows.
    m2 = reg().fit(pd.DataFrame(X, columns=list("abcd")), y)
    p2 = m2.predict(pd.DataFrame(Xt, columns=list("abcd")))
    return ok and eq(p, p2), f"finite={ok}, numpy==pandas={eq(p, p2)}, p[:3]={p[:3]}"


@case
def c02_all_nan_column():
    """sklearn#35327, xgboost#9408: a column that is entirely missing at fit."""
    X, y = data()
    X = X.copy()
    X[:, 1] = np.nan
    m = reg().fit(X, y)
    p = m.predict(X)
    imp = m.feature_importances_
    Xt = X[:5].copy()
    Xt[:, 1] = 3.0  # value at predict where fit had only NaN
    p2 = m.predict(Xt)
    return bool(
        np.all(np.isfinite(p)) and np.all(np.isfinite(p2)) and imp[1] == 0
    ), f"imp={imp}"


@case
def c03_zero_and_nan_column():
    """LightGBM#991: bin creation for a column with only 0 and NaN."""
    r = rng(1)
    n = 400
    x = np.where(r.random(n) < 0.5, 0.0, np.nan)
    X = np.c_[x, r.normal(size=n)]
    y = np.isnan(x).astype(float) * 2 + 0.1 * r.normal(size=n)
    m = reg().fit(X, y)
    p = m.predict(X)
    err = np.mean(np.abs(p - np.isnan(x) * 2))
    return (
        err < 0.3,
        f"mean abs err vs NaN-indicator signal = {err:.3f} (expect small: NaN must be separable from 0)",
    )


@case
def c04_nan_signal_learned_classifier():
    """LightGBM#6139/xgboost#8573: missingness carries the signal; NaN routed consistently in train/predict."""
    r = rng(2)
    n = 600
    x = r.normal(size=n)
    miss = r.random(n) < 0.3
    y = miss.astype(int)
    x[miss] = np.nan
    X = np.c_[x, r.normal(size=n)]
    m = clf().fit(X, y)
    acc = np.mean(m.predict(X) == y)
    return acc > 0.99, f"train acc={acc:.3f}"


# ---------------------------------------------------------------- inf / extreme values


@case
def c05_inf_in_features():
    """LightGBM#4946 (left_count>0 check), xgboost inf handling: +-inf in X at fit and predict."""
    X, y = data()
    X = X.copy()
    X[:10, 0] = np.inf
    X[10:20, 0] = -np.inf
    y = y.copy()
    y[:10] += 5
    y[10:20] -= 5
    try:
        m = reg().fit(X, y)
    except Exception as e:  # noqa: BLE001
        return None, f"fit raised {type(e).__name__}: {e}"
    p = m.predict(X)
    return bool(
        np.all(np.isfinite(p))
        and p[:10].mean() > p[20:].mean() + 2
        and p[10:20].mean() < p[20:].mean() - 2
    ), (
        f"finite={np.all(np.isfinite(p))} mean(+inf rows)={p[:10].mean():.2f} mean(-inf)={p[10:20].mean():.2f} rest={p[20:].mean():.2f}"
    )


@case
def c06_extreme_magnitudes():
    """xgboost#4060-like: values near float max / denormals; quantizer must not produce NaN."""
    r = rng(3)
    n = 300
    x0 = r.normal(size=n) * 1e300
    x1 = r.normal(size=n) * 1e-310
    X = np.c_[x0, x1, r.normal(size=n)]
    y = (x0 > 0).astype(float) + (x1 > 0).astype(float)
    res = {}
    for q in ("linear", "quantile", "auto"):
        try:
            m = reg(quantizer=q).fit(X, y)
            p = m.predict(X)
            res[q] = (
                round(float(np.mean(np.abs(p - y))), 3)
                if np.all(np.isfinite(p))
                else "nonfinite"
            )
        except Exception as e:  # noqa: BLE001
            res[q] = f"{type(e).__name__}: {e}"
    ok = all(isinstance(v, float) and v < 0.3 for v in res.values())
    return ok, f"MAE per quantizer {res} (signal on x0 sign and x1 sign; expect < 0.3)"


@case
def c07_inf_at_predict_only():
    """Inf only at predict: must go to the extreme bin, finite output."""
    X, y = data()
    m = reg().fit(X, y)
    Xt = np.repeat(X[:1], 4, axis=0)  # same row; only column 0 changes
    Xt[0, 0] = np.inf
    Xt[1, 0] = -np.inf
    Xt[2, 0] = 1e308
    Xt[3, 0] = -1e308
    p = m.predict(Xt)
    ok = np.all(np.isfinite(p)) and p[0] == p[2] and p[1] == p[3]
    return bool(ok), f"p={p} (inf should equal 1e308 row, -inf the -1e308 row)"


# ---------------------------------------------------------------- precision at thresholds


@case
def c08_float32_vs_float64_predict():
    """xgboost#4060, LightGBM#1856/#5822: same values via float32 vs float64 input must predict identically."""
    r = rng(4)
    X = r.normal(size=(500, 3)).astype(np.float32)
    y = X[:, 0] * 2 + (X[:, 1] > 0.1)
    m = reg(n_estimators=100).fit(X.astype(np.float64), y)
    p32 = m.predict(X)
    p64 = m.predict(X.astype(np.float64))
    return eq(p32, p64), f"max diff {maxdiff(p32, p64):.3g}"


@case
def c09_threshold_boundary_values():
    """xgboost#4060: training values sitting exactly on bin edges predict like training rows."""
    r = rng(5)
    # Few distinct values -> bin edges fall between them; check that in-sample predictions
    # of the fitted evaluator agree with the train-time scores (no row flips sides).
    x = r.integers(0, 20, size=600) * 0.1  # 0.1 steps: not exactly representable
    X = np.c_[x, r.normal(size=600)]
    y = np.sin(x * 3) + 0.01 * r.normal(size=600)
    m = reg(n_estimators=50)
    train = np.asarray(m._fit_impl(X, y).final_train_scores()).ravel()
    p = m.predict(X)
    d = maxdiff(p, train)
    return d < 1e-6, f"max |predict - train-time score| = {d:.3g}"


@case
def c10_float32_training_data():
    """LightGBM#5822: fit on float32, predict on float32 and float64 of the same values."""
    r = rng(6)
    X = (r.normal(size=(400, 3)) * 1000).astype(np.float32)
    y = (X[:, 0] > 123.456).astype(float) + X[:, 1] / 1000
    m = reg(n_estimators=60)
    train = np.asarray(m._fit_impl(X, y).final_train_scores()).ravel()
    p1 = m.predict(X)
    p2 = m.predict(X.astype(np.float64))
    return (
        eq(p1, p2) and maxdiff(p1, train) < 1e-6,
        f"f32 vs f64 {maxdiff(p1, p2):.3g}; vs train scores {maxdiff(p1, train):.3g}",
    )


@case
def c11_large_target_offset():
    """Regression target with large offset (1e8 + x): float32 leaf/gradient precision loss."""
    r = rng(7)
    X = r.normal(size=(500, 2))
    y = 1e8 + X[:, 0]
    m = reg(n_estimators=200, learning_rate=0.1).fit(X, y)
    p = m.predict(X)
    err = np.mean(np.abs(p - y))
    m0 = reg(n_estimators=200, learning_rate=0.1).fit(X, y - 1e8)
    err0 = np.mean(np.abs(m0.predict(X) - (y - 1e8)))
    return err < 2 * err0 + 1e-3, f"MAE with offset 1e8: {err:.4f}; without: {err0:.4f}"


# ---------------------------------------------------------------- input formats


@case
def c12_numpy_vs_pandas_numeric():
    """LightGBM#5162, xgboost#5456: equivalent inputs (numpy, DataFrame, float32 DF, mixed dtypes) predict the same."""
    X, y = data()
    m = reg().fit(X, y)
    df = pd.DataFrame(X)
    dfm = df.copy()
    dfm[0] = dfm[0].astype(np.float32)
    dfi = pd.DataFrame(np.round(X * 10).astype(int))
    ps = [
        m.predict(X),
        m.predict(df),
        m.predict(X.astype(np.float32)),
        m.predict(dfm.astype(np.float32)),
    ]
    pm = m.predict(dfm)
    ref = m.predict(dfm.to_numpy(dtype=np.float64))
    pi = m.predict(dfi)
    pi_ref = m.predict(dfi.to_numpy(dtype=np.float64))
    ok = eq(ps[0], ps[1]) and eq(ps[2], ps[3]) and eq(pm, ref) and eq(pi, pi_ref)
    return (
        ok,
        f"np==df {eq(ps[0], ps[1])}, f32 np==df {eq(ps[2], ps[3])}, mixed dtypes {eq(pm, ref)}, int df {eq(pi, pi_ref)}",
    )


@case
def c13_array_layouts():
    """Non-C-contiguous predict input: Fortran order, reversed rows, column slices, negative strides."""
    X, y = data()
    m = reg().fit(X, y)
    ref = m.predict(np.ascontiguousarray(X))
    out = {
        "fortran": eq(m.predict(np.asfortranarray(X)), ref),
        "rev_rows": eq(m.predict(X[::-1])[::-1], ref),
        "step2_rows": eq(m.predict(X[::2]), ref[::2]),
        "rev_cols_of_wider": None,
    }
    W = np.c_[X[:, ::-1], np.zeros(len(X))]  # columns 0..3 of W[:, 3::-1] are X
    out["rev_cols_of_wider"] = eq(m.predict(W[:, 3::-1]), ref)
    out["f32_fortran"] = eq(
        m.predict(np.asfortranarray(X.astype(np.float32))),
        m.predict(X.astype(np.float32)),
    )
    return all(out.values()), str(out)


@case
def c14_non_float_dtypes():
    """int / bool / uint8 / float16 / object-of-floats arrays at fit and predict."""
    r = rng(8)
    Xi = r.integers(0, 50, size=(300, 3))
    y = (Xi[:, 0] > 25).astype(float)
    m = reg().fit(Xi, y)
    ref = m.predict(Xi.astype(np.float64))
    res = {}
    for name, A in {
        "int64": Xi,
        "int32": Xi.astype(np.int32),
        "uint8": Xi.astype(np.uint8),
        "float16": Xi.astype(np.float16),
        "object": Xi.astype(object),
    }.items():
        try:
            res[name] = eq(m.predict(A), ref)
        except Exception as e:  # noqa: BLE001
            res[name] = f"{type(e).__name__}: {e}"
    try:
        mb = reg().fit(Xi > 25, y)
        res["bool_fit"] = eq(mb.predict(Xi > 25), mb.predict((Xi > 25).astype(float)))
    except Exception as e:  # noqa: BLE001
        res["bool_fit"] = f"{type(e).__name__}: {e}"
    return all(v is True for v in res.values()), str(res)


@case
def c15_pandas_nullable_and_string():
    """CatBoost#2096 (IntegerArray), #2037 (pd.NA), #1965 (string dtype)."""
    r = rng(9)
    n = 300
    a = pd.array(r.integers(0, 5, n), dtype="Int64")
    a[::7] = pd.NA
    s = pd.array(r.choice(["x", "y", "z"], n), dtype="string")
    s[::11] = pd.NA
    df = pd.DataFrame(
        {
            "a": a,
            "b": pd.array(r.normal(size=n), dtype="Float64"),
            "s": s.astype("category"),
        }
    )
    y = (np.asarray(a.fillna(0), dtype=float) > 2).astype(int)
    res = {}
    try:
        m = clf().fit(df, y)
        p = m.predict_proba(df)
        res["fit_predict"] = bool(np.all(np.isfinite(p)))
        df2 = df.copy()
        df2["s"] = s  # string dtype, not category, at predict
        res["string_dtype_at_predict"] = eq(m.predict_proba(df2), p)
    except Exception as e:  # noqa: BLE001
        res["err"] = f"{type(e).__name__}: {e}"
    return all(v is True for v in res.values()), str(res)


@case
def c16_object_string_column_without_category_dtype():
    """LightGBM#2362: a plain object/str column (not 'category' dtype) - clear error or categorical?"""
    r = rng(10)
    df = pd.DataFrame({"s": r.choice(["lo", "hi"], 200), "x": r.normal(size=200)})
    y = (df["s"] == "hi").astype(int)
    try:
        m = clf().fit(df, y)
        return (
            None,
            f"fit OK, acc={np.mean(m.predict(df) == y):.2f}, is_cat={m._model.is_categorical}",
        )
    except Exception as e:  # noqa: BLE001
        return None, f"fit raised {type(e).__name__}: {str(e)[:160]}"


# ---------------------------------------------------------------- categoricals


def cat_frame(n=400, seed=11, k=6):
    r = rng(seed)
    cats = [f"c{i}" for i in range(k)]
    c = r.choice(cats, n)
    eff = {cv: i * 0.7 for i, cv in enumerate(cats)}
    x = r.normal(size=n)
    y = np.array([eff[v] for v in c]) + 0.3 * x + 0.1 * r.normal(size=n)
    return pd.DataFrame({"c": pd.Categorical(c, categories=cats), "x": x}), y


@case
def c17_category_order_mismatch():
    """LightGBM#5244/#5902, sklearn#26084: same values, categories listed in a different order at predict."""
    df, y = cat_frame()
    m = reg().fit(df, y)
    p = m.predict(df)
    df2 = df.copy()
    df2["c"] = df2["c"].cat.reorder_categories(list(reversed(df2["c"].cat.categories)))
    df3 = df.copy()
    df3["c"] = pd.Categorical(
        df["c"].astype(str)
    )  # categories inferred from values (sorted)
    df4 = df.iloc[:10].copy()
    df4["c"] = df4["c"].cat.remove_unused_categories()
    return eq(m.predict(df2), p) and eq(m.predict(df3), p) and eq(
        m.predict(df4), p[:10]
    ), (
        f"reordered {eq(m.predict(df2), p)}, re-inferred {eq(m.predict(df3), p)}, subset-unused-removed {eq(m.predict(df4), p[:10])}"
    )


@case
def c18_unseen_category_and_no_input_mutation():
    """LightGBM#6195 (predict corrupts pandas categoricals with unseen values), #6908/#1936 unseen category."""
    df, y = cat_frame()
    m = reg().fit(df, y)
    t = pd.DataFrame(
        {"c": pd.Categorical(["c0", "NEW", None, "c5"]), "x": [0.0, 0.0, 0.0, 0.0]}
    )
    before = t.copy(deep=True)
    p = m.predict(t)
    unchanged = t.equals(before) and list(t["c"].cat.categories) == list(
        before["c"].cat.categories
    )
    return bool(
        np.all(np.isfinite(p)) and unchanged
    ), f"p={np.round(p, 3)}, input unchanged={unchanged}"


@case
def c19_categorical_nan_train_and_predict():
    """CatBoost#1502, sklearn#25627: NaN inside a categorical column at fit carries signal."""
    r = rng(12)
    n = 500
    c = r.choice(["a", "b", None], n, p=[0.4, 0.4, 0.2])
    y = np.array([{"a": 0.0, "b": 1.0, None: 3.0}[v] for v in c]) + 0.05 * r.normal(
        size=n
    )
    df = pd.DataFrame({"c": pd.Categorical(c), "x": r.normal(size=n)})
    m = reg(n_estimators=100, learning_rate=0.2).fit(df, y)
    t = pd.DataFrame({"c": pd.Categorical(["a", "b", None, np.nan]), "x": [0.0] * 4})
    p = m.predict(t)
    return bool(
        abs(p[2] - 3) < 0.3 and p[2] == p[3]
    ), f"pred a,b,None,nan = {np.round(p, 3)} (None/NaN expect ~3)"


@case
def c20_categorical_numpy_vs_pandas():
    """LightGBM#5162: categorical model fed numpy object array vs DataFrame."""
    df, y = cat_frame()
    m = reg().fit(df, y, categorical_feature=["c"])
    p = m.predict(df)
    try:
        pn = m.predict(df.to_numpy(dtype=object))
        return (
            eq(p, pn),
            f"df==numpy-object {eq(p, pn)} maxdiff {maxdiff(p, pn) if pn.shape == p.shape else 'shape'}",
        )
    except Exception as e:  # noqa: BLE001
        return None, f"numpy predict raised {type(e).__name__}: {e}"


@case
def c21_int_vs_str_vs_float_categories():
    """sklearn#26084: categories given as ints at fit, as strings / floats at predict."""
    r = rng(13)
    n = 400
    c = r.integers(0, 6, n)
    y = c * 1.0 + 0.1 * r.normal(size=n)
    df = pd.DataFrame({"c": pd.Categorical(c), "x": r.normal(size=n)})
    m = reg().fit(df, y)
    p = m.predict(df)
    t_str = df.assign(c=pd.Categorical(c.astype(str)))
    t_flt = df.assign(c=pd.Categorical(c.astype(float)))
    t_f32 = df.assign(c=pd.Categorical(c.astype(np.float32)))
    t_obj = df.assign(c=c.astype(object))
    out = {
        k: eq(m.predict(v), p)
        for k, v in dict(str=t_str, float=t_flt, f32=t_f32, obj=t_obj).items()
    }
    return all(out.values()), str(out)


@case
def c22_float_categories_precision():
    """Category values like 0.1 given as float64 at fit and float32 at predict (text of value differs)."""
    r = rng(14)
    vals = np.array([0.1, 0.2, 0.3, 0.7])
    c = r.choice(vals, 400)
    y = c * 10 + 0.1 * r.normal(size=400)
    df = pd.DataFrame({"c": pd.Categorical(c), "x": r.normal(size=400)})
    m = reg().fit(df, y)
    p = m.predict(df)
    t = df.assign(c=pd.Categorical(c.astype(np.float32)))
    p2 = m.predict(t)
    return (
        None,
        f"float32 categories at predict equal float64 fit: {eq(p, p2)} (maxdiff {maxdiff(p, p2):.3g}) - texts {[str(v) for v in t['c'].cat.categories[:2]]}",
    )


@case
def c23_high_cardinality_categorical():
    """LightGBM#6273 (hang with high-cardinality categoricals): 3000 categories, 4000 rows, beyond max_categories."""
    r = rng(15)
    n = 4000
    c = r.integers(0, 3000, n)
    y = (c % 2) + 0.1 * r.normal(size=n)
    df = pd.DataFrame({"c": pd.Categorical(c.astype(str)), "x": r.normal(size=n)})
    import time

    t0 = time.time()
    m = reg(n_estimators=20).fit(df, y)
    p = m.predict(df)
    t = time.time() - t0
    return bool(
        np.all(np.isfinite(p)) and t < 60
    ), f"fit+predict {t:.1f}s, finite={np.all(np.isfinite(p))}"


@case
def c24_categorical_bool_dtype_column():
    """Bool / mixed-type object categorical column: True vs 1 vs '1' texts."""
    r = rng(16)
    b = r.random(300) < 0.5
    df = pd.DataFrame({"b": pd.Categorical(b), "x": r.normal(size=300)})
    y = b.astype(float)
    m = reg().fit(df, y)
    p = m.predict(df)
    t = df.assign(b=pd.Categorical(b.astype(int)))
    p2 = m.predict(t)
    return (
        None,
        f"bool categories fit, int 0/1 at predict equal? {eq(p, p2)} (texts 'True' vs '1' differ by design?)",
    )


# ---------------------------------------------------------------- labels / classes


@case
def c25_bool_labels():
    """CatBoost#2243 (predictions str when labels bool), #2133."""
    X, y = data(task="bin")
    yb = y.astype(bool)
    m = clf().fit(X, yb)
    p = m.predict(X)
    return p.dtype == bool and set(np.unique(p)) <= {
        True,
        False,
    }, f"predict dtype={p.dtype}, classes_={m.classes_}"


@case
def c26_string_labels_and_load_model():
    """CatBoost#523 (can't convert label back to class name), xgboost label encoding: string labels survive save/load."""
    X, y = data(task="multi")
    ys = np.array(["cat", "dog", "emu"])[y]
    m = clf().fit(X, ys)
    p = m.predict(X)
    ok_fit = p.dtype.kind in "UO" and set(p) <= {"cat", "dog", "emu"}
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.json")
        m.save_model(f)
        m2 = MiterClassifier.load_model(f)
        p2 = m2.predict(X)
    pk = pickle.loads(pickle.dumps(m)).predict(X)
    return bool(ok_fit and eq(p2, p) and eq(pk, p)), (
        f"fit labels ok={ok_fit}; after load_model classes_={m2.classes_} predict[:3]={p2[:3]} vs {p[:3]}; pickle ok={eq(pk, p)}"
    )


@case
def c27_binary_labels_not_01_after_load():
    """Binary labels {-1, 1} / {1, 2}: classes_ after save/load (xgboost #4552-family)."""
    X, y = data(task="bin")
    out = {}
    for lab in ([-1, 1], [1, 2], [0, 1]):
        yy = np.array(lab)[y]
        m = clf().fit(X, yy)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "m.json")
            m.save_model(f)
            m2 = MiterClassifier.load_model(f)
        out[str(lab)] = (eq(m.predict(X), m2.predict(X)), list(m2.classes_))
    return all(v[0] for v in out.values()), str(out)


@case
def c28_single_class():
    """LightGBM/xgboost/sklearn: training data with a single class -> clear error."""
    X, _ = data()
    try:
        clf().fit(X, np.zeros(len(X), int))
        return False, "fit succeeded on one class"
    except ValueError as e:
        msg1 = str(e)
    # single class left after zero weights drop the other
    y = np.r_[np.zeros(len(X) - 5, int), np.ones(5, int)]
    w = np.r_[np.ones(len(X) - 5), np.zeros(5)]
    try:
        clf().fit(X, y, sample_weight=w)
        return False, "fit succeeded with one class after weight-0 drop"
    except ValueError as e:
        msg2 = str(e)
    return True, f"'{msg1}' / '{msg2}'"


@case
def c29_noncontiguous_multiclass_labels():
    """xgboost (labels must be 0..K-1), LightGBM#4808: labels {3, 7, 10}."""
    X, y = data(task="multi")
    yy = np.array([3, 7, 10])[y]
    m = clf().fit(X, yy)
    p = m.predict(X)
    pr = m.predict_proba(X)
    ok = (
        set(np.unique(p)) <= {3, 7, 10}
        and pr.shape == (len(X), 3)
        and np.mean(p == yy) > 0.7
    )
    # order of proba columns matches classes_
    agree = eq(m.classes_[np.argmax(pr, 1)], p)
    return (
        bool(ok and agree),
        f"classes_={m.classes_}, acc={np.mean(p == yy):.2f}, proba-col order agrees={agree}",
    )


@case
def c30_class_missing_from_bag():
    """Multiclass class with 1 row, bagging/feature_fraction < 1: class missing from a bag (CatBoost#1022)."""
    X, y = data(n=200, task="multi")
    y = y.copy()
    y[0] = 3  # 4th class, one row
    out = {}
    for mc, kw in (("per_class", dict(bagging_fraction=0.5)), ("shared", {})):
        m = clf(feature_fraction=0.5, multiclass_trees=mc, **kw).fit(X, y)
        pr = m.predict_proba(X)
        out[mc] = (
            bool(np.all(np.isfinite(pr)) and np.allclose(pr.sum(1), 1)),
            round(float(pr[0, 3]), 3),
            pr.shape,
        )
    return all(v[0] for v in out.values()), str(out)


@case
def c31_eval_set_missing_class():
    """CatBoost#1454-family: eval_set lacks one class / has only one class."""
    X, y = data(task="multi")
    Xv, yv = X[:60], y[:60].copy()
    keep = yv != 2
    out = {}
    m = clf(early_stopping_rounds=10, n_estimators=200).fit(
        X[60:], y[60:], eval_set=[(Xv[keep], yv[keep])]
    )
    out["missing_class"] = (m.best_iteration_, bool(np.all(np.isfinite(m.val_loss_))))
    one = yv == 0
    m = clf(early_stopping_rounds=10, n_estimators=200).fit(
        X[60:], y[60:], eval_set=[(Xv[one], yv[one])]
    )
    out["one_class"] = (m.best_iteration_, bool(np.all(np.isfinite(m.val_loss_))))
    return all(v[1] for v in out.values()), str(out)


@case
def c32_extreme_imbalance():
    """One positive in 500 rows: finite probabilities, no NaN raw scores."""
    X, _ = data(n=500)
    y = np.zeros(500, int)
    y[17] = 1
    m = clf(n_estimators=50).fit(X, y)
    pr = m.predict_proba(X)
    return bool(
        np.all(np.isfinite(pr)) and pr[:, 1].max() < 1
    ), f"p(pos) row17={pr[17, 1]:.4f}, max other={np.delete(pr[:, 1], 17).max():.4f}"


@case
def c33_separable_logloss_finite():
    """xgboost#6723 (eval shows nan): perfectly separable data, long training, val loss finite."""
    r = rng(17)
    X = r.normal(size=(300, 2))
    y = (X[:, 0] > 0).astype(int)
    m = clf(n_estimators=400, learning_rate=0.5, early_stopping_rounds=None).fit(
        X, y, eval_set=[(X, y)]
    )
    vl = np.array(m.val_loss_)
    pr = m.predict_proba(X)
    return bool(
        np.all(np.isfinite(vl)) and np.all(np.isfinite(pr))
    ), f"last val loss={vl[-1]:.3g}, min p={pr.min():.3g}"


@case
def c34_many_classes_few_rows():
    """20 classes, 2 rows each."""
    r = rng(18)
    X = r.normal(size=(40, 3))
    y = np.repeat(np.arange(20), 2)
    out = {}
    for mc in ("per_class", "shared"):
        m = clf(multiclass_trees=mc).fit(X, y)
        pr = m.predict_proba(X)
        out[mc] = bool(
            np.all(np.isfinite(pr))
            and pr.shape == (40, 20)
            and np.allclose(pr.sum(1), 1)
        )
    return all(out.values()), str(out)


# ---------------------------------------------------------------- early stopping bookkeeping


@case
def c35_best_iteration_bookkeeping():
    """LightGBM#2295 (wrong best iter), xgboost#7052/#12643: best_iteration_ == argmin(val_loss_)+1 and default predict uses it."""
    out = {}
    for task, Est in (
        ("reg", MiterRegressor),
        ("bin", MiterClassifier),
        ("multi", MiterClassifier),
    ):
        X, y = data(n=400, task=task, seed=3)
        m = Est(
            n_estimators=400,
            learning_rate=0.3,
            early_stopping_rounds=20,
            n_jobs=NJ,
            random_state=0,
        )
        m.fit(X[:250], y[:250], eval_set=[(X[250:], y[250:])])
        vl = np.array(m.val_loss_)
        bi = m.best_iteration_
        am = int(np.argmin(vl)) + 1
        f = m.predict if task == "reg" else m.predict_proba
        same = eq(f(X[250:]), f(X[250:], num_iteration=bi))
        # recompute val loss at best from predictions
        if task == "reg":
            rec = np.mean((f(X[250:]) - y[250:]) ** 2)
        else:
            P = f(X[250:])
            rec = -np.mean(np.log(np.clip(P[np.arange(len(P)), y[250:]], 1e-300, None)))
        out[task] = dict(
            best=bi,
            argmin1=am,
            n_val=len(vl),
            default_eq_best=same,
            val_at_best=round(float(vl[bi - 1]), 6),
            recomputed=round(float(rec), 6),
        )
    ok = all(
        v["best"] == v["argmin1"]
        and v["default_eq_best"]
        and abs(v["val_at_best"] - v["recomputed"])
        < 1e-4 * max(1, abs(v["recomputed"]))
        for v in out.values()
    )
    return ok, str(out)


@case
def c36_early_stopping_rounds_zero():
    """LightGBM#6401: early_stopping_round=0 must mean 'off', not 'stop at once'."""
    X, y = data()
    m = reg(n_estimators=40, early_stopping_rounds=0).fit(
        X[:200], y[:200], eval_set=[(X[200:], y[200:])]
    )
    return m.best_iteration_ == 40 and len(
        m.val_loss_
    ) == 40, f"best_iteration_={m.best_iteration_}, len(val_loss_)={len(m.val_loss_)}"


@case
def c37_early_stopping_without_eval_set():
    """sklearn#35032-family: early_stopping_rounds set but no eval_set - what happens (silently ignored? internal split?)."""
    X, y = data()
    m = MiterRegressor(n_estimators=300, early_stopping_rounds=10, n_jobs=NJ).fit(X, y)
    return (
        None,
        f"best_iteration_={m.best_iteration_}, len(val_loss_)={len(m.val_loss_)}, n_rounds={m._model.n_rounds}",
    )


@case
def c38_num_iteration_prefix_consistency():
    """xgboost#3789 / ntree_limit family: predict(num_iteration=k) == model trained with n_estimators=k (same seed, bagging on)."""
    X, y = data()
    out = {}
    for kw in (dict(), dict(bagging_fraction=0.7, feature_fraction=0.7)):
        big = reg(n_estimators=40, **kw).fit(X, y)
        small = reg(n_estimators=15, **kw).fit(X, y)
        out[str(kw)] = maxdiff(big.predict(X, num_iteration=15), small.predict(X))
    return all(v == 0 for v in out.values()), str(out)


@case
def c39_num_iteration_zero_and_one():
    """num_iteration=0 means 'best/all' (docs?) and 1 means first tree only."""
    X, y = data()
    m = reg(n_estimators=10).fit(X, y)
    p0 = m.predict(X, num_iteration=0)
    pn = m.predict(X)
    p1 = m.predict(X, num_iteration=1)
    return eq(p0, pn) and not eq(
        p1, pn
    ), f"num_iteration=0 == default: {eq(p0, pn)}; 1 differs: {not eq(p1, pn)}"


# ---------------------------------------------------------------- persistence


@case
def c40_save_load_roundtrip():
    """xgboost#5209 (best iteration lost on save), CatBoost#2257/LightGBM#2208 (params differ after load), CatBoost#452 (wrong preds)."""
    out = {}
    for task, Est in (
        ("reg", MiterRegressor),
        ("bin", MiterClassifier),
        ("multi", MiterClassifier),
    ):
        X, y = data(n=400, task=task)
        m = Est(
            n_estimators=300,
            learning_rate=0.3,
            early_stopping_rounds=10,
            n_jobs=NJ,
            lambda_l2=2.5,
            max_bin=63,
            random_state=7,
        )
        m.fit(X[:300], y[:300], eval_set=[(X[300:], y[300:])])
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "m.json")
            m.save_model(f)
            m2 = Est.load_model(f)
        f1 = m.predict if task == "reg" else m.predict_proba
        f2 = m2.predict if task == "reg" else m2.predict_proba
        pm = {
            k: (v, m2.get_params()[k])
            for k, v in m.get_params().items()
            if m2.get_params()[k] != v
        }
        out[task] = dict(
            pred_eq=eq(f1(X), f2(X)),
            best=(m.best_iteration_, getattr(m2, "best_iteration_", None)),
            param_diffs=pm,
        )
    ok = all(v["pred_eq"] and v["best"][0] == v["best"][1] for v in out.values())
    return ok, str(out)


@case
def c41_multiple_models_loaded():
    """LightGBM#3778: creating multiple boosters from files in one process gives broken scores."""
    X, y = data()
    ms = [reg(random_state=s, bagging_fraction=0.7).fit(X, y) for s in range(3)]
    refs = [m.predict(X) for m in ms]
    with tempfile.TemporaryDirectory() as d:
        loaded = []
        for i, m in enumerate(ms):
            f = os.path.join(d, f"m{i}.json")
            m.save_model(f)
            loaded.append(MiterRegressor.load_model(f))
    preds = [m.predict(X) for m in loaded]
    return all(eq(a, b) for a, b in zip(refs, preds, strict=True)), str(
        [eq(a, b) for a, b in zip(refs, preds, strict=True)]
    )


@case
def c42_set_params_after_load():
    """xgboost#9807: load_model then set_params changes predict_proba."""
    X, y = data(task="bin")
    m = clf().fit(X, y)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.json")
        m.save_model(f)
        m2 = MiterClassifier.load_model(f)
    p = m2.predict_proba(X)
    m2.set_params(learning_rate=0.9, n_estimators=3, n_jobs=1)
    p2 = m2.predict_proba(X)
    m.set_params(learning_rate=0.9, n_estimators=3)
    return eq(p, p2) and eq(
        m.predict_proba(X), p
    ), f"after set_params same={eq(p, p2)}; original same={eq(m.predict_proba(X), p)}"


@case
def c43_pickle_copy_clone():
    """CatBoost#1793 (.copy() broken), LightGBM#2189 (pickle): pickle/deepcopy/clone of fitted and unfitted."""
    from sklearn.base import clone

    df, y = cat_frame()
    m = reg().fit(df, y)
    p = m.predict(df)
    out = {
        "pickle": eq(pickle.loads(pickle.dumps(m)).predict(df), p),
        "deepcopy": eq(copy.deepcopy(m).predict(df), p),
    }
    m.predict(df)  # populate predictor cache, then copy
    out["deepcopy_after_cache"] = eq(copy.deepcopy(m).predict(df), p)
    c = clone(m)
    out["clone_unfitted"] = not hasattr(c, "_model") or c._model is None
    out["pickle_unfitted"] = (
        pickle.loads(pickle.dumps(reg())).get_params() == reg().get_params()
    )
    out["pickled_feature_names"] = list(
        pickle.loads(pickle.dumps(m)).feature_names_in_
    ) == ["c", "x"]
    return all(out.values()), str(out)


@case
def c44_unicode_and_special_feature_names():
    """LightGBM#2979 (UTF-8 names), #6202 (JSON special chars in names): save/load and predict by DataFrame."""
    X, y = data()
    cols = ["ż ółw", 'quo"te', "back\\slash", "new\nline"]
    df = pd.DataFrame(X, columns=cols)
    m = reg().fit(df, y)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.json")
        m.save_model(f)
        m2 = MiterRegressor.load_model(f)
    names = list(m2._model.feature_names)
    try:
        p2 = m2.predict(df)
        ok = eq(p2, m.predict(df))
    except Exception as e:  # noqa: BLE001
        ok = f"{type(e).__name__}: {e}"
    return (
        ok is True and names == cols,
        f"names after load={names}, predict by df after load={ok}",
    )


@case
def c45_non_string_and_duplicate_column_names():
    """Integer / duplicate DataFrame column names (CatBoost/xgboost feature_names issues)."""
    X, y = data()
    out = {}
    df = pd.DataFrame(X, columns=[0, 1, 2, 3])
    m = reg().fit(df, y)
    out["int_names_predict"] = eq(m.predict(df), m.predict(X))
    dfd = pd.DataFrame(X, columns=["a", "a", "b", "c"])
    try:
        reg().fit(dfd, y)
        out["dup_names"] = "fit accepted duplicate names"
    except ValueError as e:
        out["dup_names"] = f"fit raised ValueError: {e}"
    return bool(out["int_names_predict"]) and out["dup_names"].startswith(
        "fit raised"
    ), str(out)


@case
def c46_feature_order_at_predict():
    """LightGBM/xgboost feature-order issues: DataFrame columns permuted at predict, numpy after DF fit."""
    X, y = data()
    df = pd.DataFrame(X, columns=list("abcd"))
    m = reg().fit(df, y)
    out = {}
    try:
        m.predict(df[list("dcba")])
        out["permuted"] = "accepted silently"
    except ValueError as e:
        out["permuted"] = f"raised: {str(e)[:60]}"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.predict(X)
        out["numpy_after_df_warns"] = len(w) > 0
    m2 = reg().fit(X, y)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m2.predict(df)
        out["df_after_numpy_warns"] = len(w) > 0
    ok = (
        out["permuted"].startswith("raised")
        and out["numpy_after_df_warns"]
        and out["df_after_numpy_warns"]
    )
    return ok, str(out)


# ---------------------------------------------------------------- determinism / threads


@case
def c47_thread_count_determinism():
    """xgboost#6711/#10324, LightGBM#6731: same seed, different n_jobs -> identical model."""
    out = {}
    df, y = cat_frame(n=600)
    X, yb = data(n=600, task="bin")
    for name, (Est, XX, yy, kw) in {
        "reg_cat": (MiterRegressor, df, y, dict()),
        "bin_bag": (
            MiterClassifier,
            X,
            yb,
            dict(bagging_fraction=0.7, feature_fraction=0.7),
        ),
        "bin_leafwise": (MiterClassifier, X, yb, dict(grow_policy="leafwise")),
        "multi_shared": (
            MiterClassifier,
            *data(n=600, task="multi"),
            dict(multiclass_trees="shared"),
        ),
    }.items():
        preds = []
        for nj in (1, 3, 1):
            m = Est(
                n_estimators=30,
                n_jobs=nj,
                early_stopping_rounds=None,
                random_state=0,
                **kw,
            ).fit(XX, yy)
            preds.append(
                m.predict(XX) if Est is MiterRegressor else m.predict_proba(XX)
            )
        out[name] = (eq(preds[0], preds[1]), eq(preds[0], preds[2]))
    return all(a and b for a, b in out.values()), f"(nj1==nj3, rerun) {out}"


@case
def c48_concurrent_predict():
    """LightGBM#3751: predict from many threads at once (shared predictor cache)."""
    X, y = data(n=500)
    m = reg(n_estimators=50).fit(X, y)
    ref = {k: m.predict(X, num_iteration=k) for k in (5, 10, 0)}
    m2 = pickle.loads(pickle.dumps(m))  # empty cache
    errs = []
    results = []

    def work(i):
        try:
            k = (5, 10, 0)[i % 3]
            results.append(eq(m2.predict(X, num_iteration=k), ref[k]))
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    ts = [threading.Thread(target=work, args=(i,)) for i in range(24)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return not errs and all(
        results
    ), f"{sum(results)}/{len(results)} equal, errors={errs[:2]}"


@case
def c49_random_state_large():
    """xgboost#5637 (seed > 2^31 fails): random_state 2^32+1, 2^63-1; and seeds differing by 2^32 must not collide."""
    X, y = data()
    out = {}
    for s in (2**31, 2**32 + 1, 2**63 - 1):
        try:
            reg(random_state=s, bagging_fraction=0.7).fit(X, y)
            out[s] = "ok"
        except Exception as e:  # noqa: BLE001
            out[s] = f"{type(e).__name__}"
    a = reg(random_state=1, bagging_fraction=0.7).fit(X, y).predict(X)
    b = reg(random_state=2**32 + 1, bagging_fraction=0.7).fit(X, y).predict(X)
    out["1 vs 2^32+1 collide"] = eq(a, b)
    return all(v == "ok" for k, v in out.items() if isinstance(k, int)) and not out[
        "1 vs 2^32+1 collide"
    ], str(out)


# ---------------------------------------------------------------- weights


@case
def c50_unit_weights_equal_none():
    """sklearn#16298 family: sample_weight=ones must equal no weights, per path."""
    out = {}
    df, yc = cat_frame()
    X, yb = data(task="bin")
    Xm, ym = data(task="multi")
    for name, (Est, XX, yy, kw) in {
        "reg_cat": (MiterRegressor, df, yc, {}),
        "bin_leafwise": (MiterClassifier, X, yb, dict(grow_policy="leafwise")),
        "bin_honest": (MiterClassifier, X, yb, {}),
        "multi_shared": (MiterClassifier, Xm, ym, dict(multiclass_trees="shared")),
        "reg_bag": (MiterRegressor, *data(), dict(bagging_fraction=0.7)),
    }.items():
        a = Est(n_estimators=20, n_jobs=NJ, early_stopping_rounds=None, **kw).fit(
            XX, yy
        )
        b = Est(n_estimators=20, n_jobs=NJ, early_stopping_rounds=None, **kw).fit(
            XX, yy, sample_weight=np.ones(len(yy))
        )
        f = (
            (lambda m, Z=XX: m.predict(Z))
            if Est is MiterRegressor
            else (lambda m, Z=XX: m.predict_proba(Z))
        )
        out[name] = eq(f(a), f(b))
    return all(out.values()), str(out)


@case
def c51_weights_used_everywhere():
    """LightGBM#5027 (weights ignored with custom objective), #4174: weights must change the model on each path."""
    out = {}
    X, yb = data(task="bin")
    Xm, ym = data(task="multi")
    df, yc = cat_frame()
    r = rng(19)
    for name, (Est, XX, yy, kw) in {
        "reg_cat_ctr": (MiterRegressor, df, yc, dict(ctr_min_cardinality=2)),
        "bin_leafwise": (MiterClassifier, X, yb, dict(grow_policy="leafwise")),
        "bin_oblique": (MiterClassifier, X, yb, dict(k_proj=2)),
        "multi_per_class": (
            MiterClassifier,
            Xm,
            ym,
            dict(multiclass_trees="per_class"),
        ),
        "multi_shared": (MiterClassifier, Xm, ym, dict(multiclass_trees="shared")),
    }.items():
        w = r.uniform(0.1, 3, len(yy))
        a = Est(n_estimators=20, n_jobs=NJ, early_stopping_rounds=None, **kw).fit(
            XX, yy
        )
        b = Est(n_estimators=20, n_jobs=NJ, early_stopping_rounds=None, **kw).fit(
            XX, yy, sample_weight=w
        )
        f = (
            (lambda m, Z=XX: m.predict(Z))
            if Est is MiterRegressor
            else (lambda m, Z=XX: m.predict_proba(Z))
        )
        out[name] = not eq(f(a), f(b))
    return all(out.values()), f"weights change model: {out}"


@case
def c52_integer_weights_vs_duplication():
    """sklearn#16298: weight 2 vs duplicating the row (approximate: binning/quantiles may differ)."""
    X, y = data(n=200)
    w = np.ones(200)
    w[:50] = 2
    a = reg(min_data_in_leaf=1, honest_min_depth="off").fit(X, y, sample_weight=w)
    Xd = np.r_[X, X[:50]]
    yd = np.r_[y, y[:50]]
    b = reg(min_data_in_leaf=1, honest_min_depth="off").fit(Xd, yd)
    d = maxdiff(a.predict(X), b.predict(X))
    return (
        None,
        f"max |pred(weight2) - pred(duplicated)| = {d:.4g} (bins built unweighted? differ if >0)",
    )


@case
def c53_eval_set_weights():
    """xgboost#4913: eval_set sample weights (silently dropped/mismatched?)."""
    import inspect

    sig = inspect.signature(MiterRegressor.fit)
    return (
        None,
        f"fit params: {list(sig.parameters)} (no eval_sample_weight: weighted training, unweighted early stopping)",
    )


@case
def c54_weight_zero_equals_removal_categorical():
    """CHANGELOG claims weight 0 == removing the row; check with categorical + CTR + eval_set."""
    df, y = cat_frame(n=400)
    w = np.ones(400)
    w[::5] = 0
    kw = dict(ctr_min_cardinality=2)
    a = reg(**kw).fit(df, y, sample_weight=w, eval_set=[(df.iloc[:50], y[:50])])
    b = reg(**kw).fit(df[w > 0], y[w > 0], eval_set=[(df.iloc[:50], y[:50])])
    return eq(
        a.predict(df), b.predict(df)
    ), f"maxdiff {maxdiff(a.predict(df), b.predict(df)):.3g}"


# ---------------------------------------------------------------- tiny / degenerate data


@case
def c55_tiny_datasets():
    """xgboost#4120 (empty datasets), very small n."""
    out = {}
    for n in (1, 2, 3, 5):
        X = np.arange(n * 2, dtype=float).reshape(n, 2)
        y = np.arange(n, dtype=float)
        try:
            p = reg().fit(X, y).predict(X)
            out[f"reg n={n}"] = f"ok {np.round(p, 3)}"
        except Exception as e:  # noqa: BLE001
            out[f"reg n={n}"] = f"{type(e).__name__}: {str(e)[:60]}"
    for n in (2, 3):
        X = np.arange(n * 2, dtype=float).reshape(n, 2)
        y = np.arange(n) % 2
        try:
            p = clf().fit(X, y).predict_proba(X)
            out[f"clf n={n}"] = f"ok {np.round(p[:, 1], 3)}"
        except Exception as e:  # noqa: BLE001
            out[f"clf n={n}"] = f"{type(e).__name__}: {str(e)[:60]}"
    try:
        reg().fit(np.zeros((0, 2)), np.zeros(0))
        out["n=0"] = "fit OK?!"
    except ValueError:
        out["n=0"] = "ValueError"
    ok = all(v.startswith("ok") or v == "ValueError" for v in out.values())
    return ok, str(out)


@case
def c56_constant_target_and_features():
    """Constant target -> constant prediction; all-constant features -> no splits; importances not NaN (xgboost#6639)."""
    X, y = data()
    m = reg().fit(X, np.full(len(X), 3.25))
    p = m.predict(X)
    mc = reg().fit(np.ones((100, 3)), np.arange(100.0))
    pc = mc.predict(np.ones((2, 3)))
    imp = mc.feature_importances_
    impg = mc.feature_importances_gain_
    ok = (
        np.allclose(p, 3.25)
        and np.allclose(pc, 49.5)
        and np.all(np.isfinite(imp))
        and np.all(np.isfinite(impg))
    )
    return (
        bool(ok),
        f"const-target pred range [{p.min()}, {p.max()}], const-X pred {pc}, imp {imp}, gain {impg}",
    )


@case
def c57_predict_single_row_and_1d():
    """Single-row predict; 1-D input error message."""
    X, y = data()
    m = reg().fit(X, y)
    p1 = m.predict(X[:1])
    try:
        m.predict(X[0])
        oned = "accepted"
    except ValueError:
        oned = "ValueError"
    return p1.shape == (1,) and oned == "ValueError", f"shape {p1.shape}, 1-D: {oned}"


@case
def c58_wrong_n_features_at_predict():
    """LightGBM#2396 (predicts even with missing features)."""
    X, y = data()
    m = reg().fit(X, y)
    try:
        m.predict(X[:, :3])
        return False, "accepted 3 features for a 4-feature model"
    except ValueError as e:
        return True, str(e)[:80]


@case
def c59_time_limit_tiny():
    """time_limit very small: model valid (at least one tree or a clear state)."""
    X, y = data(n=2000)
    m = reg(n_estimators=5000, time_limit=1e-6).fit(X, y)
    p = m.predict(X)
    return bool(
        np.all(np.isfinite(p))
    ), f"n_rounds={m._model.n_rounds}, best={m.best_iteration_}"


@case
def c60_duplicate_rows_conflicting_labels():
    """Same X with conflicting labels (only duplicates): prediction = weighted mean, no crash."""
    X = np.zeros((10, 2))
    y = np.r_[np.zeros(5), np.ones(5)]
    w = np.r_[np.ones(5), 3 * np.ones(5)]
    m = clf(n_estimators=200, learning_rate=0.3).fit(X, y.astype(int), sample_weight=w)
    p = m.predict_proba(X[:1])[0, 1]
    return abs(
        p - 0.75
    ) < 0.02, f"p={p:.4f} (expect ~0.75 = weighted mean; lambda_l2 shrinks a bit)"


@case
def c61_eval_set_dataframe_mismatch():
    """eval_set with different column order / numpy when fit on DataFrame."""
    X, y = data()
    df = pd.DataFrame(X, columns=list("abcd"))
    out = {}
    try:
        reg(early_stopping_rounds=5, n_estimators=50).fit(
            df, y, eval_set=[(df[list("dcba")], y)]
        )
        out["permuted_eval_df"] = "accepted silently"
    except ValueError as e:
        out["permuted_eval_df"] = f"raised {str(e)[:50]}"
    return out["permuted_eval_df"].startswith("raised"), str(out)


@case
def c62_inf_target_and_huge_labels():
    """Inf / NaN regression target rejected (CHANGELOG says so)."""
    X, y = data()
    out = {}
    for v in (np.inf, np.nan, 1e39):
        yy = y.copy()
        yy[3] = v
        try:
            reg().fit(X, yy)
            out[str(v)] = "accepted"
        except ValueError:
            out[str(v)] = "ValueError"
    return all(v == "ValueError" for v in out.values()), str(out)


# ---------------------------------------------------------------- more degenerate settings


@case
def c63_categorical_all_nan_or_single_category():
    """sklearn#35327 (all-missing categorical), CatBoost#302 (feature is empty)."""
    r = rng(20)
    n = 200
    out = {}
    for name, col in {
        "all_nan": pd.Categorical([None] * n, categories=["a", "b"]),
        "single": pd.Categorical(["a"] * n),
        "single_plus_nan": pd.Categorical(np.where(r.random(n) < 0.5, "a", None)),
    }.items():
        df = pd.DataFrame({"c": col, "x": r.normal(size=n)})
        y = df["x"].to_numpy() + (pd.isna(df["c"]).to_numpy() * 2.0)
        try:
            m = reg().fit(df, y)
            p = m.predict(df)
            t = pd.DataFrame(
                {"c": pd.Categorical(["a", "zz", None]), "x": [0.0, 0.0, 0.0]}
            )
            pt = m.predict(t)
            out[name] = (
                "ok",
                bool(np.all(np.isfinite(p)) and np.all(np.isfinite(pt))),
                np.round(pt, 3).tolist(),
            )
        except Exception as e:  # noqa: BLE001
            out[name] = (f"{type(e).__name__}: {str(e)[:80]}", False, None)
    return all(v[1] for v in out.values()), str(out)


@case
def c64_lambda_zero_pure_leaves():
    """xgboost/LightGBM: lambda_l2=0 and min_sum_hessian 0 on separable data -> huge/inf leaf values."""
    r = rng(21)
    X = r.normal(size=(300, 3))
    y = (X[:, 0] > 0).astype(int)
    out = {}
    for gp in ("symmetric", "leafwise"):
        try:
            m = clf(
                lambda_l2=0.0,
                min_sum_hessian_in_leaf=0.0,
                n_estimators=100,
                learning_rate=1.0,
                grow_policy=gp,
            ).fit(X, y)
            pr = m.predict_proba(X)
            raw = m._predict_raw(X)
            out[gp] = (
                bool(np.all(np.isfinite(pr)) and np.all(np.isfinite(raw))),
                float(np.max(np.abs(raw))),
            )
        except Exception as e:  # noqa: BLE001
            out[gp] = (f"{type(e).__name__}: {e}", None)
    return all(v[0] is True for v in out.values()), str(out)


@case
def c65_extreme_weight_ratio():
    """Weights spanning 1e-12..1e12: finite model."""
    X, y = data(task="bin")
    w = np.where(np.arange(len(y)) % 2 == 0, 1e-12, 1e12)
    m = clf().fit(X, y, sample_weight=w)
    pr = m.predict_proba(X)
    mr = reg().fit(*data(), sample_weight=w)
    return bool(
        np.all(np.isfinite(pr)) and np.all(np.isfinite(mr.predict(X)))
    ), f"p range [{pr.min():.3g}, {pr.max():.3g}]"


@case
def c66_negative_zero():
    """-0.0 vs 0.0 at a split boundary must predict the same."""
    r = rng(22)
    x = r.integers(-3, 4, 400).astype(float)
    X = np.c_[x, r.normal(size=400)]
    y = (x > 0).astype(float) + (x >= 0) * 0.5
    m = reg(n_estimators=50).fit(X, y)
    T = np.array([[0.0, 0.0], [-0.0, 0.0]])
    p = m.predict(T)
    return bool(p[0] == p[1]), f"p(+0)={p[0]}, p(-0)={p[1]}"


@case
def c67_fractions_that_select_nothing():
    """feature_fraction / bagging_fraction so small that 0 features/rows would be drawn."""
    X, y = data(n=50)
    out = {}
    for kw in (
        dict(feature_fraction=0.01),
        dict(bagging_fraction=0.001),
        dict(feature_fraction=0.01, grow_policy="leafwise"),
        dict(bagging_fraction=0.001, grow_policy="leafwise"),
    ):
        try:
            p = reg(**kw).fit(X, y).predict(X)
            out[str(kw)] = bool(np.all(np.isfinite(p))) and float(np.std(p)) > 0
        except Exception as e:  # noqa: BLE001
            out[str(kw)] = f"{type(e).__name__}: {e}"
    return all(
        v is True for v in out.values()
    ), f"finite and model learned something: {out}"


@case
def c68_min_data_in_leaf_above_n():
    """min_data_in_leaf larger than n: no split, constant prediction = mean (no crash)."""
    X, y = data(n=50)
    out = {}
    for gp in ("symmetric", "leafwise"):
        p = reg(min_data_in_leaf=1000, grow_policy=gp).fit(X, y).predict(X)
        out[gp] = (float(np.ptp(p)), round(float(p[0]), 5), round(float(np.mean(y)), 5))
    return all(v[0] == 0 for v in out.values()), str(out)


@case
def c69_max_bin_extremes():
    """max_bin 2 and huge values: validated or working."""
    X, y = data()
    out = {}
    for mb in (1, 2, 3, 256, 1024, 70000):
        try:
            p = reg(max_bin=mb).fit(X, y).predict(X)
            out[mb] = f"ok mae={np.mean(np.abs(p - y)):.3f}"
        except Exception as e:  # noqa: BLE001
            out[mb] = f"{type(e).__name__}: {str(e)[:60]}"
    return None, str(out)


@case
def c70_time_limit_with_early_stopping():
    """Stopped by time_limit while early stopping on: best_iteration_ <= trees built, predict consistent."""
    X, y = data(n=3000)
    m = reg(n_estimators=100000, early_stopping_rounds=1000, time_limit=0.3).fit(
        X[:2000], y[:2000], eval_set=[(X[2000:], y[2000:])]
    )
    vl = np.array(m.val_loss_)
    ok = (
        m.best_iteration_ == int(np.argmin(vl)) + 1
        and m.best_iteration_ <= m._model.n_rounds
    )
    return (
        bool(ok),
        f"rounds={m._model.n_rounds}, best={m.best_iteration_}, argmin+1={int(np.argmin(vl)) + 1}",
    )


@case
def c71_series_index_alignment():
    """pandas: y as Series with an index not aligned to X (sklearn convention: positional)."""
    X, y = data()
    df = pd.DataFrame(X, columns=list("abcd"), index=np.arange(len(X))[::-1])
    ys = pd.Series(y, index=np.arange(len(y)))
    a = reg().fit(df, ys).predict(df)
    b = reg().fit(X, y).predict(X)
    return eq(a, b), "positional (same as numpy)" if eq(
        a, b
    ) else "differs from positional"


@case
def c72_n_jobs_values():
    """n_jobs 0, -2, 1000: accepted or clean error, same model."""
    X, y = data()
    ref = reg(n_jobs=1).fit(X, y).predict(X)
    out = {}
    for nj in (0, -2, 1000):
        try:
            out[nj] = eq(reg(n_jobs=nj).fit(X, y).predict(X), ref)
        except Exception as e:  # noqa: BLE001
            out[nj] = f"{type(e).__name__}: {str(e)[:60]}"
    return None, str(out)


def main(argv):
    sel = argv[1:]
    for fn in CASES:
        if sel and not any(s in fn.__name__ for s in sel):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ok, msg = fn()
            tag = {True: "PASS", False: "FAIL", None: "INFO"}[
                ok if ok in (True, False, None) else bool(ok)
            ]
        except Exception as e:  # noqa: BLE001
            tag, msg = (
                "ERROR",
                f"{type(e).__name__}: {e}\n" + traceback.format_exc(limit=3),
            )
        print(f"[{tag}] {fn.__name__}: {msg}", flush=True)


if __name__ == "__main__":
    main(sys.argv)
