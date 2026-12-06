"""Metamorphic relations of the 2026-12-05 audit (notes/audit_2026-12-05/META.md) on tiny seeded data.

Each relation fits miter twice on transformed inputs and returns the largest difference of the
predictions (None when it does not apply to the task or data). tests/python/test_metamorphic.py
asserts the relations that hold exactly; ``python _metamorphic.py [n_seeds] [rel1,rel2]`` prints
every relation, exact or not.
"""

from __future__ import annotations

import sys

import miter
import numpy as np
import pandas as pd

TASKS = ["bin", "mc3", "mc5", "reg"]
CONFIGS = {"default": {}, "axis": {"m_mult": 0}}
BASE = dict(n_estimators=40, early_stopping_rounds=None, n_jobs=2)


def make_data(task, seed, n=None, kind="num"):
    """kind: num (numeric), nan (numeric with ~15% NaN), cat (pandas with 2 categorical cols)."""
    rng = np.random.default_rng(seed)
    n = n or int(rng.integers(60, 160))
    p = int(rng.integers(3, 6))
    X = rng.normal(size=(n, p))
    lin = X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] * X[:, 0]
    if kind == "nan":
        X[rng.random(X.shape) < 0.15] = np.nan
    cats = None
    if kind == "cat":
        c1 = rng.integers(0, 3, n)  # 3 categories (one-hot path)
        c2 = rng.integers(0, 7, n)  # 7 categories (CTR path, >4)
        lin = lin + np.array([0.0, 1.0, -1.0])[c1] + 0.3 * (c2 - 3)
        cats = (c1, c2)
    noise = rng.normal(scale=0.5, size=n)
    if task == "bin":
        y = (lin + noise > 0).astype(int)
    elif task == "reg":
        y = lin + noise
    else:
        k = 3 if task == "mc3" else 5
        y = np.digitize(
            lin + noise, np.quantile(lin + noise, np.linspace(0, 1, k + 1)[1:-1])
        )
    if kind == "cat":
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
        df["c1"] = pd.Categorical([f"a{v}" for v in cats[0]])
        df["c2"] = pd.Categorical([f"b{v}" for v in cats[1]])
        return df, y
    return X, y


def est(task, **kw):
    params = {**BASE, **kw}
    return (
        miter.MiterRegressor(**params)
        if task == "reg"
        else miter.MiterClassifier(**params)
    )


def out(m, X, task):
    return m.predict(X) if task == "reg" else m.predict_proba(X)


def fitpred(task, X, y, Xpred=None, sample_weight=None, **kw):
    m = est(task, **kw)
    m.fit(X, y, sample_weight=sample_weight)
    return out(m, X if Xpred is None else Xpred, task), m


def mad(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)))


def take_rows(X, idx):
    return X.iloc[idx].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X[idx]


def unperm(P, perm):
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    return P[inv]


def rel_same_seed(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, y, **cfg)
    return mad(a, b)


def rel_threads(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, n_jobs=1, **cfg)
    d = 0.0
    for t in (4, 8):
        b, _ = fitpred(task, X, y, n_jobs=t, **cfg)
        d = max(d, mad(a, b))
    return d


def rel_row_perm(task, X, y, cfg, rng, **extra):
    perm = rng.permutation(len(y))
    a, _ = fitpred(task, X, y, **cfg, **extra)
    Xp = take_rows(X, perm)
    b, m = fitpred(task, Xp, y[perm], Xpred=X, **cfg, **extra)
    return mad(a, b)


def rel_row_perm_bag(task, X, y, cfg, rng):
    return rel_row_perm(
        task,
        X,
        y,
        cfg,
        rng,
        bagging_fraction=0.7,
        multiclass_trees="per_class" if task.startswith("mc") else "auto",
    )


def rel_col_perm(task, X, y, cfg, rng):
    p = X.shape[1]
    perm = rng.permutation(p)
    a, _ = fitpred(task, X, y, **cfg)
    if isinstance(X, pd.DataFrame):
        Xp = X.iloc[:, perm]
        b, _ = fitpred(task, Xp, y, **cfg)
    else:
        b, _ = fitpred(task, X[:, perm], y, **cfg)
    return mad(a, b)


def _add_col(X, col, pos):
    if isinstance(X, pd.DataFrame):
        X2 = X.copy()
        X2.insert(pos, "extra", col)
        return X2
    return np.insert(X, pos, col, axis=1)


def rel_const_col(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, **cfg)
    X2 = _add_col(X, np.full(len(y), 3.25), X.shape[1])
    b, _ = fitpred(task, X2, y, **cfg)
    return mad(a, b)


def rel_const_col_first(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, **cfg)
    X2 = _add_col(X, np.full(len(y), 3.25), 0)
    b, _ = fitpred(task, X2, y, **cfg)
    return mad(a, b)


def rel_nan_col(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, **cfg)
    X2 = _add_col(X, np.full(len(y), np.nan), X.shape[1])
    b, _ = fitpred(task, X2, y, **cfg)
    return mad(a, b)


def rel_dup_feature(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, **cfg)
    col = X.iloc[:, 0].to_numpy() if isinstance(X, pd.DataFrame) else X[:, 0]
    X2 = _add_col(X, col, X.shape[1])
    b, _ = fitpred(task, X2, y, **cfg)
    return mad(a, b)


def rel_dup_row_vs_w2(task, X, y, cfg, rng):
    i = int(rng.integers(len(y)))
    Xd = (
        pd.concat([X, X.iloc[[i]]], ignore_index=True)
        if isinstance(X, pd.DataFrame)
        else np.vstack([X, X[i : i + 1]])
    )
    yd = np.concatenate([y, y[i : i + 1]])
    a, _ = fitpred(task, Xd, yd, Xpred=X, **cfg)
    w = np.ones(len(y))
    w[i] = 2.0
    b, _ = fitpred(task, X, y, sample_weight=w, **cfg)
    return mad(a, b)


def rel_weight_ones(task, X, y, cfg, rng):
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, y, sample_weight=np.ones(len(y)), **cfg)
    return mad(a, b)


def rel_weight_scale(task, X, y, cfg, rng, c=4.0):
    w = rng.uniform(0.5, 2.0, len(y))
    a, _ = fitpred(task, X, y, sample_weight=w, **cfg)
    b, _ = fitpred(task, X, y, sample_weight=c * w, **cfg)
    return mad(a, b)


def rel_weight_scale_compensated(task, X, y, cfg, rng, c=4.0):
    """Scaling weights by c AND lambda_l2, min_sum_hessian by c: the regularised objective is
    exactly c times the original, so the model should be the same (power-of-2 c: bitwise?)."""
    w = rng.uniform(0.5, 2.0, len(y))
    a, _ = fitpred(task, X, y, sample_weight=w, **cfg)
    lam = 3.0
    b, _ = fitpred(
        task,
        X,
        y,
        sample_weight=c * w,
        lambda_l2=c * lam,
        min_sum_hessian_in_leaf=c * 1e-3,
        cat_l2=c * 10.0,
        **cfg,
    )
    return mad(a, b)


def rel_relabel(task, X, y, cfg, rng):
    if task == "reg":
        return None
    K = len(np.unique(y))
    perm = rng.permutation(K)
    while K > 1 and np.all(perm == np.arange(K)):
        perm = rng.permutation(K)
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, perm[y], **cfg)  # new class perm[k] = old class k
    return mad(a, b[:, perm])


def rel_str_labels(task, X, y, cfg, rng):
    if task == "reg":
        return None
    a, _ = fitpred(task, X, y, **cfg)
    ys = np.array([f"c{v}" for v in y])  # same sort order for <= 10 classes
    b, _ = fitpred(task, X, ys, **cfg)
    return mad(a, b)


def rel_y_shift(task, X, y, cfg, rng):
    if task != "reg":
        return None
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, y + 1000.0, **cfg)
    return mad(a + 1000.0, b)


def rel_y_shift_small(task, X, y, cfg, rng):
    if task != "reg":
        return None
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, y + 0.5, **cfg)
    return mad(a + 0.5, b)


def rel_y_scale2(task, X, y, cfg, rng):
    """y*2 with lambda_l2*... no: L2 leaf = -G/(H+lam); G scales by 2, H not: leaf scales by 2 exactly,
    gains by 4. Expect bitwise pred*2 (power of two)."""
    if task != "reg":
        return None
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, 2.0 * y, **cfg)
    return mad(2.0 * a, b)


def rel_y_scale3(task, X, y, cfg, rng):
    if task != "reg":
        return None
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, X, 3.0 * y, **cfg)
    return mad(3.0 * a, b) / 3.0


def _mono(X, f, col=0):
    if isinstance(X, pd.DataFrame):
        X2 = X.copy()
        X2.iloc[:, col] = f(X2.iloc[:, col].to_numpy())
        return X2
    X2 = X.copy()
    X2[:, col] = f(X2[:, col])
    return X2


def _rel_mono(task, X, y, cfg, f):
    a, _ = fitpred(task, X, y, **cfg)
    b, _ = fitpred(task, _mono(X, f), y, **cfg)  # train-row predictions on each own X
    return mad(a, b)


def rel_mono_affine(task, X, y, cfg, rng):
    return _rel_mono(task, X, y, cfg, lambda v: 3.0 * v + 7.0)


def rel_mono_cube(task, X, y, cfg, rng):
    return _rel_mono(task, X, y, cfg, lambda v: v**3)


def rel_mono_exp(task, X, y, cfg, rng):
    return _rel_mono(task, X, y, cfg, lambda v: np.exp(3.0 * v))


def rel_mono_rank(task, X, y, cfg, rng):
    """Replace col 0 by its rank (keeps NaN): pure order information."""

    def f(v):
        r = pd.Series(v).rank(method="dense").to_numpy()
        return r

    return _rel_mono(task, X, y, cfg, f)


def rel_dtype(task, X, y, cfg, rng):
    """Train on float32-representable data given as float64; predict float64 vs float32 vs pandas."""
    if isinstance(X, pd.DataFrame):
        return None
    X32 = X.astype(np.float32)
    X64 = X32.astype(np.float64)
    m = est(task, **cfg).fit(X64, y)
    a = out(m, X64, task)
    d = mad(a, out(m, X32, task))
    d = max(d, mad(a, out(m, pd.DataFrame(X64), task)))
    d = max(d, mad(a, out(m, pd.DataFrame(X32), task)))
    d = max(d, mad(a, out(m, np.asfortranarray(X64), task)))
    d = max(d, mad(a, out(m, X64.tolist(), task)))
    return d


def rel_fit_df_vs_np(task, X, y, cfg, rng):
    if isinstance(X, pd.DataFrame):
        return None
    a, _ = fitpred(task, X, y, **cfg)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    b, _ = fitpred(task, df, y, **cfg)
    c, _ = fitpred(task, X.astype(np.float32), y, Xpred=X.astype(np.float32), **cfg)
    return mad(a, b)


def rel_fit_f32_vs_f64(task, X, y, cfg, rng):
    if isinstance(X, pd.DataFrame):
        return None
    X64 = X.astype(np.float32).astype(np.float64)
    a, _ = fitpred(task, X64, y, **cfg)
    b, _ = fitpred(task, X64.astype(np.float32), y, Xpred=X64, **cfg)
    return mad(a, b)


def rel_rowwise(task, X, y, cfg, rng):
    m = est(task, **cfg).fit(X, y)
    a = out(m, X, task)
    rows = [out(m, take_rows(X, [i]), task) for i in range(len(y))]
    b = np.concatenate([np.atleast_1d(r) if task == "reg" else r for r in rows])
    return mad(a, b)


RELATIONS = {
    "same_seed": rel_same_seed,
    "threads_1_4_8": rel_threads,
    "row_perm": rel_row_perm,
    "row_perm_bagging": rel_row_perm_bag,
    "col_perm": rel_col_perm,
    "const_col_last": rel_const_col,
    "const_col_first": rel_const_col_first,
    "nan_col": rel_nan_col,
    "dup_feature": rel_dup_feature,
    "dup_row_vs_w2": rel_dup_row_vs_w2,
    "weights_ones": rel_weight_ones,
    "weight_scale_x4": rel_weight_scale,
    "weight_scale_x4_comp": rel_weight_scale_compensated,
    "relabel_perm": rel_relabel,
    "str_labels": rel_str_labels,
    "y_shift_1000": rel_y_shift,
    "y_shift_0.5": rel_y_shift_small,
    "y_scale_2": rel_y_scale2,
    "y_scale_3": rel_y_scale3,
    "mono_affine": rel_mono_affine,
    "mono_cube": rel_mono_cube,
    "mono_exp3": rel_mono_exp,
    "mono_rank": rel_mono_rank,
    "predict_dtype_layout": rel_dtype,
    "fit_df_vs_np": rel_fit_df_vs_np,
    "fit_f32_vs_f64": rel_fit_f32_vs_f64,
    "rowwise_vs_batch": rel_rowwise,
}


def main(n_seeds: int, only: list[str] | None) -> None:
    kinds = ["num", "nan", "cat"]
    print(
        f"{'relation':24s} {'task':4s} {'cfg':7s} {'kind':4s} {'n':>2s} {'exact':>5s} {'maxdiff':>10s}"
    )
    for rname, fn in RELATIONS.items():
        if only and rname not in only:
            continue
        for task in TASKS:
            for cname, cfg in CONFIGS.items():
                for kind in kinds:
                    diffs = []
                    for s in range(n_seeds):
                        X, y = make_data(task, 1000 * s + 17, kind=kind)
                        rng = np.random.default_rng(s + 99)
                        try:
                            d = fn(task, X, y, cfg, rng)
                        except Exception as e:  # noqa: BLE001
                            print(
                                f"{rname:24s} {task:4s} {cname:7s} {kind:4s} EXC {type(e).__name__}: {str(e)[:120]}"
                            )
                            d = None
                            break
                        if d is None:
                            break
                        diffs.append(d)
                    if diffs:
                        ex = sum(d == 0.0 for d in diffs)
                        print(
                            f"{rname:24s} {task:4s} {cname:7s} {kind:4s} {len(diffs):2d} {ex:5d} {max(diffs):10.3g}",
                            flush=True,
                        )


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")
    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 4,
        sys.argv[2].split(",") if len(sys.argv) > 2 else None,
    )
