"""miter's symmetric trees against the pure-numpy reference in _oracle_ref.py (2026-12-05 audit).

Each case fits the core booster and the reference on the same data and checks, tree by tree:
quantizer codes and bin edges, init score, every level's split (feature, threshold, NaN side,
oblique weights), leaf values, training scores and test predictions. Marked slow; deselect with
``-m "not slow"``.
"""

from __future__ import annotations

import json

import _oracle_ref as R
import miter
import numpy as np
import pytest

C = miter.booster._core

pytestmark = pytest.mark.slow

OBJ = {
    "reg": C.Objective.Regression,
    "bin": C.Objective.Binary,
    "mc": C.Objective.Multiclass,
}

BASE = dict(
    n_estimators=20,
    learning_rate=0.3,
    max_depth=4,
    lambda_l2=3.0,
    min_data_in_leaf=1,
    min_sum_hessian_in_leaf=1e-3,
    min_gain_to_split=0.0,
    random_state=0,
    max_bin=255,
)


def core_params(P):
    p = C.Params()
    p.grow_policy = C.GrowPolicy.Symmetric
    p.n_estimators = P["n_estimators"]
    p.learning_rate = P["learning_rate"]
    p.max_depth = P["max_depth"]
    p.lambda_l2 = P["lambda_l2"]
    p.min_data_in_leaf = P["min_data_in_leaf"]
    p.min_sum_hessian_in_leaf = P["min_sum_hessian_in_leaf"]
    p.min_gain_to_split = P["min_gain_to_split"]
    p.max_bin = P.get("max_bin", 255)
    p.m_mult = P.get("m_mult", 0)
    p.k_proj = P.get("k_proj", 0)
    p.max_ctr_complexity = 0
    p.efb = P.get("efb", False)
    p.early_stopping_rounds = 0
    p.oblique_sample_rows = 0
    p.bagging_fraction = 1.0
    p.feature_fraction = 1.0
    p.honest_min_depth = P.get("honest", -1)
    p.n_jobs = P.get("n_jobs", 1)
    p.random_state = P["random_state"]
    p.multiclass_trees = {
        None: C.MulticlassTrees.Auto,
        True: C.MulticlassTrees.Shared,
        False: C.MulticlassTrees.PerClass,
    }[P.get("shared")]
    return p


def _level_differs(a, b):
    if (
        a is None
        or b is None
        or a.get("kind") != b["kind"]
        or a["nan_go_left"] != b["nan_go_left"]
    ):
        return True
    if b["kind"] == "axis":
        return a["feature"] != b["feature"] or a["threshold_u16"] != b["threshold_u16"]
    return (
        list(a["features"]) != list(b["features"])
        or list(a["weights"]) != list(b["weights"])
        or a["threshold"] != b["threshold_i32"]
    )


def compare(X, y, obj, P, w=None, Xte=None):
    """Return a list of differences between miter and the reference (empty = identical)."""
    ds = C.fit_numeric_f64(np.ascontiguousarray(X), P.get("max_bin", 255))
    r = C.fit_booster(ds, OBJ[obj], y.astype(np.float64), w, params=core_params(P))
    M = R.fit(X, y, obj, P, w, shared=P.get("shared"))
    D = M["D"]
    msgs = []
    if not np.array_equal(ds.unsigned_codes().astype(np.int64), D.codes):
        msgs.append(f"codes differ in {np.sum(ds.unsigned_codes() != D.codes)} cells")
    for f in range(D.p):
        if not np.array_equal(np.asarray(ds.bin_edges(f), dtype=np.int64), D.edges[f]):
            msgs.append(f"edges differ on f{f}")
    j = json.loads(C.model_to_json(r.model))
    base = j["init_scores"] if obj == "mc" else j["init_score"]
    if not np.allclose(base, M["base"], rtol=0, atol=1e-15):
        msgs.append(f"init differs: {base} vs {M['base']}")
    if len(j["trees"]) != len(M["trees"]):
        msgs.append(f"tree count: miter {len(j['trees'])}, reference {len(M['trees'])}")
    for ti, (tm, tr) in enumerate(zip(j["trees"], M["trees"], strict=False)):
        lm, lr = tm["levels"], tr["levels"]
        for d in range(max(len(lm), len(lr))):
            a = lm[d] if d < len(lm) else None
            b = lr[d] if d < len(lr) else None
            if _level_differs(a, b):
                msgs.append(f"tree {ti} level {d}: miter {a} vs reference {b}")
                return msgs
        lvm = np.asarray(tm["leaf_values"], dtype=float)
        lvr = np.asarray(tr["leaf_values"], dtype=float)
        if lvm.shape != lvr.shape or (lvm.size and np.max(np.abs(lvm - lvr)) > 1e-9):
            msgs.append(f"tree {ti}: leaf values differ")
            return msgs
    train = np.asarray(M["train"])
    dtrain = float(
        np.max(np.abs(np.asarray(r.final_train_scores()).reshape(train.shape) - train))
    )
    if not dtrain < 1e-9:
        msgs.append(f"train scores differ by {dtrain:.3g}")
    if Xte is not None:
        pr = R.predict_raw(M, Xte)
        pm = np.asarray(C.predict_raw_f64(r.model, np.ascontiguousarray(Xte))).reshape(
            pr.shape
        )
        dte = float(np.max(np.abs(pm - pr)))
        if not dte < 1e-9:
            msgs.append(f"test predictions differ by {dte:.3g}")
    return msgs


def make(n, p, obj, seed, nan_frac=0.0, K=3, ties=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    if ties:
        X = np.round(X * 2) / 2
    s = X[:, 0] - 0.7 * X[:, 1] * (p > 1) + 0.5 * np.sin(2 * X[:, -1])
    if obj == "reg":
        y = s + 0.3 * rng.normal(size=n)
    elif obj == "bin":
        y = (s + 0.5 * rng.normal(size=n) > 0).astype(float)
    else:
        y = np.digitize(
            s + 0.5 * rng.normal(size=n), np.quantile(s, np.linspace(0, 1, K + 1)[1:-1])
        ).astype(float)
    if nan_frac > 0:
        X[rng.random(X.shape) < nan_frac] = np.nan
    Xte = rng.normal(size=(200, p))
    if ties:
        Xte = np.round(Xte * 2) / 2
    if nan_frac > 0:
        Xte[rng.random(Xte.shape) < nan_frac] = np.nan
    return X, y, Xte


def _cases():
    """(id, thunk) pairs; each thunk returns compare(...) arguments."""
    out = []

    def add(name, fn):
        out.append(pytest.param(fn, id=name))

    for obj in ("reg", "bin", "mc"):
        for n, p, seed in ((50, 2, 1), (300, 4, 2), (2000, 8, 3)):
            add(
                f"{obj}-n{n}-p{p}",
                lambda obj=obj, n=n, p=p, seed=seed: _std(
                    make(n, p, obj, seed), obj, BASE
                ),
            )
    for mb, lam, dep, lr in (
        (16, 0.0, 6, 0.1),
        (4, 10.0, 3, 1.0),
        (255, 1e-6, 8, 0.05),
    ):
        P = dict(BASE, max_bin=mb, lambda_l2=lam, max_depth=dep, learning_rate=lr)
        add(
            f"reg-maxbin{mb}-lam{lam}-depth{dep}",
            lambda P=P: _std(make(500, 3, "reg", 7), "reg", P),
        )
    for shared in (True, False):
        add(
            f"mc-K5-shared{shared}",
            lambda s=shared: _std(
                make(400, 3, "mc", 5, K=5), "mc", dict(BASE, shared=s)
            ),
        )
    add("reg-ties", lambda: _std(make(300, 4, "reg", 9, ties=True), "reg", BASE))
    # honest split selection, NaN, weights, leaf limits, depth, threads
    for hd in (0, 1, 3):
        add(
            f"bin-honest{hd}",
            lambda hd=hd: _std(make(400, 4, "bin", 11), "bin", dict(BASE, honest=hd)),
        )
    add("reg-nan15", lambda: _std(make(400, 4, "reg", 12, nan_frac=0.15), "reg", BASE))
    add("bin-nan30", lambda: _std(make(400, 4, "bin", 13, nan_frac=0.3), "bin", BASE))

    def nan_test_only():
        X, y, Xte = make(400, 3, "reg", 14)
        Xte = Xte.copy()
        Xte[::3, 0] = np.nan
        return (X, y, "reg", BASE), {"Xte": Xte}

    add("reg-nan-at-test-only", nan_test_only)
    w = np.random.default_rng(15).exponential(size=400)
    for obj in ("reg", "bin", "mc"):
        add(
            f"{obj}-weights",
            lambda obj=obj: _std(make(400, 3, obj, 16), obj, BASE, w=w),
        )
    w0 = w.copy()
    w0[::4] = 0.0
    add("bin-zero-weights", lambda: _std(make(400, 3, "bin", 17), "bin", BASE, w=w0))
    for mc in (5, 20, 60):
        add(
            f"reg-min_data{mc}",
            lambda mc=mc: _std(
                make(400, 3, "reg", 18), "reg", dict(BASE, min_data_in_leaf=mc)
            ),
        )
    add(
        "bin-min_hessian2",
        lambda: _std(
            make(400, 3, "bin", 19), "bin", dict(BASE, min_sum_hessian_in_leaf=2.0)
        ),
    )
    add(
        "bin-min_gain0.5",
        lambda: _std(make(400, 3, "bin", 19), "bin", dict(BASE, min_gain_to_split=0.5)),
    )
    for dep in (1, 2, 6, 8):
        add(
            f"reg-depth{dep}",
            lambda dep=dep: _std(
                make(300, 3, "reg", 20), "reg", dict(BASE, max_depth=dep)
            ),
        )
    add(
        "reg-threads4",
        lambda: _std(make(300, 3, "reg", 21), "reg", dict(BASE, n_jobs=4)),
    )
    add(
        "mc-K4-honest1",
        lambda: _std(make(300, 3, "mc", 22, K=4), "mc", dict(BASE, honest=1)),
    )
    # edge columns, lambda_l2 = 0, absent class, tiny n
    add("reg-edge-columns", lambda: _edge("reg"))
    add("bin-edge-columns", lambda: _edge("bin"))
    rng = np.random.default_rng(41)
    Xs = rng.normal(size=(200, 2))
    ys = (Xs[:, 0] > 0).astype(float)
    sep = dict(BASE, lambda_l2=0.0, n_estimators=30)
    add(
        "bin-separable-lam0-minh0",
        lambda: ((Xs, ys, "bin", dict(sep, min_sum_hessian_in_leaf=0.0)), {"Xte": Xs}),
    )
    add("bin-separable-lam0", lambda: ((Xs, ys, "bin", sep), {"Xte": Xs}))
    wz = np.ones(200)
    wz[Xs[:, 1] > 0.5] = 0.0
    P0 = dict(BASE, lambda_l2=0.0, min_sum_hessian_in_leaf=0.0)
    add(
        "reg-zero-weight-region-lam0",
        lambda: ((Xs, Xs[:, 0] * 2, "reg", P0), {"w": wz, "Xte": Xs}),
    )
    Xm = rng.normal(size=(200, 3))
    ym = np.digitize(Xm[:, 0], [-0.5, 0.5]).astype(float)
    ym[ym == 1] = 3
    for shared in (None, False):
        add(
            f"mc-absent-class-shared{shared}",
            lambda s=shared: ((Xm, ym, "mc", dict(BASE, shared=s)), {"Xte": Xm}),
        )
    Xd = np.round(rng.exponential(size=(500, 3)) * 3) / 3
    yd = Xd[:, 0] ** 2 + rng.normal(size=500)
    for mb in (8, 2):
        add(
            f"reg-skewed-ties-maxbin{mb}",
            lambda mb=mb: ((Xd, yd, "reg", dict(BASE, max_bin=mb)), {"Xte": Xd}),
        )
    add(
        "reg-n2",
        lambda: (
            (np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), "reg", BASE),
            {"Xte": np.array([[0.5]])},
        ),
    )
    add(
        "reg-n3-dup",
        lambda: (
            (np.array([[0.0], [0.0], [1.0]]), np.array([0.0, 1.0, 1.0]), "reg", BASE),
            {},
        ),
    )
    # oblique splits
    for obj in ("reg", "bin", "mc"):
        for n, p, seed in ((200, 3, 70), (1000, 6, 71)):
            for mm in (1, 4):
                P = dict(BASE, m_mult=mm, n_estimators=10)
                add(
                    f"oblique-{obj}-n{n}-m_mult{mm}",
                    lambda obj=obj, n=n, p=p, seed=seed, P=P: _std(
                        make(n, p, obj, seed), obj, P
                    ),
                )
    OB = dict(BASE, m_mult=4, n_estimators=10)
    add(
        "oblique-bin-nan10",
        lambda: _std(make(500, 4, "bin", 72, nan_frac=0.1), "bin", OB),
    )
    add(
        "oblique-bin-honest1",
        lambda: _std(make(500, 4, "bin", 73), "bin", dict(OB, honest=1)),
    )
    for kp in (2, 3):
        add(
            f"oblique-bin-k_proj{kp}",
            lambda kp=kp: _std(make(500, 4, "bin", 73), "bin", dict(OB, k_proj=kp)),
        )
    add(
        "oblique-bin-seed7-min_data10",
        lambda: _std(
            make(500, 4, "bin", 73),
            "bin",
            dict(OB, random_state=7, min_data_in_leaf=10),
        ),
    )
    add(
        "oblique-mc-K5-shared",
        lambda: _std(make(400, 5, "mc", 74, K=5), "mc", dict(OB, n_estimators=8)),
    )
    # exclusive feature bundling
    for obj in ("reg", "bin"):
        for mm in (0, 4):
            add(f"efb-{obj}-m_mult{mm}", lambda obj=obj, mm=mm: _efb(obj, mm))
    return out


def _std(made, obj, P, w=None):
    X, y, Xte = made
    return (X, y, obj, P), {"w": w, "Xte": Xte}


def _edge(obj):
    rng = np.random.default_rng(40)
    n = 300
    X = rng.normal(size=(n, 5))
    X[:, 1] = 3.0  # constant
    X[:, 2] = rng.integers(0, 2, n)  # binary 0/1
    X[:, 3] = np.nan
    X[:5, 3] = 1.0  # almost all NaN
    X[:7, 4] = 1e9
    X[7:10, 4] = -np.inf
    X[10:12, 4] = np.inf
    y = X[:, 0] + X[:, 2] + 0.1 * rng.normal(size=n)
    Xte = rng.normal(size=(100, 5))
    Xte[:, 3] = np.nan
    Xte[:5, 4] = np.inf
    Xte[5:10, 1] = np.nan
    if obj == "bin":
        y = (y > np.median(y)).astype(float)
    return (X, y, obj, BASE), {"Xte": Xte}


def _efb(obj, m_mult):
    rng = np.random.default_rng(80)
    n = 600
    cat = rng.integers(0, 8, n)
    onehot = (cat[:, None] == np.arange(8)[None, :]).astype(float)
    sparse = np.where(rng.random((n, 3)) < 0.1, rng.normal(size=(n, 3)), 0.0)
    X = np.hstack([rng.normal(size=(n, 2)), onehot, sparse])
    y = X[:, 0] + (cat % 3) - 0.5 * X[:, 10] + 0.2 * rng.normal(size=n)
    if obj == "bin":
        y = (y > np.median(y)).astype(float)
    return (X, y, obj, dict(BASE, efb=True, m_mult=m_mult)), {"Xte": X}


@pytest.mark.parametrize("case", _cases())
def test_matches_reference(case):
    args, kw = case()
    with np.errstate(divide="ignore", invalid="ignore"):  # the reference's 0/0 leaves with lambda_l2 = 0
        msgs = compare(*args, **kw)
    assert not msgs, "\n".join(msgs)
