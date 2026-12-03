"""Implementation gate (notes/METHODOLOGY_v2.md §6.3): can the model see every kind of column?

Synthetic binary tasks. In each task one column carries all of the signal; three pure-noise numeric
columns are added. The model is miter's default as the benchmarks run it: lr 0.05, early stopping ('adaptive') on 20%
of the training rows (without it, a fixed tree count overfits the noise columns: a different issue). The test
set has 20,000 rows from the same generator, so the AUC is measured precisely.

    python gate_visibility.py [--out FILE]

Gate: for every column kind and training size, the model must capture at least SHARE of the
oracle's lift over chance (oracle = the true probability): (AUC - 0.5) / (AUC_oracle - 0.5) >= SHARE.
SHARE is lower at 150 rows, where even a perfect learner cannot estimate 20 level effects well.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SIZES = (150, 1000, 10000)
SHARE = {150: 0.3, 1000: 0.6, 10000: 0.8}
SEEDS = (0, 1, 2)
N_TEST = 20000


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _make(kind: str, n: int, rng: np.random.Generator, effects: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if kind == "numeric":
        x = rng.normal(size=n)
        z = 2.0 * x
        col = pd.Series(x)
    elif kind in ("cat3", "cat8", "cat20"):  # cat3 / cat8 / cat20: uniform levels
        L = int(kind[3:])
        lv = rng.integers(0, L, size=n)
        z = effects[kind][lv]
        col = pd.Series(pd.Categorical([f"l{v}" for v in lv], categories=[f"l{v}" for v in range(L)]))
    elif kind == "cat_rare":  # 30 levels, Zipf-like frequencies: most levels rare
        L = 30
        p = 1.0 / np.arange(1, L + 1) ** 1.2
        lv = rng.choice(L, size=n, p=p / p.sum())
        z = effects[kind][lv]
        col = pd.Series(pd.Categorical([f"r{v}" for v in lv], categories=[f"r{v}" for v in range(L)]))
    elif kind == "missing":  # missingness itself is the signal (30% missing)
        miss = rng.random(n) < 0.3
        x = rng.normal(size=n)
        z = np.where(miss, 1.5, -0.6) + 0.0 * x
        col = pd.Series(np.where(miss, np.nan, x))
    else:
        raise ValueError(kind)
    prob = _sigmoid(z)
    y = (rng.random(n) < prob).astype(int)
    X = pd.DataFrame({"signal": col})
    for j in range(3):
        X[f"noise{j}"] = rng.normal(size=n)
    return X, y, prob


MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "miter"
ES = (sys.argv[sys.argv.index("--es") + 1] if "--es" in sys.argv else "on") == "on"


def _fit_predict(Xtr, ytr, Xte, seed, n):
    """ES on: lr 0.05, up to 10,000 trees, early stopping on 20% of the rows (miter 'adaptive', others
    300). ES off: the library's defaults, fitted on all rows (what a user gets from fit(X, y))."""
    from sklearn.model_selection import train_test_split
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    if MODEL == "cb":
        conv = lambda D: D.assign(**{c: D[c].astype(str) for c in cats})
        Xtr, Xte = conv(Xtr), conv(Xte)
    if ES:
        a, b = train_test_split(np.arange(n), test_size=0.2, random_state=seed, stratify=ytr)
        Xa, ya, ev = Xtr.iloc[a], ytr[a], (Xtr.iloc[b], ytr[b])
    else:
        Xa, ya = Xtr, ytr
    es_kw = dict(n_estimators=10000, learning_rate=0.05) if ES else {}
    if MODEL == "miter":
        import miter
        m = miter.MiterClassifier(random_state=seed, n_jobs=1, **es_kw, **({"early_stopping_rounds": "adaptive"} if ES else {}))
        m.fit(Xa, ya, **({"eval_set": [ev]} if ES else {}))
    elif MODEL == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, **es_kw)
        m.fit(Xa, ya, **({"eval_set": [ev], "callbacks": [lgb.early_stopping(300, verbose=False)]} if ES else {}))
    elif MODEL == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(random_state=seed, n_jobs=1, enable_categorical=True, tree_method="hist", **es_kw,
                              **({"early_stopping_rounds": 300} if ES else {}))
        m.fit(Xa, ya, **({"eval_set": [ev], "verbose": False} if ES else {}))
    elif MODEL == "cb":
        import catboost as cb
        kw = dict(iterations=10000, learning_rate=0.05, early_stopping_rounds=300, use_best_model=True) if ES else {}
        m = cb.CatBoostClassifier(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False,
                                  cat_features=cats, **kw)
        m.fit(Xa, ya, **({"eval_set": ev} if ES else {}))
    return m.predict_proba(Xte)[:, 1]


def main() -> None:
    kinds = ["numeric", "cat3", "cat8", "cat20", "cat_rare", "missing"]
    rows = []
    for kind in kinds:
        for n in SIZES:
            lifts, aucs, oracles = [], [], []
            for seed in SEEDS:
                rng = np.random.default_rng(1000 * seed + 7)
                eff = {f"cat{L}": rng.normal(scale=1.5, size=L) for L in (3, 8, 20)}
                eff["cat_rare"] = rng.normal(scale=1.5, size=30)
                Xtr, ytr, _ = _make(kind, n, np.random.default_rng(10 * seed + 1), eff)
                Xte, yte, pte = _make(kind, N_TEST, np.random.default_rng(10 * seed + 2), eff)
                auc = roc_auc_score(yte, _fit_predict(Xtr, ytr, Xte, seed, n))
                orc = roc_auc_score(yte, pte)
                aucs.append(auc)
                oracles.append(orc)
                lifts.append((auc - 0.5) / max(orc - 0.5, 1e-9))
            share = float(np.mean(lifts))
            ok = share >= SHARE[n]
            rows.append(dict(kind=kind, n=n, auc=np.mean(aucs), oracle=np.mean(oracles), share=share,
                             need=SHARE[n], result="pass" if ok else "FAIL"))
            print(f"{kind:9s} n={n:6d} AUC {np.mean(aucs):.4f} oracle {np.mean(oracles):.4f} "
                  f"share {share:.2f} (need {SHARE[n]}) {'pass' if ok else 'FAIL'}", flush=True)
    df = pd.DataFrame(rows)
    n_fail = int((df.result == "FAIL").sum())
    print(f"\nGATE: {'PASS' if n_fail == 0 else f'FAIL ({n_fail} cells)'}; model {MODEL}, early stopping {'on' if ES else 'off'}")
    if "--out" in sys.argv:
        df.round(4).to_csv(sys.argv[sys.argv.index("--out") + 1], index=False)


if __name__ == "__main__":
    main()
