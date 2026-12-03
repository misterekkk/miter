"""Pilot (decides nothing): what should miter do when fit(X, y) gets no eval_set?
Arms on the visibility-gate tasks (signal column + 3 noise columns), AUC on 20k test rows:
  NOES     today: 5000 trees, lr 0.05, no stopping
  N1000    1000 trees, lr 0.05 (CatBoost's count)
  HOLD     internal stratified 10% holdout, adaptive early stopping, model from the 90%
  REFIT    as HOLD to find the tree count, then refit on all rows with best_iter / 0.9
  CB       CatBoost defaults, fit(X, y)
"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
sys.path.insert(0, ".")
import gate_visibility as g
import miter

def fit_pred(arm, Xtr, ytr, Xte, seed):
    if arm == "CB":
        import catboost as cb
        cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
        conv = lambda D: D.assign(**{c: D[c].astype(str) for c in cats})
        m = cb.CatBoostClassifier(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False, cat_features=cats)
        return m.fit(conv(Xtr), ytr).predict_proba(conv(Xte))[:, 1], 1000
    if arm in ("NOES", "N1000"):
        m = miter.MiterClassifier(random_state=seed, n_jobs=1, **({"n_estimators": 1000} if arm == "N1000" else {}))
        return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1], m.n_estimators
    a, b = train_test_split(np.arange(len(ytr)), test_size=0.1, random_state=seed, stratify=ytr)
    m = miter.MiterClassifier(random_state=seed, n_jobs=1, early_stopping_rounds="adaptive")
    m.fit(Xtr.iloc[a], ytr[a], eval_set=[(Xtr.iloc[b], ytr[b])])
    if arm == "HOLD":
        return m.predict_proba(Xte)[:, 1], m.best_iteration_
    k = max(1, int(round(m.best_iteration_ / 0.9)))
    m2 = miter.MiterClassifier(random_state=seed, n_jobs=1, n_estimators=k).fit(Xtr, ytr)
    return m2.predict_proba(Xte)[:, 1], k

rows = []
for kind in ("numeric", "cat3", "cat8", "cat20", "cat_rare", "missing"):
    for n in g.SIZES:
        for seed in g.SEEDS:
            rng = np.random.default_rng(1000 * seed + 7)
            eff = {f"cat{L}": rng.normal(scale=1.5, size=L) for L in (3, 8, 20)}; eff["cat_rare"] = rng.normal(scale=1.5, size=30)
            Xtr, ytr, _ = g._make(kind, n, np.random.default_rng(10 * seed + 1), eff)
            Xte, yte, pte = g._make(kind, g.N_TEST, np.random.default_rng(10 * seed + 2), eff)
            orc = roc_auc_score(yte, pte)
            for arm in ("NOES", "N1000", "HOLD", "REFIT", "CB"):
                p, t = fit_pred(arm, Xtr, ytr, Xte, seed)
                rows.append(dict(kind=kind, n=n, seed=seed, arm=arm, auc=roc_auc_score(yte, p), oracle=orc, trees=t))
        print(kind, n, flush=True)
df = pd.DataFrame(rows); df.to_csv("gate_out/noes_pilot.csv", index=False)
df["gap"] = df.oracle - df.auc
print(df.pivot_table(index="n", columns="arm", values="gap").round(4))
print(df.pivot_table(index=["kind", "n"], columns="arm", values="gap").round(3).to_string())
print(df.pivot_table(index="n", columns="arm", values="trees", aggfunc="median"))
