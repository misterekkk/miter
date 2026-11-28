"""E13: learn a small data-dependent rule from the development run (bench_exp_e13.py).

Per dataset, the target is each candidate's relative error vs the default (mean over folds); a
candidate that does not apply counts as the default (0). Datasets whose error is near zero in the
default (E9's thresholds) are reported but not used to fit or score. Relative changes are clipped to
+-25% when fitting, so one dataset cannot decide a leaf.

The rule is a multi-output regression tree (depth <= 3, >= 8 datasets per leaf) on meta-features;
each leaf picks the candidate with the lowest predicted mean change if that is below -margin,
else the default. Scored by leave-one-dataset-out: the rule is refit without the dataset it is
scored on. Compared with the default, the single best candidate (chosen the same way, out of
sample) and the oracle.

Usage: .venv/bin/python benchmarks/rule_e13.py [--margin 0.25] [--depth 3] [--min-leaf 8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench_exp_e8 import _rule_metric  # noqa: E402
from bench_exp_e13 import ARMS, RAW_DIR  # noqa: E402

NEAR_ZERO = {"clf": 0.005, "mc": 0.01, "reg": 0.01}
FEATURES = ["log_n", "p_num", "p_cat", "n_cat_le16", "log_max_card", "is_clf", "is_mc", "n_classes",
            "minority", "missing", "cat_share"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.concat([pd.read_csv(p) for p in RAW_DIR.glob("*.csv")], ignore_index=True)
    df["err"] = _rule_metric(df)
    meta = pd.concat([pd.read_csv(p) for p in (RAW_DIR / "meta").glob("*.csv")]).set_index("dataset")
    m = df.groupby(["dataset", "arm"]).err.mean().unstack("arm")
    folds = df.groupby(["dataset", "arm"]).fold.nunique().unstack("arm")
    m = m[folds["D0"] == 5]  # complete datasets only
    arms = [a for a in ARMS if a in m.columns]
    rel = pd.DataFrame(index=m.index)
    for a in arms:
        r = 100.0 * (m[a] - m["D0"]) / m["D0"]
        rel[a] = r.where(m[a].notna() & (folds[a] == 5), 0.0)  # not applicable / incomplete = default
    meta = meta.loc[rel.index]
    near = [d for d in rel.index if m.loc[d, "D0"] < NEAR_ZERO[meta.loc[d, "kind"]]]
    X = pd.DataFrame(index=rel.index)
    X["log_n"] = np.log10(meta.n_train)
    X["p_num"] = meta.p_num
    X["p_cat"] = meta.p_cat
    X["n_cat_le16"] = meta.n_cat_le16
    X["log_max_card"] = np.log10(1 + meta.max_card)
    X["is_clf"] = (meta.kind == "clf").astype(int)
    X["is_mc"] = (meta.kind == "mc").astype(int)
    X["n_classes"] = meta.n_classes
    X["minority"] = meta.minority.fillna(0.5)
    X["missing"] = meta.missing
    X["cat_share"] = meta.p_cat / (meta.p_cat + meta.p_num)
    keep = [d for d in rel.index if d not in near]
    print(f"{len(rel)} complete datasets, {len(near)} near zero (left out): {near}")
    return rel.loc[keep], X.loc[keep]


def fit_rule(rel: pd.DataFrame, X: pd.DataFrame, depth: int, min_leaf: int, margin: float):
    y = rel.clip(-25.0, 25.0).to_numpy()
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=0)
    tree.fit(X[FEATURES].to_numpy(), y)
    return tree


def choose(tree, X: pd.DataFrame, arms: list[str], margin: float) -> list[str]:
    pred = tree.predict(X[FEATURES].to_numpy())
    out = []
    for row in pred:
        j = int(np.argmin(row))
        out.append(arms[j] if row[j] < -margin else "D0")
    return out


def main(margin: float, depth: int, min_leaf: int) -> None:
    rel, X = load()
    arms = list(rel.columns)
    print("\nPer candidate over all datasets (relative error vs D0, %):")
    print(pd.DataFrame({"median": rel.median(), "mean": rel.mean(), "wins": (rel < 0).sum(),
                        "losses": (rel > 0).sum()}).round(2).to_string())
    picked, single = {}, {}
    for d in rel.index:
        tr = rel.drop(index=d)
        tree = fit_rule(tr, X.drop(index=d), depth, min_leaf, margin)
        picked[d] = choose(tree, X.loc[[d]], arms, margin)[0]
        best = tr.clip(-25, 25).mean().idxmin()
        single[d] = best if tr.clip(-25, 25).mean()[best] < -margin else "D0"
    rule_rel = pd.Series({d: rel.loc[d, a] for d, a in picked.items()})
    single_rel = pd.Series({d: rel.loc[d, a] for d, a in single.items()})
    oracle_rel = rel.min(axis=1).clip(upper=0.0)
    print("\nLeave-one-dataset-out (relative error vs D0, %):")
    for name, s in (("rule", rule_rel), ("single best", single_rel), ("oracle", oracle_rel)):
        print(f"  {name:12s} median {s.median():+.2f}  mean {s.mean():+.2f}  wins {(s < 0).sum()}  "
              f"losses {(s > 0).sum()}  worst {s.max():+.2f}")
    print("  rule by kind:", {k: f"{rule_rel[X.index[X[c] == 1]].median():+.2f}"
                              for k, c in (("clf", "is_clf"), ("mc", "is_mc"))},
          "reg:", f"{rule_rel[X.index[(X.is_clf == 0) & (X.is_mc == 0)]].median():+.2f}")
    print("  choices:", pd.Series(picked).value_counts().to_dict())
    tree = fit_rule(rel, X, depth, min_leaf, margin)
    print("\nRule fitted on all datasets:")
    print(export_text(tree, feature_names=FEATURES, show_weights=False, decimals=2)
          .replace("value: [", "value: ["))
    leaves = tree.apply(X[FEATURES].to_numpy())
    for leaf in sorted(set(leaves)):
        idx = np.where(leaves == leaf)[0]
        pred = tree.tree_.value[leaf].ravel()
        j = int(np.argmin(pred))
        pick = arms[j] if pred[j] < -margin else "D0"
        print(f"  leaf {leaf}: {len(idx)} datasets -> {pick} (predicted {pred[j]:+.2f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--min-leaf", type=int, default=8)
    a = ap.parse_args()
    main(a.margin, a.depth, a.min_leaf)
