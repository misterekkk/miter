"""Seed corpus for the libFuzzer target: small miter models of every kind, as JSON model files.

    python tests/fuzz/make_corpus.py <out_dir>

writes <out_dir>/*.json: binary, multiclass and regression; leaf-wise and symmetric trees; linear,
quantile and automatic quantizers; categorical subset splits, CTR splits (with combinations),
oblique and axis-only trees, EFB bundles, NaN in training. Needs miter installed (`pip install .`).
Models are small (few trees and features), so the fuzzer runs many inputs per second.
"""

from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import miter
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def data(task: str, n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": np.expm1(np.abs(rng.normal(size=n)) * 3), "z": np.zeros(n)})
    X.loc[rng.random(n) < 0.1, "a"] = np.nan
    X.loc[rng.random(n) < 0.05, "z"] = 1.0  # a sparse column: EFB candidate
    X["lo"] = pd.Categorical(rng.choice(["p", "q", "r", "ż"], n))
    X["hi"] = pd.Categorical([f"k{v}" for v in rng.integers(0, 40, n)])
    score = np.nan_to_num(X["a"].to_numpy()) + (X["lo"].cat.codes.to_numpy() % 2) + np.sin(X["hi"].cat.codes.to_numpy())
    if task == "regression":
        return X, score
    if task == "binary":
        return X, (score > np.median(score)).astype(int)
    return X, np.digitize(score, np.quantile(score, [0.33, 0.66]))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for task, grow, quantizer in itertools.product(["binary", "multiclass", "regression"], ["leafwise", "symmetric"],
                                                   ["linear", "quantile", "auto_dataset"]):
        for variant, extra in [("oblique", {}), ("axis", {"m_mult": 0}), ("ctr2", {"max_ctr_complexity": 2}),
                               ("efb", {"efb": True})]:
            if variant == "ctr2" and grow == "leafwise":
                continue  # CTR splits are symmetric-only
            X, y = data(task, seed=written)
            Est = miter.MiterRegressor if task == "regression" else miter.MiterClassifier
            est = Est(n_estimators=3, num_leaves=7, max_depth=3 if grow == "symmetric" else -1, grow_policy=grow,
                      quantizer=quantizer, early_stopping_rounds=None, random_state=written, n_jobs=1, **extra)
            est.fit(X, y)
            name = f"{task}_{grow}_{quantizer}_{variant}"
            est.save_model(str(out / f"{name}.json"))  # symmetric: oblivious trees (format 3)
            if grow == "symmetric":  # and the same model in the full form (format 1)
                est.save_model(str(out / f"{name}_full.json"), format_version=1)
            written += 1
    # A numeric-only model (no categorical metadata) and one tree.
    X, y = data("regression")
    miter.MiterRegressor(n_estimators=1, early_stopping_rounds=None).fit(X[["a", "b"]], y).save_model(
        str(out / "regression_numeric_one_tree.json"))
    # A K=5 shared multiclass model (format 2 vector trees in the full form).
    X5, y5 = data("regression", seed=99)
    y5_cls = np.digitize(y5, np.quantile(y5, [0.2, 0.4, 0.6, 0.8]))
    miter.MiterClassifier(
        n_estimators=3, num_leaves=7, max_depth=3, grow_policy="symmetric",
        multiclass_trees="shared", early_stopping_rounds=None, random_state=99, n_jobs=1,
    ).fit(X5, y5_cls).save_model(str(out / "multiclass_k5_shared_symmetric.json"), format_version=2)
    # Oblivious trees (format 3, the default for symmetric trees): single-output, per-class and
    # shared multiclass, every split kind.
    for task, extra in [("binary", {}), ("regression", {"max_ctr_complexity": 2}),
                        ("multiclass", {"multiclass_trees": "per_class"})]:
        X, y = data(task, seed=written)
        Est = miter.MiterRegressor if task == "regression" else miter.MiterClassifier
        Est(n_estimators=3, max_depth=3, grow_policy="symmetric", early_stopping_rounds=None,
            random_state=written, n_jobs=1, **extra).fit(X, y).save_model(
            str(out / f"{task}_oblivious.json"))
        written += 1
    miter.MiterClassifier(
        n_estimators=3, max_depth=2, grow_policy="symmetric", multiclass_trees="shared",
        early_stopping_rounds=None, random_state=98, n_jobs=1,
    ).fit(X5, y5_cls).save_model(str(out / "multiclass_k5_shared_oblivious.json"))
    written += 1
    print(len(list(out.glob("*.json"))), "models in", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
