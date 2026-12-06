"""Load check for BeyondArena Lite tasks (no fits): task pickle -> split 0 train rows -> AutoGluon's
feature pipeline (AutoMLPipelineFeatureGenerator, the path that failed under pandas 3 with
``fillna() got an unexpected keyword argument 'downcast'``) -> TabArena's model-agnostic
preprocessing (the stage-5 path). Prints one line per task and exits 1 if any task fails.

    python stage5_check_ba_load.py [--dir ~/.openml/tabarena_tasks] [NAME_PREFIX ...]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def check(f: Path) -> str:
    o = pickle.load(open(f, "rb"))
    md, df = o["metadata"], o["dataset"]
    tr = np.asarray(o["splits"][0][0][0])
    X = df.drop(columns=[md.target_name]).iloc[tr].reset_index(drop=True)
    n_obj_nan = int(
        sum(
            X[c].isna().any()
            for c in X.columns
            if X[c].dtype == object or str(X[c].dtype) in ("string", "str")
        )
    )
    from autogluon.features.generators import AutoMLPipelineFeatureGenerator

    g = AutoMLPipelineFeatureGenerator(
        enable_text_ngram_features=False,
        enable_text_special_features=False,
        enable_raw_text_features=False,
        verbosity=0,
    )
    Z = g.fit_transform(X.copy())
    n_num = sum(
        1
        for c in Z.columns
        if not isinstance(Z[c].dtype, pd.CategoricalDtype)
        and not pd.api.types.is_object_dtype(Z[c].dtype)
    )
    from tabarena.benchmark.preprocessing import TabArenaModelAgnosticPreprocessing

    Z2 = TabArenaModelAgnosticPreprocessing(
        enable_sematic_text_features=False, verbosity=0
    ).fit_transform(X.copy())
    return (
        f"rows={len(X)} cols={X.shape[1]} text_cols_with_nan={n_obj_nan} ag_cols={Z.shape[1]} "
        f"ag_numeric={n_num} ta_cols={Z2.shape[1]}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / ".openml" / "tabarena_tasks"))
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    files = sorted(Path(a.dir).glob("*.pkl"))
    if a.names:
        files = [f for f in files if any(f.stem.startswith(n) for n in a.names)]
    print(f"pandas {pd.__version__}, {len(files)} tasks", flush=True)
    bad = 0
    for f in files:
        t0 = time.time()
        try:
            print(f"OK   {f.stem} {check(f)} {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL {f.stem} {type(e).__name__}: {e}", flush=True)
    print(f"{len(files) - bad} of {len(files)} load", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
