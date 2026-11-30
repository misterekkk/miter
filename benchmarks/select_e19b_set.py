"""Selects the E19b confirmation set by fixed rules (results/exp_e19b_oblique_sampled_prereg.md);
nothing is picked by hand.

Rules:
1. Active OpenML dataset with 110,000 <= n <= 5,000,000 rows, at most 500 features, at most 30
   classes, at least 2 numeric features (oblique splits combine numeric features); no BNG.
2. Not seen before: as in select_e18_set.py, against e19b_seen.json (e19_seen.json plus the 16
   datasets of E19).
3. One per family (first token of the name, split on '-' and '_', digits removed; lowest did).
4. A single default target; classification if nominal (2 to 30 classes), otherwise regression
   (finite target).
5. After the shared loader with at most 150,000 rows: at least 110,000 rows, so every training part
   (64% of the rows) has more than 65,536 = oblique_sample_rows rows and the sampled oblique search
   runs at the root; at least 2 numeric features; the 5 CV folds of `_split_cv` can be built.
6. Order: candidates (after rules 1-3) in a random order with seed 192; the first 8 that pass.

Run from the benchmarks/ directory:
    python select_e19b_set.py out.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import openml
from bench_exp_external_holdout import _norm_name, _split_cv, load_dataset
from select_e7_control_set import seen_names

QUOTA = 8
SEED = 192
MIN_ROWS = 110_000
MAX_ROWS = 150_000
HERE = Path(__file__).resolve().parent


def _family(name: str) -> str:
    return re.sub(r"\d+", "", re.split(r"[-_]", name.lower())[0]) or name.lower()


def main(out_path: str) -> None:
    seen_file = json.loads((HERE / "e19b_seen.json").read_text())
    seen_dids = set(seen_file["dids"])
    raw_names = list(seen_file["names"])
    seen = seen_names() | {_norm_name(n) for n in raw_names}
    long_seen = [s for s in seen if len(s) >= 5]
    seen_fam = {_family(n) for n in raw_names}
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds[(ds.NumberOfInstances >= MIN_ROWS) & (ds.NumberOfInstances <= 5_000_000) & (ds.NumberOfFeatures <= 500)]
    ds = ds[~(ds.NumberOfClasses > 30) & ~(ds.NumberOfNumericFeatures < 2)]
    rows = []
    for _, r in ds.sort_values("did").iterrows():
        norm = _norm_name(r["name"])
        if (int(r.did) in seen_dids or norm in seen or r["name"].startswith("BNG")
                or _family(r["name"]) in seen_fam or any(s in norm or norm in s for s in long_seen)):
            continue
        rows.append({"did": int(r.did), "name": r["name"], "family": _family(r["name"])})
    by_family: dict[str, dict] = {}
    for row in rows:
        by_family.setdefault(row["family"], row)
    cands = sorted(by_family.values(), key=lambda x: x["did"])
    order = np.random.default_rng(SEED).permutation(len(cands))
    chosen: list[dict] = []
    rejected: list[dict] = []
    for i in order:
        if len(chosen) >= QUOTA:
            break
        row = cands[int(i)]
        try:
            d = openml.datasets.get_dataset(row["did"], download_data=False, download_qualities=False,
                                            download_features_meta_data=True)
            tgt = d.default_target_attribute
            if not tgt or "," in str(tgt):
                rejected.append({**row, "why": "no single target"})
                continue
            feat = next(f for f in d.features.values() if f.name == tgt)
            ncls = len(feat.nominal_values or [])
            kind = "reg" if feat.data_type != "nominal" else ("clf" if ncls == 2 else "mc")
            X, y, cat_cols, _, _ = load_dataset(kind, row["did"], max_rows=MAX_ROWS)
            if kind == "reg" and not np.all(np.isfinite(y.astype(float))):
                rejected.append({**row, "why": "target not finite"})
                continue
            k = int(len(np.unique(y))) if kind != "reg" else 0
            if k > 30 or (kind != "reg" and k < 2):
                rejected.append({**row, "why": f"{k} classes"})
                continue
            if len(X) < MIN_ROWS:
                rejected.append({**row, "why": f"{len(X)} rows"})
                continue
            p_num = X.shape[1] - len(cat_cols)
            if p_num < 2:
                rejected.append({**row, "why": f"{p_num} numeric features"})
                continue
            a = _split_cv(kind, X, y)[0][0]
            chosen.append({**row, "kind": kind, "n": len(X), "n_train": len(a), "p": X.shape[1],
                           "p_num": p_num, "p_cat": len(cat_cols), "n_classes": k})
            print("OK", chosen[-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen, "rejected": rejected}, f, indent=1)
    print(len(chosen), "chosen,", len(rejected), "rejected")


if __name__ == "__main__":
    main(sys.argv[1])
