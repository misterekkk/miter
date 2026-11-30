"""Selects the E18 confirmation set by fixed rules (results/exp_e18_ctr_combos_prereg.md); nothing
is picked by hand.

Rules:
1. Active OpenML dataset, 500 <= n <= 2,000,000 rows, at most 2000 features, at most 30 classes,
   MaxNominalAttDistinctValues > 16 or not computed by OpenML (rule 5 checks it after loading);
   no BNG.
2. Not seen before: its did is not in e18_seen.json "dids" (every confirmation and development set
   of E9-E17), its normalised name is not TabArena's, not in any benchmark script of this
   directory (select_e7_control_set.seen_names), not a dataset name in any raw benchmark result
   (e18_seen.json "names"), and does not contain such a name of 5+ characters nor is contained in
   one; its family (rule 3) is not the family of any of those names.
3. One per family: names that share their first token (split on '-' and '_', digits removed) keep
   the lowest did.
4. A single default target; classification if nominal, otherwise regression (finite target), with 2 to 30 classes. The
   feature metadata list at least 2 nominal features besides the target, one with > 16 values.
5. After the shared loader (at most 25,000 rows): at least 2 categorical features, at least one of
   them with 17 <= categories <= n/2 in the training part of the first fold, at least 800 rows, and
   the 5 CV folds of `_split_cv` can be built.
6. Order: candidates (after rules 1-4) in a random order with seed 18; the first 12 that pass.

Run from the benchmarks/ directory:
    python select_e18_set.py out.json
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

QUOTA = 12
SEED = 18
HERE = Path(__file__).resolve().parent


def _family(name: str) -> str:
    return re.sub(r"\d+", "", re.split(r"[-_]", name.lower())[0]) or name.lower()


def main(out_path: str) -> None:
    seen_file = json.loads((HERE / "e18_seen.json").read_text())
    seen_dids = set(seen_file["dids"])
    raw_names = list(seen_file["names"])
    seen = seen_names() | {_norm_name(n) for n in raw_names}
    long_seen = [s for s in seen if len(s) >= 5]
    seen_fam = {_family(n) for n in raw_names}
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds[(ds.NumberOfInstances >= 500) & (ds.NumberOfInstances <= 2_000_000) & (ds.NumberOfFeatures <= 2000)]
    ds = ds[~(ds.NumberOfClasses > 30) & ~(ds.MaxNominalAttDistinctValues <= 16)]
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
            nominal = [len(f.nominal_values or []) for f in d.features.values()
                       if f.data_type == "nominal" and f.name != tgt]
            if len(nominal) < 2 or max(nominal) <= 16:
                rejected.append({**row, "why": "metadata: fewer than 2 nominal features or none above 16"})
                continue
            ncls = len(feat.nominal_values or [])
            kind = "reg" if feat.data_type != "nominal" else ("clf" if ncls == 2 else "mc")
            X, y, cat_cols, _, _ = load_dataset(kind, row["did"])
            if kind == "reg" and not np.all(np.isfinite(y.astype(float))):
                rejected.append({**row, "why": "target not finite"})
                continue
            k = int(len(np.unique(y))) if kind != "reg" else 0
            if k > 30 or (kind != "reg" and k < 2):
                rejected.append({**row, "why": f"{k} classes"})
                continue
            if len(X) < 800:
                rejected.append({**row, "why": f"{len(X)} rows"})
                continue
            if len(cat_cols) < 2:
                rejected.append({**row, "why": f"{len(cat_cols)} categorical features"})
                continue
            a = _split_cv(kind, X, y)[0][0]
            Xa = X.iloc[a]
            cards = {c: int(Xa[c].nunique(dropna=True)) for c in cat_cols}
            n_hi = sum(17 <= v <= len(X) // 2 for v in cards.values())
            if n_hi == 0:
                rejected.append({**row, "why": f"no categorical feature with 17..n/2 categories ({max(cards.values())})"})
                continue
            chosen.append({**row, "kind": kind, "n": len(X), "n_train": len(a), "p": X.shape[1],
                           "p_cat": len(cat_cols), "n_hicard": n_hi, "max_card": max(cards.values()),
                           "n_classes": k})
            print("OK", chosen[-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen, "rejected": rejected}, f, indent=1)
    print(len(chosen), "chosen,", len(rejected), "rejected")


if __name__ == "__main__":
    main(sys.argv[1])
