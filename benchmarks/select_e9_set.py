"""Selects the E9 confirmation set by fixed rules (exp_e9_ctr_prereg.md); nothing is picked by hand.

Rules:
1. Active OpenML dataset, 500 <= n <= 2,000,000 rows, at most 2000 features, OpenML quality
   MaxNominalAttDistinctValues > 16 (it counts the target too; rule 5 checks the features).
2. Not seen before: the name, normalised, is not TabArena's nor in any earlier miter benchmark script
   (`select_e7_control_set.seen_names`), and does not contain such a name of 5+ characters or is
   contained in one (derivatives such as adult-census); no BNG (synthetic) datasets.
3. One per family: names that share their first token (split on '-' and '_') keep the lowest did.
4. A single default target; classification if the target is nominal, otherwise regression.
5. After the shared loader (`load_dataset`, at most 25,000 rows), at least one categorical feature
   with 17 <= categories <= half the rows (an ID-like column does not count), and the 5 CV folds of
   `_split_cv` can be built.

Usage (from benchmarks/): python select_e9_set.py out.json
"""

from __future__ import annotations

import json
import re
import sys

import openml
from bench_exp_external_holdout import _norm_name, _split_cv, load_dataset
from select_e7_control_set import seen_names


def _family(name: str) -> str:
    return re.split(r"[-_]", name.lower())[0]


def main(out_path: str) -> None:
    seen = seen_names()
    long_seen = [s for s in seen if len(s) >= 5]
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds.dropna(subset=["MaxNominalAttDistinctValues"])
    ds = ds[
        (ds.NumberOfInstances >= 500)
        & (ds.NumberOfInstances <= 2_000_000)
        & (ds.NumberOfFeatures <= 2000)
        & (ds.MaxNominalAttDistinctValues > 16)
    ]
    rows = []
    for _, r in ds.sort_values("did").iterrows():
        norm = _norm_name(r["name"])
        if (
            norm in seen
            or r["name"].startswith("BNG")
            or any(s in norm or norm in s for s in long_seen)
        ):
            continue
        rows.append(
            {"did": int(r.did), "name": r["name"], "family": _family(r["name"])}
        )
    by_family: dict[str, dict] = {}
    for row in rows:
        by_family.setdefault(
            row["family"], row
        )  # sorted by did: the first is the lowest
    chosen, rejected = [], []
    for row in sorted(by_family.values(), key=lambda x: x["did"]):
        try:
            d = openml.datasets.get_dataset(
                row["did"],
                download_data=False,
                download_qualities=False,
                download_features_meta_data=True,
            )
            tgt = d.default_target_attribute
            if not tgt or "," in str(tgt):
                rejected.append({**row, "why": "no single target"})
                continue
            feat = next(f for f in d.features.values() if f.name == tgt)
            ncls = len(feat.nominal_values or [])
            kind = (
                "reg" if feat.data_type != "nominal" else ("clf" if ncls == 2 else "mc")
            )
            X, y, cat_cols, _, n_classes = load_dataset(kind, row["did"])
            cards = [int(X[c].nunique(dropna=True)) for c in cat_cols]
            ok = [k for k in cards if 17 <= k <= len(X) // 2]
            if not ok:
                rejected.append(
                    {
                        **row,
                        "why": f"no categorical feature with 17..n/2 categories ({max(cards, default=0)})",
                    }
                )
                continue
            _split_cv(kind, X, y)
            chosen.append(
                {
                    **row,
                    "kind": kind,
                    "n": len(X),
                    "p": X.shape[1],
                    "n_cat": len(cat_cols),
                    "max_card": max(ok),
                    "n_classes": n_classes,
                }
            )
            print("OK", chosen[-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen, "rejected": rejected}, f, indent=1)
    print(f"{len(chosen)} chosen, {len(rejected)} rejected")


if __name__ == "__main__":
    main(sys.argv[1])
