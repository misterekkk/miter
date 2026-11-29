"""Selects the E13 confirmation set by fixed rules (exp_e13_rules_prereg.md); nothing is picked by hand.

Rules:
1. Active OpenML dataset, 500 <= n <= 2,000,000 rows, at most 2000 features; no BNG (synthetic).
2. Not seen before: the name, normalised, is not TabArena's nor in any earlier miter benchmark script
   (`select_e7_control_set.seen_names`), and does not contain such a name of 5+ characters or is
   contained in one; its did is not in the E13 development pool.
3. One per family: names that share their first token (split on '-' and '_') keep the lowest did.
4. A single default target; classification if the target is nominal, otherwise regression.
5. Strata, checked after the shared loader (`load_dataset`, at most 25,000 rows) on the first CV
   fold's training part (n_train) and the 5 CV folds of `_split_cv` can be built:
   - A: multiclass, K >= 10;
   - B: multiclass, 3 <= K <= 9;
   - C: binary or regression, >= 1 categorical and >= 1 numeric feature, n_train < 1600;
   - D: binary or regression, >= 1 categorical and >= 1 numeric feature, n_train >= 1600.
   OpenML's qualities pre-filter the candidates of each stratum; the loaded data decide.
6. Order: the candidates (after rules 1-4) in a random order with seed 13; each is taken into its
   stratum until the stratum has 12 datasets.

Usage (from benchmarks/): python select_e13_set.py out.json
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np
import openml
from bench_exp_e13 import POOL
from bench_exp_external_holdout import _norm_name, _split_cv, load_dataset
from select_e7_control_set import seen_names

QUOTA = 12
SEED = 13


def _family(name: str) -> str:
    return re.split(r"[-_]", name.lower())[0]


def _prefilter(r) -> set[str]:
    """Strata a dataset can belong to, from OpenML's qualities (a nominal target counts as symbolic)."""
    k = r.NumberOfClasses if np.isfinite(r.NumberOfClasses) else 0
    nsym = r.NumberOfSymbolicFeatures if np.isfinite(r.NumberOfSymbolicFeatures) else 0
    nnum = r.NumberOfNumericFeatures if np.isfinite(r.NumberOfNumericFeatures) else 0
    if k >= 10:
        return {"A"}
    if 3 <= k <= 9:
        return {"B"}
    cat_ok = (nsym >= 2) if k == 2 else (nsym >= 1)
    num_ok = (nnum >= 1) if k == 2 else (nnum >= 2)
    return {"C", "D"} if cat_ok and num_ok else set()


def main(out_path: str) -> None:
    seen = seen_names()
    long_seen = [s for s in seen if len(s) >= 5]
    pool_dids = {did for _, _, did in POOL}
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds[
        (ds.NumberOfInstances >= 500)
        & (ds.NumberOfInstances <= 2_000_000)
        & (ds.NumberOfFeatures <= 2000)
    ]
    rows = []
    for _, r in ds.sort_values("did").iterrows():
        norm = _norm_name(r["name"])
        if (
            int(r.did) in pool_dids
            or norm in seen
            or r["name"].startswith("BNG")
            or any(s in norm or norm in s for s in long_seen)
        ):
            continue
        strata = _prefilter(r)
        if strata:
            rows.append({"did": int(r.did), "name": r["name"], "family": _family(r["name"]), "pre": sorted(strata)})
    by_family: dict[str, dict] = {}
    for row in rows:
        by_family.setdefault(row["family"], row)  # sorted by did: the first is the lowest
    cands = sorted(by_family.values(), key=lambda x: x["did"])
    order = np.random.default_rng(SEED).permutation(len(cands))
    chosen: dict[str, list[dict]] = {s: [] for s in "ABCD"}
    rejected = []
    for i in order:
        row = cands[int(i)]
        if all(len(chosen[s]) >= QUOTA for s in row["pre"]):
            continue
        if all(len(v) >= QUOTA for v in chosen.values()):
            break
        try:
            d = openml.datasets.get_dataset(
                row["did"], download_data=False, download_qualities=False, download_features_meta_data=True
            )
            tgt = d.default_target_attribute
            if not tgt or "," in str(tgt):
                rejected.append({**row, "why": "no single target"})
                continue
            feat = next(f for f in d.features.values() if f.name == tgt)
            ncls = len(feat.nominal_values or [])
            kind = "reg" if feat.data_type != "nominal" else ("clf" if ncls == 2 else "mc")
            X, y, cat_cols, _, n_classes = load_dataset(kind, row["did"])
            if kind == "reg" and not np.all(np.isfinite(y.astype(float))):
                rejected.append({**row, "why": "target not finite"})
                continue
            folds = _split_cv(kind, X, y)
            n_train = len(folds[0][0])
            p_cat, p_num = len(cat_cols), X.shape[1] - len(cat_cols)
            k = int(len(np.unique(y))) if kind != "reg" else 0
            if kind == "mc":
                s = "A" if k >= 10 else ("B" if k >= 3 else None)
            elif p_cat >= 1 and p_num >= 1:
                s = "C" if n_train < 1600 else "D"
            else:
                s = None
            if s is None:
                rejected.append({**row, "why": f"no stratum ({kind}, K={k}, p_cat={p_cat}, p_num={p_num})"})
                continue
            if len(chosen[s]) >= QUOTA:
                rejected.append({**row, "why": f"stratum {s} full"})
                continue
            chosen[s].append({**row, "kind": kind, "stratum": s, "n": len(X), "n_train": n_train,
                              "p_num": p_num, "p_cat": p_cat, "n_classes": k})
            print("OK", s, chosen[s][-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen, "rejected": rejected}, f, indent=1)
    print({s: len(v) for s, v in chosen.items()}, f"{len(rejected)} rejected")


if __name__ == "__main__":
    main(sys.argv[1])
