"""Selects the E19 confirmation set by fixed rules (results/exp_e19_audit_prereg.md); nothing is
picked by hand.

Rules:
1. Active OpenML dataset, 500 <= n <= 2,000,000 rows, at most 2000 features, at most 30 classes,
   at least one symbolic feature besides a classification target; no BNG.
2. Not seen before: as in select_e18_set.py, against e19_seen.json (e18_seen.json plus the six
   datasets of E18).
3. One per family (first token of the name, split on '-' and '_', digits removed; lowest did).
4. A single default target; classification if nominal (2 to 30 classes), otherwise regression
   (finite target). The feature metadata list at least one nominal feature besides the target.
5. After the shared loader (at most 25,000 rows): at least one categorical feature, at least 500
   rows, and the 5 CV folds of `_split_cv` can be built.
6. Two strata by the rows after loading: small (at most 3000 rows, so every training part has
   fewer than 2000 rows, where the encoding threshold n/20 is below min_data_per_group=100) and
   large (more than 3000). Candidates (after rules 1-4) in a random order with seed 19; the first
   8 that pass in each stratum. A candidate whose OpenML row count puts it in a full stratum is
   skipped without loading (the loader only ever shrinks a dataset above 25,000 rows, which stays
   large).

Run from the benchmarks/ directory:
    python select_e19_set.py out.json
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

QUOTA = {"small": 8, "large": 8}
SMALL_MAX = 3000
SEED = 19
HERE = Path(__file__).resolve().parent


def _family(name: str) -> str:
    return re.sub(r"\d+", "", re.split(r"[-_]", name.lower())[0]) or name.lower()


def main(out_path: str) -> None:
    seen_file = json.loads((HERE / "e19_seen.json").read_text())
    seen_dids = set(seen_file["dids"])
    raw_names = list(seen_file["names"])
    seen = seen_names() | {_norm_name(n) for n in raw_names}
    long_seen = [s for s in seen if len(s) >= 5]
    seen_fam = {_family(n) for n in raw_names}
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds[(ds.NumberOfInstances >= 500) & (ds.NumberOfInstances <= 2_000_000) & (ds.NumberOfFeatures <= 2000)]
    ds = ds[~(ds.NumberOfClasses > 30) & ~(ds.NumberOfSymbolicFeatures < 1)]
    rows = []
    for _, r in ds.sort_values("did").iterrows():
        norm = _norm_name(r["name"])
        if (int(r.did) in seen_dids or norm in seen or r["name"].startswith("BNG")
                or _family(r["name"]) in seen_fam or any(s in norm or norm in s for s in long_seen)):
            continue
        rows.append({"did": int(r.did), "name": r["name"], "family": _family(r["name"]),
                     "n_openml": int(r.NumberOfInstances)})
    by_family: dict[str, dict] = {}
    for row in rows:
        by_family.setdefault(row["family"], row)
    cands = sorted(by_family.values(), key=lambda x: x["did"])
    order = np.random.default_rng(SEED).permutation(len(cands))
    chosen: dict[str, list[dict]] = {"small": [], "large": []}
    rejected: list[dict] = []
    for i in order:
        if all(len(chosen[s]) >= q for s, q in QUOTA.items()):
            break
        row = cands[int(i)]
        if row["n_openml"] > SMALL_MAX and len(chosen["large"]) >= QUOTA["large"]:
            continue
        try:
            d = openml.datasets.get_dataset(row["did"], download_data=False, download_qualities=False,
                                            download_features_meta_data=True)
            tgt = d.default_target_attribute
            if not tgt or "," in str(tgt):
                rejected.append({**row, "why": "no single target"})
                continue
            feat = next(f for f in d.features.values() if f.name == tgt)
            nominal = [f for f in d.features.values() if f.data_type == "nominal" and f.name != tgt]
            if not nominal:
                rejected.append({**row, "why": "metadata: no nominal feature"})
                continue
            ncls = len(feat.nominal_values or [])
            kind = "reg" if feat.data_type != "nominal" else ("clf" if ncls == 2 else "mc")
            X, y, cat_cols, _, _ = load_dataset(kind, row["did"])
            stratum = "small" if len(X) <= SMALL_MAX else "large"
            if len(chosen[stratum]) >= QUOTA[stratum]:
                rejected.append({**row, "why": f"stratum {stratum} full"})
                continue
            if kind == "reg" and not np.all(np.isfinite(y.astype(float))):
                rejected.append({**row, "why": "target not finite"})
                continue
            k = int(len(np.unique(y))) if kind != "reg" else 0
            if k > 30 or (kind != "reg" and k < 2):
                rejected.append({**row, "why": f"{k} classes"})
                continue
            if len(X) < 500:
                rejected.append({**row, "why": f"{len(X)} rows"})
                continue
            if not cat_cols:
                rejected.append({**row, "why": "no categorical feature"})
                continue
            a = _split_cv(kind, X, y)[0][0]
            Xa = X.iloc[a]
            cards = [int(Xa[c].nunique(dropna=True)) for c in cat_cols]
            chosen[stratum].append({**row, "kind": kind, "stratum": stratum, "n": len(X), "n_train": len(a),
                                    "p": X.shape[1], "p_cat": len(cat_cols), "max_card": max(cards),
                                    "n_classes": k})
            print("OK", chosen[stratum][-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen["small"] + chosen["large"], "rejected": rejected}, f, indent=1)
    print(len(chosen["small"]), "small,", len(chosen["large"]), "large chosen,", len(rejected), "rejected")


if __name__ == "__main__":
    main(sys.argv[1])
