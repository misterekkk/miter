"""Selects fresh multiclass datasets for E24 by fixed pre-registration rules.

Constraints (nothing hand-picked):
- Source: active OpenML datasets with an official Supervised Classification Task, loaded via
  `e22_loader.load_e22_task_dataset(..., max_rows=25_000, max_features=200)`.
- Seen exclusions: `benchmarks/e24_seen.json` (`e22_seen.json` + all 16 E22 datasets + all 142
  BeyondArena datasets from `notes/BEYONDARENA_DATASETS.csv`) and legacy `seen_names()`.
- No BNG*, single target, 3..30 classes, >= 10 rows per class, p_num >= 2, p <= 200,
  200 <= n <= 25,000 after loader, one dataset per family.
- Strata by loaded rows `n`: small (<= 1,000), mid (1,001..10,000), large (10,001..25,000),
  target 8 per stratum (seed 24).

Run from benchmarks/:
    python select_e24_set.py e24_set.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import openml
from bench_exp_external_holdout import _norm_name, _split_cv
from e22_loader import _e22_openml_cache, load_e22_task_dataset
from select_e7_control_set import seen_names

STRATA: tuple[tuple[str, int, int, int], ...] = (
    ("small", 200, 1000, 8),
    ("mid", 1001, 10_000, 8),
    ("large", 10_001, 2_000_000, 8),
)
SEED = 24
MAX_FEATURES = 200
MAX_ROWS_LOAD = 25_000
HERE = Path(__file__).resolve().parent


def _family(name: str) -> str:
    return re.sub(r"\d+", "", re.split(r"[-_]", name.lower())[0]) or name.lower()


def _stratum_of_n(n: int) -> str:
    if n <= 1000:
        return "small"
    if n <= 10_000:
        return "mid"
    return "large"


def _is_seen(
    did: int,
    name: str,
    seen_dids: set[int],
    seen_norms: set[str],
    long_seen: list[str],
    seen_fams: set[str],
) -> bool:
    norm = _norm_name(name)
    if did in seen_dids or norm in seen_norms or name.startswith("BNG"):
        return True
    if _family(name) in seen_fams:
        return True
    return any(s in norm or norm in s for s in long_seen)


def _collect_clf_task_map() -> dict[int, tuple[int, str]]:
    with _e22_openml_cache():
        t_clf = openml.tasks.list_tasks(
            task_type=openml.tasks.TaskType.SUPERVISED_CLASSIFICATION,
            output_format="dataframe",
        )
    task_by_did: dict[int, tuple[int, str]] = {}
    for _, tr in t_clf.sort_values("tid").iterrows():
        did = int(tr["did"])
        tgt = tr.get("target_feature", None)
        if not tgt or str(tgt) == "nan":
            continue
        if did not in task_by_did or int(tr["tid"]) < task_by_did[did][0]:
            task_by_did[did] = (int(tr["tid"]), str(tgt))
    return task_by_did


def main(out_path: str) -> None:
    seen_file = json.loads((HERE / "e24_seen.json").read_text())
    seen_dids = {int(d) for d in seen_file["dids"]}
    raw_names = [str(n) for n in seen_file["names"]]
    seen_norms = seen_names() | {_norm_name(n) for n in raw_names}
    long_seen = [s for s in seen_norms if len(s) >= 5]
    seen_fams = {_family(n) for n in raw_names}

    task_by_did = _collect_clf_task_map()
    with _e22_openml_cache():
        ds = openml.datasets.list_datasets(output_format="dataframe", status="active")

    sub = ds[
        (ds.NumberOfInstances >= 200)
        & (ds.NumberOfInstances <= 2_000_000)
        & (ds.NumberOfFeatures <= MAX_FEATURES + 1)
        & (ds.NumberOfClasses >= 3)
        & (ds.NumberOfClasses <= 30)
        & ~(ds.NumberOfNumericFeatures < 2)
    ]

    by_fam: dict[str, dict] = {}
    for _, r in sub.sort_values("did").iterrows():
        did = int(r["did"])
        name = str(r["name"])
        if _is_seen(did, name, seen_dids, seen_norms, long_seen, seen_fams):
            continue
        if did not in task_by_did:
            continue
        tid, tgt = task_by_did[did]
        fam = _family(name)
        by_fam.setdefault(
            fam,
            {
                "did": did,
                "tid": tid,
                "name": name,
                "family": fam,
                "target": tgt,
                "n_openml": int(r["NumberOfInstances"]),
            },
        )

    rng = np.random.default_rng(SEED)
    chosen: list[dict] = []
    rejected: list[dict] = []
    counts = {s[0]: 0 for s in STRATA}
    quotas = {s[0]: s[3] for s in STRATA}

    for s_name, lo, hi, quota in STRATA:
        cands = sorted(
            [c for c in by_fam.values() if lo <= c["n_openml"] <= hi],
            key=lambda x: x["did"],
        )
        order = rng.permutation(len(cands))
        for idx in order:
            if counts[s_name] >= quota:
                break
            row = cands[int(idx)]
            if _is_seen(row["did"], row["name"], seen_dids, seen_norms, long_seen, seen_fams):
                rejected.append({**row, "why": "duplicate family/name in chosen"})
                continue
            try:
                X, y, cat_cols, kind, k = load_e22_task_dataset(
                    "clf_or_mc",
                    row["did"],
                    row["target"],
                    max_rows=MAX_ROWS_LOAD,
                    max_features=MAX_FEATURES,
                )
                if kind != "mc" or k < 3 or k > 30:
                    rejected.append({**row, "why": f"kind={kind} classes={k}"})
                    continue
                if len(X) < 200 or len(X) > MAX_ROWS_LOAD:
                    rejected.append({**row, "why": f"n={len(X)} out of range"})
                    continue
                actual_s = _stratum_of_n(len(X))
                if counts[actual_s] >= quotas[actual_s]:
                    rejected.append({**row, "why": f"stratum {actual_s} full"})
                    continue
                splits = _split_cv(kind, X, y)
                rec = {
                    "stratum": actual_s,
                    **row,
                    "kind": kind,
                    "n": int(len(X)),
                    "n_train": int(len(splits[0][0])),
                    "p": int(X.shape[1]),
                    "p_num": int(X.shape[1] - len(cat_cols)),
                    "p_cat": int(len(cat_cols)),
                    "n_classes": int(k),
                }
                chosen.append(rec)
                counts[actual_s] += 1
                seen_dids.add(row["did"])
                norm = _norm_name(row["name"])
                seen_norms.add(norm)
                if len(norm) >= 5:
                    long_seen.append(norm)
                seen_fams.add(row["family"])
                print("OK", rec, flush=True)
            except Exception as e:  # noqa: BLE001
                rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
                print("REJECT", rejected[-1], flush=True)

    out = {"chosen": chosen, "counts": counts, "rejected": rejected}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(f"Chosen={len(chosen)} counts={counts}, Rejected={len(rejected)}")


if __name__ == "__main__":
    main(sys.argv[1])
