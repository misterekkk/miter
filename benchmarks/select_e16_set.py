"""Selects the E16 confirmation set by fixed rules (exp_e16_adaptive_es_prereg.md); nothing is picked by hand.

Rules:
1. Active OpenML dataset, 500 <= n <= 2,000,000 rows, at most 500 features, at most 30 classes; no BNG.
2. Not seen before: the name, normalised, is not TabArena's nor in any miter benchmark script of the
   directory it runs in (3- and 4-tuples), and does not contain such a name of 5+ characters or is
   contained in one (E15's runner, which lives on another branch, is scanned too); its did is not in
   the E13 development or confirmation pools nor in E15's set (SEEN_DIDS).
3. One per family: names that share their first token (split on '-' and '_') keep the lowest did.
4. A single default target; classification if nominal, otherwise regression (finite target).
5. After the shared loader (at most 25,000 rows), the 5 CV folds of `_split_cv` can be built and the
   training part of the first fold has at least one numeric feature.
6. Strata by task kind: binary (clf), multiclass (mc), regression (reg).
7. Order: candidates (after rules 1-4) in a random order with seed 16; 20 per stratum.

Run from the benchmarks/ directory of branch exp/e13 (it holds every earlier benchmark script):
    python /path/to/select_e15_set.py out.json
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import openml
from bench_exp_external_holdout import _norm_name, _split_cv, load_dataset
from select_e7_control_set import seen_names

QUOTA = 20
SEED = 16
SEEN_DIDS = set([152, 225, 227, 308, 311, 312, 405, 529, 666, 703, 1050, 1120, 1430, 1444, 1466, 1496, 1507, 1585, 4154, 40922, 41704, 42344, 43180, 44269, 44793, 45037, 45081, 45108, 45711, 45744, 46167, 46280, 46288, 46442, 46663, 46677, 46726, 46787, 47107, 47152, 3, 6, 11, 12, 14, 15, 23, 28, 29, 32, 38, 44, 50, 54, 151, 154, 155, 181, 182, 184, 188, 279, 307, 310, 316, 344, 378, 416, 458, 469, 470, 473, 482, 488, 531, 534, 546, 550, 563, 565, 566, 679, 981, 987, 993, 1037, 1040, 1056, 1063, 1067, 1068, 1069, 1114, 1116, 1169, 1235, 1414, 1459, 1462, 1475, 1480, 1483, 1486, 1487, 1489, 1497, 1501, 1510, 1515, 1548, 4534, 4538, 4552, 6331, 6332, 23381, 23513, 40474, 40498, 40499, 40536, 40670, 40685, 40708, 40900, 40910, 40923, 40945, 40966, 40975, 40981, 40982, 40983, 40984, 40994, 40997, 41021, 41143, 41144, 41145, 41146, 41150, 41160, 41164, 41166, 41168, 41187, 41275, 41539, 41540, 41700, 41972, 41980, 42125, 42130, 42132, 42160, 42206, 42252, 42396, 42545, 42563, 42571, 42680, 42705, 42724, 42730, 42734, 42738, 43071, 43090, 43551, 44055, 44056, 44068, 44069, 44448, 44513, 44758, 44958, 44960, 44962, 44965, 44966, 44967, 44969, 44973, 44974, 44975, 44976, 44978, 44980, 44981, 44987, 44989, 44992, 44994, 45012, 45035, 45038, 45039, 45041, 45043, 45080, 45402, 45579, 46116, 46147, 46153, 46161, 46173, 46281, 46289, 46297, 46369, 46372, 46382, 46481, 46568, 46654, 46730, 46946, 47158, 47176, 47245, 47287])
TUPLE4 = re.compile(r'\(\s*"(?:reg|clf|mc)"\s*,\s*"([^"]+)"\s*,\s*\d+\s*,\s*"[A-Z]"\s*\)')


def _family(name: str) -> str:
    return re.split(r"[-_]", name.lower())[0]


def _auto_switches(v: np.ndarray) -> bool:
    """True if miter's quantizer="auto" would use quantile codes for this column (quantizer.cpp)."""
    v = np.sort(v[np.isfinite(v)].astype(np.float64))
    if len(v) < 64:
        return False
    lo, hi = np.quantile(v, 0.0001), np.quantile(v, 0.9999)
    if hi == lo:
        lo, hi = v[0], v[-1]
    if hi <= lo:
        return False
    scale = 65534.0 / (hi - lo)
    q = np.quantile(v, np.arange(17) / 16.0)
    codes = np.clip(np.rint((q - lo) * scale), 0, 65534)
    spans = [codes[s] - codes[s - 1] for s in range(1, 17) if q[s] > q[s - 1]]
    return bool(spans) and min(spans) < 32


def main(out_path: str) -> None:
    seen = seen_names()
    for path in glob.glob("bench_*.py") + [str(Path(__file__).resolve().parent / "bench_exp_e15.py")]:
        with open(path) as f:
            seen.update(_norm_name(m.group(1)) for m in TUPLE4.finditer(f.read()))
    long_seen = [s for s in seen if len(s) >= 5]
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds[(ds.NumberOfInstances >= 500) & (ds.NumberOfInstances <= 2_000_000) & (ds.NumberOfFeatures <= 500)]
    ds = ds[~(ds.NumberOfClasses > 30)]
    rows = []
    for _, r in ds.sort_values("did").iterrows():
        norm = _norm_name(r["name"])
        if (int(r.did) in SEEN_DIDS or norm in seen or r["name"].startswith("BNG")
                or any(s in norm or norm in s for s in long_seen)):
            continue
        rows.append({"did": int(r.did), "name": r["name"], "family": _family(r["name"])})
    by_family: dict[str, dict] = {}
    for row in rows:
        by_family.setdefault(row["family"], row)
    cands = sorted(by_family.values(), key=lambda x: x["did"])
    order = np.random.default_rng(SEED).permutation(len(cands))
    chosen: dict[str, list[dict]] = {"clf": [], "mc": [], "reg": []}
    rejected = []
    for i in order:
        if all(len(v) >= QUOTA for v in chosen.values()):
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
            if len(chosen[kind]) >= QUOTA:
                rejected.append({**row, "why": f"stratum {kind} full"})
                continue
            X, y, cat_cols, _, _ = load_dataset(kind, row["did"])
            if kind == "reg" and not np.all(np.isfinite(y.astype(float))):
                rejected.append({**row, "why": "target not finite"})
                continue
            k = int(len(np.unique(y))) if kind != "reg" else 0
            if k > 30:
                rejected.append({**row, "why": f"{k} classes"})
                continue
            a = _split_cv(kind, X, y)[0][0]
            num = [c for c in X.columns if c not in cat_cols]
            if not num:
                rejected.append({**row, "why": "no numeric feature"})
                continue
            s = kind
            if len(chosen[s]) >= QUOTA:
                rejected.append({**row, "why": f"stratum {s} full"})
                continue
            Xa = X.iloc[a]
            n_auto = sum(_auto_switches(Xa[c].to_numpy(dtype=np.float64, na_value=np.nan)) for c in num)
            if len(chosen[s]) >= QUOTA:
                rejected.append({**row, "why": f"stratum {s} full"})
                continue
            chosen[s].append({**row, "kind": kind, "stratum": s, "n": len(X), "n_train": len(a),
                              "p_num": len(num), "p_cat": len(cat_cols), "n_classes": k, "n_auto": int(n_auto)})
            print("OK", s, chosen[s][-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen, "rejected": rejected}, f, indent=1)
    print({s: len(v) for s, v in chosen.items()}, f"{len(rejected)} rejected")


if __name__ == "__main__":
    main(sys.argv[1])
