"""Selects the E17 confirmation set by fixed rules (exp_e17_auto_dataset_prereg.md); nothing is picked by hand.

Rules:
1. Active OpenML dataset, 300 <= n <= 2,000,000 rows, at most 2000 features, at most 30 classes; no BNG.
2. Not seen before: the name, normalised, is not TabArena's nor in any miter benchmark script of the
   directory it runs in (3- and 4-tuples), and does not contain such a name of 5+ characters or is
   contained in one (the runners of E15 and E16, on branch feat/adaptive-es, are scanned too); its
   did is not in the E13 development or confirmation pools nor in E15's or E16's sets (SEEN_DIDS);
   its family (rule 3) is not the family of any dataset in those scripts.
3. One per family: names that share their first token (split on '-' and '_', digits removed) keep the
   lowest did.
4. A single default target; classification if nominal, otherwise regression (finite target).
5. After the shared loader (at most 25,000 rows), the 5 CV folds of `_split_cv` can be built and the
   training part of the first fold has at least one numeric feature.
6. Strata, from that training part, by the rule under test (`_auto_dataset_fires`, the rule of
   src/data/dataset.cpp re-implemented): H, the median numeric feature has log1p(excess kurtosis)
   >= 3; N, it has not.
7. Order: candidates (after rules 1-4) in a random order with seed 17; 30 per stratum.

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

QUOTA = 30
SEED = 17
SEEN_DIDS = set([152, 225, 227, 308, 311, 312, 405, 529, 666, 703, 1050, 1120, 1430, 1444, 1466, 1496, 1507, 1585, 4154, 40922, 41704, 42344, 43180, 44269, 44793, 45037, 45081, 45108, 45711, 45744, 46167, 46280, 46288, 46442, 46663, 46677, 46726, 46787, 47107, 47152, 60, 149, 150, 153, 161, 185, 377, 451, 454, 558, 1443, 1451, 1453, 1471, 1503, 1509, 1547, 1584, 1589, 40713, 40999, 41082, 41506, 42183, 42468, 43078, 43255, 43440, 43889, 43963, 44382, 44488, 44514, 44683, 44698, 44753, 45547, 45548, 45549, 45717, 45718, 45927, 46142, 46145, 46149, 46283, 46505, 46507, 46567, 46630, 46672, 46682, 46691, 46695, 46772, 46944, 47151, 47177, 47588, 48248, 3, 6, 11, 12, 14, 15, 23, 28, 29, 32, 38, 44, 50, 54, 151, 154, 155, 181, 182, 184, 188, 279, 307, 310, 316, 344, 378, 416, 458, 469, 470, 473, 482, 488, 531, 534, 546, 550, 563, 565, 566, 679, 981, 987, 993, 1037, 1040, 1056, 1063, 1067, 1068, 1069, 1114, 1116, 1169, 1235, 1414, 1459, 1462, 1475, 1480, 1483, 1486, 1487, 1489, 1497, 1501, 1510, 1515, 1548, 4534, 4538, 4552, 6331, 6332, 23381, 23513, 40474, 40498, 40499, 40536, 40670, 40685, 40708, 40900, 40910, 40923, 40945, 40966, 40975, 40981, 40982, 40983, 40984, 40994, 40997, 41021, 41143, 41144, 41145, 41146, 41150, 41160, 41164, 41166, 41168, 41187, 41275, 41539, 41540, 41700, 41972, 41980, 42125, 42130, 42132, 42160, 42206, 42252, 42396, 42545, 42563, 42571, 42680, 42705, 42724, 42730, 42734, 42738, 43071, 43090, 43551, 44055, 44056, 44068, 44069, 44448, 44513, 44758, 44958, 44960, 44962, 44965, 44966, 44967, 44969, 44973, 44974, 44975, 44976, 44978, 44980, 44981, 44987, 44989, 44992, 44994, 45012, 45035, 45038, 45039, 45041, 45043, 45080, 45402, 45579, 46116, 46147, 46153, 46161, 46173, 46281, 46289, 46297, 46369, 46372, 46382, 46481, 46568, 46654, 46730, 46946, 47158, 47176, 47245, 47287])
TUPLE4 = re.compile(r'\(\s*"(?:reg|clf|mc)"\s*,\s*"([^"]+)"\s*,\s*\d+\s*,\s*"[A-Za-z0-9_]+"\s*\)')


def _family(name: str) -> str:
    """First token of the name without digits, so numbered subsamples (a3a ... a8a, w1a ... w8a,
    aztrees3/4) are one family."""
    return re.sub(r"\d+", "", re.split(r"[-_]", name.lower())[0]) or name.lower()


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


def _excess_kurtosis(v: np.ndarray) -> float:
    """As src/data/dataset.cpp: population moments over finite values; 0 below 64 values or constant."""
    v = v[np.isfinite(v)].astype(np.float64)
    if len(v) < 64 or not v.max() > v.min():
        return 0.0
    d = (v - v.mean()) ** 2
    m2, m4 = d.mean(), (d * d).mean()
    return float(m4 / (m2 * m2) - 3.0) if m2 > 0 else 0.0


def _median_log_kurtosis(Xa, num: list[str]) -> float:
    lk = [np.log1p(max(_excess_kurtosis(Xa[c].to_numpy(dtype=np.float64, na_value=np.nan)), 0.0)) for c in num]
    return float(np.median(lk)) if lk else 0.0


def main(out_path: str) -> None:
    seen = seen_names()
    here = Path(__file__).resolve().parent
    for path in glob.glob("bench_*.py") + [str(here / "bench_exp_e15.py"), str(here / "bench_exp_e16.py")]:
        with open(path) as f:
            seen.update(_norm_name(m.group(1)) for m in TUPLE4.finditer(f.read()))
    long_seen = [s for s in seen if len(s) >= 5]
    raw3 = re.compile(r'\(\s*"(?:reg|clf|mc|bin|multi)"\s*,\s*"([^"]+)"\s*,\s*\d+')
    seen_fam = set()
    for path in glob.glob("bench_*.py") + [str(here / "bench_exp_e15.py"), str(here / "bench_exp_e16.py")]:
        with open(path) as f:
            seen_fam.update(_family(m.group(1)) for m in raw3.finditer(f.read()))
    ds = openml.datasets.list_datasets(output_format="dataframe", status="active")
    ds = ds[(ds.NumberOfInstances >= 300) & (ds.NumberOfInstances <= 2_000_000) & (ds.NumberOfFeatures <= 2000)]
    ds = ds[~(ds.NumberOfClasses > 30)]
    rows = []
    for _, r in ds.sort_values("did").iterrows():
        norm = _norm_name(r["name"])
        if (int(r.did) in SEEN_DIDS or norm in seen or r["name"].startswith("BNG") or _family(r["name"]) in seen_fam
                or any(s in norm or norm in s for s in long_seen)):
            continue
        rows.append({"did": int(r.did), "name": r["name"], "family": _family(r["name"])})
    by_family: dict[str, dict] = {}
    for row in rows:
        by_family.setdefault(row["family"], row)
    cands = sorted(by_family.values(), key=lambda x: x["did"])
    order = np.random.default_rng(SEED).permutation(len(cands))
    chosen: dict[str, list[dict]] = {"H": [], "N": []}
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
            Xa = X.iloc[a]
            n_auto = sum(_auto_switches(Xa[c].to_numpy(dtype=np.float64, na_value=np.nan)) for c in num)
            med_lk = _median_log_kurtosis(Xa, num)
            s = "H" if med_lk >= 3.0 else "N"
            if len(chosen[s]) >= QUOTA:
                rejected.append({**row, "why": f"stratum {s} full"})
                continue
            chosen[s].append({**row, "kind": kind, "stratum": s, "n": len(X), "n_train": len(a),
                              "p_num": len(num), "p_cat": len(cat_cols), "n_classes": k, "n_auto": int(n_auto), "med_log_kurtosis": round(med_lk, 3)})
            print("OK", s, chosen[s][-1], flush=True)
        except Exception as e:  # noqa: BLE001 (any failure to load rejects the dataset)
            rejected.append({**row, "why": f"{type(e).__name__}: {str(e)[:120]}"})
            print("REJECT", rejected[-1], flush=True)
    with open(out_path, "w") as f:
        json.dump({"chosen": chosen, "rejected": rejected}, f, indent=1)
    print({s: len(v) for s, v in chosen.items()}, f"{len(rejected)} rejected")


if __name__ == "__main__":
    main(sys.argv[1])
