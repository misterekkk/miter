"""E27 confirmation set (owner, 2026-12-02: option (a), a new selection): binary, multiclass and regression datasets from OpenML, PMLB and UCI,
chosen by rule, with quotas by task type and size.

Rules (nothing hand-picked):
1. **Sources.**
   - OpenML: active datasets with a Supervised Classification or Regression Task, using the
     lowest tid's target.
   - PMLB: `df_summary`, classification and regression.
   - UCI: datasets importable in Python whose tasks include Classification (else Regression).
   - Loading and checks: `e26_sources.load`.
   - Synthetic generators are left out: PMLB's toys (as in E24a), Friedman `fri_*`, and `BNG*`.
2. **Two tiers of "seen"** (owner, 2026-12-02: reusing old datasets is acceptable when fresh ones
   run out).
   - **Hard-excluded:** never chosen, by did, normalised name, family, long-name containment and
     data fingerprint:
     - E27's development set, which is E26's (E25's dev and confirmation sets, E24a's stage-1 set;
       E25 also tested depth rules);
     - E26's confirmation set (`e26_set.json`): E26 confirms on it, and if E26 passes, E27's
       `BASE` contains what was chosen there;
     - E8's sets (`e26_e10_sets.json`): E8 tested depth rules (`DEPTH_T1000`), and E10 used them
       for random_strength;
     - BeyondArena (all 142 datasets) and TabArena: these are stage 3's gates.
   - **Tier 1, fresh:** not in E24a's seen lists either. These are the E7-E25 benchmark lists,
     E24's set, E12, E25's pools and E24a's set.
   - **Tier 2, reused:** seen in an earlier experiment (E7-E24) but not hard-excluded. OpenML
     only, since the seen lists hold OpenML ids.
   - Candidates are de-duplicated across sources by family; the first source in the order OpenML,
     PMLB, UCI keeps a family.
3. **Fingerprint rule** (E24a's): classes within 1 (regression counts as k = -1), source rows
   within max(2, 2%), features within 2.
   - A match with a hard-excluded dataset rejects the candidate.
   - A tier-1 candidate that matches an old-seen dataset is an alias of it, so it may only be used
     in pass 2.
   - A match with an already chosen dataset rejects the candidate as a duplicate.
4. **Strata.** Rows after the cap: 150-500, 501-1000, 1001-10,000, > 10,000.
5. **Quotas** (`QUOTA`), per task type and stratum: binary and regression 6/6/4/3, multiclass
   3/3/2/2; 48 in all.
6. **Order.**
   - One random order (seed 27) over tier 1, then one over tier 2.
   - Pass 1 fills the quotas from tier 1.
   - Pass 2 fills what is left from tier 2.
   - A dataset is loaded only when its quota still has room; metadata pre-filters (type, rows)
     skip the rest.
   - Shortfalls are reported, not filled by hand.

    python select_e27_set.py e27_set.json            # full selection (downloads)
    python select_e27_set.py e27_set.json --dry-run  # metadata only: candidate counts
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from bench_exp_external_holdout import EXCLUDED_NAMES, _norm_name, _split_cv
from e22_loader import _e22_openml_cache
from e24a_sources import uci_list, uci_meta
from e26_sources import MAX_FEATURES, MAX_ROWS, MIN_ROWS, load
from select_e7_control_set import seen_names
from select_e24_set import _collect_clf_task_map, _family

HERE = Path(__file__).resolve().parent
SEED = 27
STRATA = ("150-500", "501-1000", "1001-10k", ">10k")
QUOTA = {
    "clf": dict(zip(STRATA, (6, 6, 4, 3), strict=False)),
    "reg": dict(zip(STRATA, (6, 6, 4, 3), strict=False)),
    "mc": dict(zip(STRATA, (3, 3, 2, 2), strict=False)),
}
PMLB_TOYS = ("gametes", "hillvalley", "led7", "led24", "parity5", "mux6", "xd6", "threeof9", "tokyo1",
             "fri", "bng")


def _stratum(n: int) -> str:
    return "150-500" if n <= 500 else "501-1000" if n <= 1000 else "1001-10k" if n <= 10_000 else ">10k"


def _pmlb_name(name: str) -> str:
    return re.sub(r"^\d+_", "", name)


class Seen:
    """A list of seen datasets: dids, normalised names, long names (containment) and families."""

    def __init__(self, dids: set[int], names: list[str]) -> None:
        self.dids = set(dids)
        self.norms = {_norm_name(n) for n in names}
        self.long = [x for x in self.norms if len(x) >= 5]
        self.fams = {_family(n) for n in names}

    def has(self, did: int, name: str) -> bool:
        norm = _norm_name(name)
        if did in self.dids or norm in self.norms or name.startswith("BNG"):
            return True
        if _family(name) in self.fams:
            return True
        return any(s in norm or norm in s for s in self.long)


def _hard() -> tuple[Seen, list[tuple[str, dict]]]:
    """Hard-excluded datasets, and the dev and E26-confirmation rows (for fingerprints)."""
    dev = json.loads((HERE / "e26_dev_set.json").read_text())["chosen"]
    e26c = json.loads((HERE / "e26_set.json").read_text())["chosen"]
    e10 = json.loads((HERE / "e26_e10_sets.json").read_text())["datasets"]
    ba = json.loads((HERE / "e24_seen.json").read_text())["beyondarena_names"]
    dids = {int(r["row"]["did"]) for r in dev + e26c if "did" in r["row"]} | {int(r["did"]) for r in e10}
    names = ([r["name"] for r in dev] + [r["name"] for r in e26c] + [r["name"] for r in e10] + list(ba)
             + list(EXCLUDED_NAMES))
    return Seen(dids, names), [(r["kind"], r["row"]) for r in dev] + [("e26c", r["row"]) for r in e26c]


def _old() -> Seen:
    """E24a's seen lists (E7-E25 benchmark lists, E24's set, E12, E25's pools) plus E24a's set."""
    from bench_exp_e24_dev import E12_DATASETS

    s = json.loads((HERE / "e24_seen.json").read_text())
    e24 = json.loads((HERE / "e24_set.json").read_text())["chosen"]
    dids = {int(d) for d in s["dids"]} | {int(r["did"]) for r in e24} | {d for _, d in E12_DATASETS}
    names = [str(n) for n in s["names"]] + [r["name"] for r in e24] + [n for n, _ in E12_DATASETS]
    for f in ("e25_dev_pool.json", "e25_set.json", "e25_dev_set.json"):
        d = json.loads((HERE / f).read_text())
        rows = d["chosen"] if isinstance(d, dict) else d
        dids |= {int(r["did"]) for r in rows}
        names += [r["name"] for r in rows]
    names += [r["name"] for r in json.loads((HERE / "e24a_set.json").read_text())["chosen"]]
    seen = Seen(dids, names)
    seen.norms |= seen_names()
    return seen


def _fp_match(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    (n1, p1, k1), (n2, p2, k2) = a, b
    return abs(k1 - k2) <= 1 and abs(n1 - n2) <= max(2, 0.02 * max(n1, n2)) and abs(p1 - p2) <= 2


def _openml_meta() -> pd.DataFrame:
    import openml

    with _e22_openml_cache():
        return openml.datasets.list_datasets(output_format="dataframe", status="all")


def _meta_prints(meta: pd.DataFrame, dids: set[int]) -> list[tuple[int, int, int]]:
    m = meta[meta.did.isin(list(dids))]
    out = []
    for r in m.itertuples():
        k = int(r.NumberOfClasses) if pd.notna(r.NumberOfClasses) and r.NumberOfClasses >= 2 else -1
        out.append((int(r.NumberOfInstances), int(r.NumberOfFeatures) - 1, k))
    return out


def _prints(meta: pd.DataFrame, hard: Seen, dev_rows: list[tuple[str, dict]], old: Seen):
    hard_fp = _meta_prints(meta, hard.dids)
    hard_fp += [(int(r["n"]), int(r["p"]), int(r["k"])) for r in
                json.loads((HERE / "beyondarena_fingerprints.json").read_text())]
    hard_fp += [(int(r["n_meta"]), int(r["p"]), int(r["k"])) for kind, r in dev_rows if kind == "mc"]
    hard_fp += [tuple(int(v) for v in r["fp"]) for kind, r in dev_rows if kind == "e26c"]
    old_fp = _meta_prints(meta, old.dids - hard.dids)
    old_fp += [(int(r["n_openml"]), int(r["p"]), int(r["n_classes"])) for r in
               json.loads((HERE / "e24_set.json").read_text())["chosen"]]
    return hard_fp, old_fp


def _reg_task_map() -> dict[int, tuple[int, str]]:
    import openml

    with _e22_openml_cache():
        t = openml.tasks.list_tasks(task_type=openml.tasks.TaskType.SUPERVISED_REGRESSION,
                                    output_format="dataframe")
    out: dict[int, tuple[int, str]] = {}
    for _, tr in t.sort_values("tid").iterrows():
        tgt = tr.get("target_feature", None)
        if not tgt or str(tgt) == "nan":
            continue
        did = int(tr["did"])
        if did not in out or int(tr["tid"]) < out[did][0]:
            out[did] = (int(tr["tid"]), str(tgt))
    return out


def _candidates(meta: pd.DataFrame, hard: Seen, old: Seen) -> list[dict]:
    import pmlb

    out: list[dict] = []
    taken: set[str] = set()

    def add(row: dict, name: str, did: int = -1) -> None:
        fam = _family(name)
        if fam in taken or hard.has(did, name):
            return
        tier = 2 if old.has(did, name) else 1
        if tier == 2 and row["source"] != "openml":
            return  # tier 2 is OpenML only
        taken.add(fam)
        out.append({**row, "tier": tier})

    # OpenML
    clf_t, reg_t = _collect_clf_task_map(), _reg_task_map()
    ds = meta[(meta.status == "active") & (meta.NumberOfInstances >= MIN_ROWS)
              & (meta.NumberOfFeatures <= MAX_FEATURES + 1) & ~(meta.NumberOfNumericFeatures < 2)]
    for _, r in ds.sort_values("did").iterrows():
        did, k = int(r["did"]), r["NumberOfClasses"]
        name = str(r["name"])
        if did in clf_t and pd.notna(k) and 2 <= k <= 30:
            add({"source": "openml", "did": did, "target": clf_t[did][1], "name": name, "want": "cls",
                 "kind_meta": "clf" if k == 2 else "mc", "n_meta": int(r["NumberOfInstances"])}, name, did)
        elif did in reg_t and not (pd.notna(k) and k >= 2):
            add({"source": "openml", "did": did, "target": reg_t[did][1], "name": name, "want": "reg",
                 "kind_meta": "reg", "n_meta": int(r["NumberOfInstances"])}, name, did)
    # PMLB
    sm = pmlb.dataset_lists.df_summary
    sm = sm[(sm.n_instances >= MIN_ROWS) & (sm.n_features <= MAX_FEATURES)]
    for _, r in sm.sort_values("dataset").iterrows():
        nm = _pmlb_name(str(r["dataset"]))
        if _norm_name(nm).startswith(PMLB_TOYS):
            continue
        if r["task"] == "classification" and 2 <= r["n_classes"] <= 30:
            kind = "clf" if r["n_classes"] == 2 else "mc"
            add({"source": "pmlb", "name": str(r["dataset"]), "want": "cls", "kind_meta": kind,
                 "n_meta": int(r["n_instances"])}, nm)
        elif r["task"] == "regression":
            add({"source": "pmlb", "name": str(r["dataset"]), "want": "reg", "kind_meta": "reg",
                 "n_meta": int(r["n_instances"])}, nm)
    # UCI
    for u in sorted(uci_list(), key=lambda x: int(x["id"])):
        try:
            m = uci_meta(int(u["id"]))
        except Exception:  # noqa: BLE001 (metadata unavailable: skip)
            continue
        tasks = " ".join(m.get("tasks") or []).lower()
        n = int(m.get("num_instances") or 0)
        if n < MIN_ROWS or int(m.get("num_features") or 0) > MAX_FEATURES:
            continue
        if "classification" in tasks:
            add({"source": "uci", "uci_id": int(u["id"]), "name": str(u["name"]), "want": "cls",
                 "kind_meta": None, "n_meta": n}, str(u["name"]))
        elif "regression" in tasks:
            add({"source": "uci", "uci_id": int(u["id"]), "name": str(u["name"]), "want": "reg",
                 "kind_meta": "reg", "n_meta": n}, str(u["name"]))
    return out


def main(out_path: str, dry_run: bool) -> None:
    meta = _openml_meta()
    hard, dev_rows = _hard()
    old = _old()
    cands = _candidates(meta, hard, old)
    rng = np.random.default_rng(SEED)
    t1 = [c for c in cands if c["tier"] == 1]
    t2 = [c for c in cands if c["tier"] == 2]
    t1 = [t1[int(i)] for i in rng.permutation(len(t1))]
    t2 = [t2[int(i)] for i in rng.permutation(len(t2))]
    df = pd.DataFrame(cands)
    df["stratum_meta"] = df.n_meta.clip(upper=MAX_ROWS).map(_stratum)
    print(f"{len(cands)} candidates after the hard exclusions and family rule")
    print(df.groupby(["tier", "source"]).size().unstack(fill_value=0).to_string())
    print(df.groupby(["tier", df.kind_meta.fillna("cls?"), "stratum_meta"]).size()
          .unstack(fill_value=0).reindex(columns=list(STRATA), fill_value=0).to_string())
    if dry_run:
        return

    hard_fp, old_fp = _prints(meta, hard, dev_rows, old)
    chosen: list[dict] = []
    rejected: list[dict] = []
    cache: dict[str, dict | Exception] = {}

    def key(r: dict) -> str:
        return f"{r['source']}:{r.get('did', r.get('uci_id', r.get('name')))}"

    def room(kind: str, stratum: str) -> bool:
        return sum(1 for c in chosen if c["kind"] == kind and c["stratum"] == stratum) < QUOTA[kind][stratum]

    def meta_room(r: dict) -> bool:
        st = _stratum(min(r["n_meta"], MAX_ROWS))
        kinds = [r["kind_meta"]] if r["kind_meta"] else ["clf", "mc"]
        return any(room(k, st) for k in kinds)

    def get(r: dict, pass_no: int) -> dict | None:
        k_ = key(r)
        if k_ not in cache:
            try:
                X, y, kind = load(r)
                k = -1 if kind == "reg" else int(len(np.unique(y)))
                fp = (int(r["n_meta"]), int(X.shape[1]), k)
                if any(_fp_match(fp, q) for q in hard_fp):
                    raise ValueError(f"fingerprint {fp} matches a hard-excluded dataset")
                _split_cv("reg" if kind == "reg" else "clf", X, y)
                cache[k_] = {**r, "kind": kind, "n": int(len(X)), "p": int(X.shape[1]), "k": k,
                             "stratum": _stratum(len(X)), "fp": fp,
                             "old_alias": any(_fp_match(fp, q) for q in old_fp)}
            except Exception as e:  # noqa: BLE001 (any failure rejects the dataset)
                cache[k_] = e
                rejected.append({**r, "why": f"{type(e).__name__}: {str(e)[:120]}"})
        rec = cache[k_]
        if isinstance(rec, Exception):
            return None
        if rec["old_alias"] and pass_no == 1:
            return None  # an alias of an old-seen dataset: tier 2 only
        if any(_fp_match(rec["fp"], c["fp"]) for c in chosen):
            rejected.append({**r, "why": "fingerprint duplicates a chosen dataset"})
            return None
        return rec

    for pass_no, pool in ((1, t1), (2, t2 + [c for c in t1])):
        for r in pool:
            if all(not room(k, s) for k in QUOTA for s in STRATA):
                break
            if any(key(c) == key(r) for c in chosen) or not meta_room(r):
                continue
            rec = get(r, pass_no)
            if rec and room(rec["kind"], rec["stratum"]):
                rec = {**rec, "tier_used": 2 if (rec["tier"] == 2 or rec["old_alias"]) else 1}
                chosen.append(rec)
                print(f"P{pass_no} {rec['kind']:3s} {rec['stratum']:9s} {rec['source']:6s} "
                      f"{rec['name'][:40]:40s} n {rec['n']} p {rec['p']} k {rec['k']}", flush=True)

    for i, c in enumerate(chosen):
        c["idx"] = i
    short = {f"{k} {s}": f"{sum(1 for c in chosen if c['kind'] == k and c['stratum'] == s)}/{q}"
             for k in QUOTA for s, q in QUOTA[k].items()}
    rows = [{"idx": c["idx"], "name": str(c["name"]).strip(), "kind": c["kind"], "loader": "e26",
             "src": f"{c['source']} tier {c['tier_used']}", "row": c} for c in chosen]
    Path(out_path).write_text(json.dumps({"chosen": rows, "rejected": rejected, "quotas": short}, indent=1,
                                         default=str))
    print(f"{len(chosen)} chosen ({sum(1 for c in chosen if c['tier_used'] == 2)} reused), "
          f"{len(rejected)} rejected")
    print("quotas:", short)


if __name__ == "__main__":
    main(sys.argv[1], "--dry-run" in sys.argv)
