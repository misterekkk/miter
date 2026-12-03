"""miter-dev v1: build the fixed development suite and the pilot (notes/METHODOLOGY_v2.md, §2-§3).

    BENCH=<dir with bench_exp_e26.py and the E22-E28 set files> python build_suite.py inventory
    BENCH=... python build_suite.py select

inventory: load every dataset of the E24a-E28 sets once (their loaders, unchanged), record shape,
           type, categorical structure; BeyondArena duplicates are rejected by fingerprint.
select:    pick the suite with a fixed seed, matched to BeyondArena's composition, and the pilot;
           writes miter_dev_v1.json (+ its sha256). v1 is never edited after the freeze.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = Path(os.environ["BENCH"])
sys.path.insert(0, str(BENCH))
SETS = ["e25_dev_set.json", "e25_set.json", "e24a_set.json", "e26_set.json", "e26b_set.json",
        "e27_set.json", "e28_set.json"]
SEED = 20261203
BINS = [(0, 1000, "<=1k"), (1000, 10000, "1k-10k"), (10000, 10**12, ">10k")]
TYPES = {"clf": "binary", "mc": "multiclass", "reg": "regression"}


def _entries() -> list[dict]:
    seen, out = set(), []
    for f in SETS:
        p = BENCH / f
        if not p.exists():
            print("missing set file", f)
            continue
        for r in json.loads(p.read_text())["chosen"]:
            if "row" in r:
                entry = {"row": r["row"], "loader": r.get("loader", "e25"), "kind": r["kind"], "name": r["name"]}
            elif f.startswith("e25"):
                entry = {"row": r, "loader": "e25", "kind": r["kind"], "name": r["name"]}
            elif f.startswith("e24a"):
                entry = {"row": r, "loader": "e24a", "kind": "mc", "name": r["name"]}
            else:
                entry = {"row": r, "loader": r.get("loader", "e26"), "kind": r["kind"], "name": r["name"]}
            key = entry["name"].strip().lower()
            if key in seen:
                continue
            seen.add(key)
            entry["name"] = entry["name"].strip()
            entry["src"] = f
            out.append(entry)
    return out


def cmd_inventory() -> None:
    import bench_exp_e26 as b
    ba = json.loads((BENCH / "beyondarena_fingerprints.json").read_text())
    ba_fp = {(int(d["n"]), int(d["p"]), int(d["k"])) for d in ba}
    rows = []
    for i, e in enumerate(_entries()):
        try:
            X, y, kind = b._load(e)
        except Exception as ex:  # noqa: BLE001
            rows.append({"i": i, "name": e["name"], "kind": e["kind"], "src": e["src"],
                         "error": f"{type(ex).__name__}: {ex}"[:100]})
            print("ERR", e["name"], rows[-1]["error"], flush=True)
            continue
        X = pd.DataFrame(X)
        y = np.asarray(y)
        k = int(len(np.unique(y))) if kind != "reg" else -1
        cats = [c for c in X.columns if str(X[c].dtype) in ("category", "object")]
        lv = [int(X[c].nunique()) for c in cats]
        rows.append({"i": i, "name": e["name"], "kind": kind, "src": e["src"], "n": len(X), "p": X.shape[1], "k": k,
                     "n_cat": len(cats), "max_levels": max(lv) if lv else 0,
                     "missing": round(float(X.isna().mean().mean()), 4),
                     "ba_dup": (len(X), X.shape[1], k) in ba_fp, "error": ""})
        print(i, e["name"], kind, len(X), X.shape[1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "inventory.csv", index=False)
    (HERE / "entries.json").write_text(json.dumps(_entries(), indent=1))


def _bin(n: int) -> str:
    return next(lbl for lo, hi, lbl in BINS if lo < n <= hi)


def cmd_select() -> None:
    """Composition (§3.1): BeyondArena's shares of type x size bin, natural datasets; plus
    subsampled problems (§3.2) from large datasets not used as natural ones; plus the pilot."""
    inv = pd.read_csv(HERE / "inventory.csv")
    inv = inv[(inv.error.isna() | (inv.error == "")) & ~inv.ba_dup.astype(bool)].copy()
    inv["bin"] = inv.n.astype(int).map(_bin)
    entries = {e["name"]: e for e in json.loads((HERE / "entries.json").read_text())}
    ba = pd.read_csv(Path(os.environ["BA_LIST"]))
    ba["bin"] = ba.num_instances.astype(int).map(_bin)
    rng = np.random.default_rng(SEED)
    n_nat = int(os.environ.get("N_NATURAL", 72))
    large_sub = {"clf": 4, "mc": 3, "reg": 4}  # source datasets for subsampled problems
    pilot_src = {"clf": 1, "mc": 1, "reg": 1}
    sizes, test_cap = (500, 1000, 3000), 20000
    chosen, used = [], set()
    # 1) sources for subsampling and the pilot: >= 13k rows (3,000 train + >= 10,000 test)
    for kind in ("clf", "mc", "reg"):
        big = inv[(inv.kind == kind) & (inv.n >= 13000)].sort_values("name")
        order = rng.permutation(len(big))
        picks = big.iloc[order[: pilot_src[kind] + large_sub[kind]]]
        for j, (_, r) in enumerate(picks.iterrows()):
            used.add(r["name"])
            role = "pilot" if j < pilot_src[kind] else "suite"
            for s in ((1000,) if role == "pilot" else sizes):
                chosen.append({"role": role, "form": "sub", "name": r["name"], "kind": kind, "n_src": int(r.n),
                               "n_train": s, "n_test_cap": test_cap, "draws": 3, "entry": entries[r["name"]]})
    # 2) the pilot's large task: one natural > 10k dataset not used above (binary)
    pool = inv[(inv.kind == "clf") & (inv.n > 10000) & ~inv.name.isin(used)].sort_values("name")
    r = pool.iloc[int(rng.integers(len(pool)))]
    chosen.append({"role": "pilot", "form": "natural", "name": r["name"], "kind": "clf", "n_src": int(r.n),
                   "bin": ">10k", "outer_folds": 1, "entry": entries[r["name"]]})
    # 3) natural datasets, quotas = BeyondArena shares
    share = pd.crosstab(ba.problem_type, ba.bin) / len(ba)
    for kind, t in TYPES.items():
        for _, _, b in BINS:
            q = int(round(n_nat * float(share.loc[t, b])))
            pool = inv[(inv.kind == kind) & (inv.bin == b) & ~inv.name.isin(used)].sort_values("name")
            take = pool.iloc[rng.permutation(len(pool))[:q]]
            if len(take) < q:
                print(f"quota short: {kind} {b} wanted {q}, have {len(take)}")
            for _, r in take.iterrows():
                used.add(r["name"])
                chosen.append({"role": "suite", "form": "natural", "name": r["name"], "kind": kind, "n_src": int(r.n),
                               "bin": b, "outer_folds": 3, "entry": entries[r["name"]]})
    for i, c in enumerate(chosen):
        c["pid"] = i
    out = {"version": "miter-dev v1", "seed": SEED, "sizes": sizes, "test_cap": test_cap, "problems": chosen}
    txt = json.dumps(out, indent=1, sort_keys=True)
    (HERE / "miter_dev_v1.json").write_text(txt)
    (HERE / "miter_dev_v1.sha256").write_text(hashlib.sha256(txt.encode()).hexdigest() + "  miter_dev_v1.json\n")
    df = pd.DataFrame([{k: v for k, v in c.items() if k != "entry"} for c in chosen])
    df.to_csv(HERE / "miter_dev_v1.csv", index=False)
    s = df[df.role == "suite"]
    print("suite problems:", len(s), "(natural", int((s.form == "natural").sum()), ", subsampled",
          int((s.form == "sub").sum()), ")")
    print(pd.crosstab(s.kind, s.form.where(s.form == "sub", s["bin"])))
    print("pilot:\n", df[df.role == "pilot"][["name", "kind", "form", "n_src", "n_train"]].to_string())


if __name__ == "__main__":
    {"inventory": cmd_inventory, "select": cmd_select}[sys.argv[1]]()
