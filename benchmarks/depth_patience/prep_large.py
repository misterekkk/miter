"""Large confirmation set C_L of task DP (PREREG §2.2): select by the frozen rule and freeze the data.

    python prep_large.py select OUTDIR      # writes OUTDIR/selection.json (the rule applied to OpenML's listing)
    python prep_large.py freeze OUTDIR      # downloads the selected datasets and writes the frozen files

Layout = the speed set's (bench/speed-set benchmarks/speed_set/prep_data.py, same seed and convention):
rows shuffled once with default_rng(20261204); first 50,000 = test; the next min(rest, 1,000,000) rows = the
pool; size n = the first n pool rows (nested); validation = positions pos % 10 == 9 within the first n.
Sizes used by DP: 50k and 200k. Files OUTDIR/<name>/{test,pool}.parquet + OUTDIR/manifest.json (sha256).

Selection rule (frozen in the prereg):
  binary / regression: the members of the OpenML AutoML-benchmark suites 271 (classification) and 269
    (regression) with >= 250,000 rows, <= 200 features, <= 20 classes, not excluded (below); by OpenML id
    ascending: the first binary, the first regression, then the next eligible one of either type.
  multiclass: suite 271 has none eligible, so: OpenML active datasets with 3..20 classes, >= 250,000 rows,
    <= 200 features, by id ascending, the first one that is real (not generated / synthetic / a combination
    of other datasets), has IID rows, a target that is not a known deterministic function of the features,
    really has >= 3 labelled classes, and is not excluded. The verdict per skipped id is recorded below.
  excluded: TabArena (curated + v0.1 metadata), BeyondArena metadata, the miter-dev inventory, the speed set
    and its source families (airlines, Higgs, covertype, nyc-taxi, pm10), by name (case-insensitive).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED, N_TEST, CAP, ROW_GROUP = 20261204, 50_000, 1_000_000, 10_000
SIZES = [50_000, 200_000]
MIN_ROWS, MAX_FEAT, MAX_K = 250_000, 200, 20
FAMILIES = ("airline", "higgs", "covertype", "covtype", "taxi", "pm10")

# multiclass candidates skipped by the rule (id ascending), with the reason; checked 2026-12-04
MC_SKIPPED = {
    149: "CovPokElec: a combination of covertype, poker-hand and electricity (derived; contains covertype)",
    150: "covertype: speed set",
    154: "LED(50000): generated",
    155: "pokerhand: the class is a deterministic function of the five cards",
    156: "RandomRBF: generated", 157: "RandomRBF: generated", 158: "RandomRBF: generated",
    159: "RandomRBF: generated", 160: "RandomRBF: generated",
    1226: "Click_prediction_small v7: binary click target plus unlabeled rows (not >= 3 classes)",
    1503: "spoken-arabic-digit: rows are frames of the same utterances (not IID)",
    1567: "poker-hand: deterministic target", 1569: "poker-hand: deterministic target",
    1596: "covertype: speed set",
    42132: "Traffic_violations: in the miter-dev inventory",
}
MC_CHOSEN = 42468  # hls4ml_lhc_jets_hlf: the first id that passes


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def excluded_names():
    tabarena = Path(os.environ["TABARENA_META"])  # .../tabarena/benchmark/task/metadata
    names = set()
    for f in [tabarena / "data/curated_tabarena_dataset_metadata.csv",
              tabarena / "sources/data/TabArena-v0.1_tasks_metadata.csv",
              tabarena / "sources/data/BeyondArena_tasks_metadata.csv"]:
        d = pd.read_csv(f)
        for c in ("dataset_name", "openml_dataset_name", "name"):
            if c in d:
                names |= {str(v).strip().lower() for v in d[c].dropna()}
    inv = pd.read_csv(os.environ["MITER_DEV_INVENTORY"])
    names |= {str(v).strip().lower() for v in inv.name}
    return names


def is_excluded(name, names):
    n = name.strip().lower()
    return n in names or n.replace("-", "_") in names or any(f in n for f in FAMILIES)


def cmd_select(out):
    import openml
    names = excluded_names()
    rows = []
    for sid in (271, 269):
        s = openml.study.get_suite(sid)
        d = openml.datasets.list_datasets(data_id=s.data, output_format="dataframe")
        rows.append(d)
    d = pd.concat(rows).drop_duplicates("did").sort_values("did")
    d = d[(d.NumberOfInstances >= MIN_ROWS) & (d.NumberOfFeatures <= MAX_FEAT + 1)]
    log, chosen = [], {}
    for _, r in d.iterrows():
        k = int(r.NumberOfClasses) if r.NumberOfClasses == r.NumberOfClasses else 0
        kind = "reg" if k == 0 else ("bin" if k == 2 else "mc")
        why = ("excluded" if is_excluded(r["name"], names) else
               "too many classes" if k > MAX_K else "eligible")
        log.append(dict(did=int(r.did), name=r["name"], kind=kind, rows=int(r.NumberOfInstances), verdict=why))
    elig = [x for x in log if x["verdict"] == "eligible" and x["kind"] in ("bin", "reg")]
    for kind in ("bin", "reg"):
        first = next(x for x in elig if x["kind"] == kind)
        chosen[first["name"]] = first
    nxt = next(x for x in elig if x["name"] not in chosen)
    chosen[nxt["name"]] = nxt
    mc = openml.datasets.list_datasets(data_id=[MC_CHOSEN], output_format="dataframe").iloc[0]
    chosen[mc["name"]] = dict(did=MC_CHOSEN, name=mc["name"], kind="mc", rows=int(mc.NumberOfInstances),
                              verdict="eligible (multiclass fallback rule)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(dict(suite_log=log, mc_skipped=MC_SKIPPED, chosen=chosen), indent=1))
    for x in chosen.values():
        print(x)


def clean(X):
    for c in X.columns:
        if str(X[c].dtype) in ("object", "string", "str", "bool") or isinstance(X[c].dtype, pd.CategoricalDtype):
            X[c] = pd.Categorical(X[c].astype(str))
    return X


def cmd_freeze(out):
    import openml
    sel = json.loads((out / "selection.json").read_text())["chosen"]
    mf = out / "manifest.json"
    man = json.loads(mf.read_text()) if mf.exists() else {"version": "DP-CL1", "datasets": {}}
    for x in sel.values():
        name = x["name"].lower().replace("-", "_")
        if name in man["datasets"]:
            continue
        try:
            ds = openml.datasets.get_dataset(x["did"], download_data=True, download_qualities=False,
                                             download_features_meta_data=False)
            X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
            fmt = "parquet"
        except Exception as e:  # noqa: BLE001  2026-12-04: albert's parquet is served truncated (17 MiB)
            print(f"{x['name']}: parquet unreadable ({type(e).__name__}); using the ARFF file", flush=True)
            for p in Path(openml.config.get_cache_directory()).glob(f"datasets/{x['did']}/*.pq"):
                p.unlink()
            os.environ["OPENML_SKIP_PARQUET"] = "true"
            ds = openml.datasets.get_dataset(x["did"], download_data=True, download_qualities=False,
                                             download_features_meta_data=False)
            X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
            os.environ.pop("OPENML_SKIP_PARQUET")
            fmt = "arff"
        target = ds.default_target_attribute
        ignore = [c for c in (ds.ignore_attribute or []) if c in X.columns]
        rid = [ds.row_id_attribute] if ds.row_id_attribute in X.columns else []
        X = clean(X.drop(columns=ignore + rid).reset_index(drop=True))
        keep = ~pd.isna(y).to_numpy()  # unlabeled rows (none expected) are dropped before the shuffle
        X, y = X[keep].reset_index(drop=True), np.asarray(y)[keep]
        kind = x["kind"]
        if kind == "reg":
            y, classes = np.asarray(y, dtype=np.float64), None
        else:
            codes, classes = pd.factorize(pd.Series(y).astype(str), sort=True)
            y, classes = codes.astype(np.int64), [str(c) for c in classes]
        perm = np.random.default_rng(SEED).permutation(len(X))
        test, pool = perm[:N_TEST], perm[N_TEST:N_TEST + CAP]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        files = {}
        for part, ids in (("test", test), ("pool", pool)):
            t = X.iloc[ids].reset_index(drop=True).assign(__y=y[ids], __row_id=ids.astype(np.int64))
            t.to_parquet(d / f"{part}.parquet", row_group_size=ROW_GROUP, index=False)
            files[part] = dict(path=f"{name}/{part}.parquet", rows=len(ids), sha256=sha256(d / f"{part}.parquet"),
                               row_ids_sha256=hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest())
        nun = X.nunique()
        man["datasets"][name] = dict(
            kind=kind, source=f"openml:{x['did']}", source_format=fmt, target=target, dropped=ignore + rid, source_rows=int(len(X)),
            n_features=int(X.shape[1]), categorical=[c for c in X.columns if str(X[c].dtype) == "category"],
            classes=classes, n_test=N_TEST, n_pool=int(len(pool)), sizes=SIZES, files=files, seed=SEED,
            val_rule="pos % 10 == 9 within the first n pool rows",
            n_unique_max_numeric=int(nun[[c for c in X.columns if str(X[c].dtype) != "category"]].max()),
            id_like_columns=[c for c in X.columns if nun[c] == len(X)])
        mf.write_text(json.dumps(man, indent=1, sort_keys=True))
        print(name, {k: man["datasets"][name][k] for k in ("kind", "source_rows", "n_features", "n_pool", "id_like_columns")}, flush=True)


if __name__ == "__main__":
    {"select": cmd_select, "freeze": cmd_freeze}[sys.argv[1]](Path(sys.argv[2]))
