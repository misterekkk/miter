"""OSR data provenance (AMENDMENT_2 draft, tracker doc-osr-manifest): hashes of what the main-set data came from.

    python verify_dev.py record DEVCACHE BENCH DP_SUITE CL_DIR OUT.json   # write loader_hashes.json (once)
    python verify_dev.py check  DEVCACHE BENCH DP_SUITE CL_DIR REF.json   # exit 1 on any difference

The fits read the pickles in DEVCACHE (dev_sources.py cache), so the pickle sha256 in dev_manifest.json are what
the results depend on; the loader files only matter when the cache is re-created. Recorded:
- sha256 of the loader modules dev_sources.py imports from BENCH (bench_exp_e26 -> e26_sources / e24a_sources /
  e22_loader, and bench_exp_external_holdout, which bench_exp_e26 imports at module level), of DP_SUITE, of the
  C_L manifest and parquet files, and of dev_sources.py itself;
- each cached pickle's sha256, checked against dev_manifest.json (pkl_sha256);
- the miter-dev pid each source gets in run_osr.dev_manifest (C_L sources: 10,000 + their index among the sorted
  cache files, so adding a file to DEVCACHE would shift them: `check` fails if the map changes).
Reads only; nothing in DEVCACHE / BENCH is written.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOADERS = ["bench_exp_e26.py", "e26_sources.py", "e24a_sources.py", "e22_loader.py", "bench_exp_external_holdout.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def collect(devcache, bench, dp_suite, cl_dir):
    sys.path.insert(0, str(HERE))
    import run_osr
    out = dict(loaders={f: sha(Path(bench) / f) for f in LOADERS}, dp_suite=sha(dp_suite),
               dev_sources_py=sha(HERE / "dev_sources.py"), cl={}, pickles={}, pids={})
    cl = Path(cl_dir)
    if (cl / "manifest.json").exists():
        out["cl"]["manifest.json"] = sha(cl / "manifest.json")
        for name, ent in json.loads((cl / "manifest.json").read_text())["datasets"].items():
            for part in ("test", "pool"):
                f = cl / ent["files"][part]["path"]
                out["cl"][f"{name}/{part}"] = sha(f)
    for f in sorted(Path(devcache).glob("*.pkl")):
        out["pickles"][f.stem] = sha(f)
    out["pids"] = {k: v["pid"] for k, v in run_osr.dev_manifest(devcache).items()}
    return out


def check_manifest(cur):
    """Pickles against the frozen dev_manifest.json (pkl_sha256)."""
    man = json.loads((HERE / "dev_manifest.json").read_text())["sources"]
    bad = []
    for name, ent in man.items():
        got = cur["pickles"].get(name)
        if got != ent["pkl_sha256"]:
            bad.append(f"pickle {name}: {got} != manifest {ent['pkl_sha256']}")
    extra = sorted(set(cur["pickles"]) - set(man))
    if extra:
        bad.append(f"pickles not in the manifest (would shift the C_L pids): {extra}")
    return bad


def main():
    cmd, devcache, bench, dp_suite, cl_dir, ref = sys.argv[1:7]
    cur = collect(devcache, bench, dp_suite, cl_dir)
    bad = check_manifest(cur)
    if cmd == "record":
        Path(ref).write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n")
        print(f"recorded {ref}; manifest check: {'OK' if not bad else bad}")
        sys.exit(1 if bad else 0)
    old = json.loads(Path(ref).read_text())
    for key in ("loaders", "cl", "pickles", "pids"):
        for k in sorted(set(old[key]) | set(cur[key])):
            if old[key].get(k) != cur[key].get(k):
                bad.append(f"{key} {k}: {old[key].get(k)} -> {cur[key].get(k)}")
    for key in ("dp_suite", "dev_sources_py"):
        if old[key] != cur[key]:
            bad.append(f"{key}: {old[key]} -> {cur[key]}")
    print("OK" if not bad else "\n".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
