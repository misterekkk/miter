#!/usr/bin/env bash
# stage5_make_venv.sh BASE_VENV NEW_VENV SRC_TREE
# A stage-5 venv: a copy of an existing TabArena overlay venv (one whose site-packages holds a .pth
# pointing at the TabArena venv: pandas 2.3.x, AutoGluon 1.6, tabarena, plus data_foundry) with
# miter built from SRC_TREE (integ/v14). Never installs into BASE_VENV. Never pandas 3 (see
# stage5_common.check_environment). Build is serial (CMAKE_BUILD_PARALLEL_LEVEL, default 1).
set -euo pipefail
BASE=${1:?base venv}; NEW=${2:?new venv}; SRC=${3:?source tree}
[ -e "$NEW" ] && { echo "$NEW exists; refusing to overwrite"; exit 1; }
ls "$BASE"/lib/python3.*/site-packages/*.pth >/dev/null 2>&1 || { echo "$BASE has no .pth overlay"; exit 1; }
cp -R "$BASE" "$NEW"
PY="$NEW/bin/python"
if ls -d "$NEW"/lib/python3.*/site-packages/pandas-3* >/dev/null 2>&1; then
  echo "$NEW carries a local pandas 3 (from $BASE); use another base venv"; exit 1
fi
(cd "$SRC" && CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-1} nice -n 10 \
  "$PY" -m pip install --no-build-isolation --no-deps -q --force-reinstall .)
"$PY" -c "import miter, pandas; print('miter', miter.__file__); print('pandas', pandas.__version__)"
"$PY" "$SRC/benchmarks/tabarena/run_stage5_v14.py" env
