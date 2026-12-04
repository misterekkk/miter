#!/usr/bin/env bash
# One place for AutoGluon artifacts (2026-12-03, after 122 GB of orphaned /tmp/ag-* dirs filled the disk).
# Usage: agrun.sh <cmd...>. The run gets $AGROOT/run-<pid>; TabArena (TABARENA_MODEL_ARTIFACTS_BASE_PATH overrides
# the bundle's "/tmp") and plain AutoGluon (AG_DEFAULT_BASE_PATH) both write there. Removed when the run ends,
# however it ends (except SIGKILL of this wrapper; agclean.py sweeps that).
AGROOT=${AGROOT:-${TMPDIR:-/tmp}/ag}
D=$AGROOT/run-$$; mkdir -p "$D"
export TABARENA_MODEL_ARTIFACTS_BASE_PATH=$D AG_DEFAULT_BASE_PATH=$D
trap 'rm -rf "$D"' EXIT
trap 'kill -INT "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 130' INT
trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 143' TERM
trap 'kill -HUP "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 129' HUP
"$@" &
child=$!
wait "$child"
exit $?
