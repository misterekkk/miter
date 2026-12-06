#!/usr/bin/env bash
# stage5_launch.sh ARENA N_CONFIGS NSHARDS [MEM_MB]
#   ARENA ba | ta; N_CONFIGS 0 = default only; NSHARDS shard processes (x MITER_FIT_THREADS <= cores).
# Pass 1: NSHARDS shards at MEM_MB (default 4500) each. Pass 2: the FAIL_MEM tasks again, one at a time,
# at MITER_S5_RETRY_MB (default 11000). Then the summary. Every python goes through agrun.sh
# (AutoGluon artifacts in one cleaned dir). Required env: PY (stage-5 venv python), AGRUN, MITER_S5_ROOT
# (durable, not the scratchpad), LOGDIR.
set -uo pipefail
ARENA=${1:?ba|ta}; N=${2:?n configs}; NSH=${3:?nshards}; MEM=${4:-4500}
: "${PY:?}" "${AGRUN:?}" "${MITER_S5_ROOT:?}" "${LOGDIR:?}"
export MITER_S5_ROOT MITER_FIT_THREADS=${MITER_FIT_THREADS:-1}
R="$(cd "$(dirname "$0")" && pwd)/run_stage5_v14.py"
mkdir -p "$LOGDIR"
"$PY" "$R" env > "$LOGDIR/env_${ARENA}_n${N}.txt" 2>&1 || { cat "$LOGDIR/env_${ARENA}_n${N}.txt"; exit 1; }
echo "$(date '+%F %T') $ARENA n=$N pass 1: $NSH shards x $MITER_FIT_THREADS thread(s), cap $MEM MB"
pids=()
for ((i = 0; i < NSH; i++)); do
  MITER_MEM_LIMIT_MB=$MEM "$AGRUN" nice -n 5 "$PY" -W ignore "$R" run --arena "$ARENA" --n-configs "$N" \
    --shard "$i" --nshards "$NSH" > "$LOGDIR/${ARENA}_n${N}_shard$i.txt" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "$(date '+%F %T') pass 1 done: DONE $(cat "$LOGDIR/${ARENA}_n${N}"_shard*.txt | grep -c '^DONE'), FAIL_MEM $(cat "$LOGDIR/${ARENA}_n${N}"_shard*.txt | grep -c '^FAIL_MEM'), FAIL $(cat "$LOGDIR/${ARENA}_n${N}"_shard*.txt | grep -c '^FAIL ')"
MITER_MEM_LIMIT_MB=${MITER_S5_RETRY_MB:-11000} "$AGRUN" nice -n 5 "$PY" -W ignore "$R" run --arena "$ARENA" \
  --n-configs "$N" --shard 0 --nshards 1 --retry-failmem > "$LOGDIR/${ARENA}_n${N}_retry.txt" 2>&1
echo "$(date '+%F %T') pass 2 done: $(grep -c '^DONE' "$LOGDIR/${ARENA}_n${N}_retry.txt") DONE, $(grep -c '^FAIL' "$LOGDIR/${ARENA}_n${N}_retry.txt") FAIL*"
"$AGRUN" "$PY" -W ignore "$R" summarize --arena "$ARENA" --n-configs "$N" > "$LOGDIR/${ARENA}_n${N}_summary.log" 2>&1
echo "$(date '+%F %T') summary rc=$? ($LOGDIR/${ARENA}_n${N}_summary.log)"
