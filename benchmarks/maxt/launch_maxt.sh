#!/bin/zsh
# Task MAXT (PREREG notes/maxt/PREREG.md = benchmarks/maxt/PREREG.md). Prepared by agent MAXT; launched by the
# coordinator AFTER the timing block T2. Usage: launch_maxt.sh run|summary [NSHARDS]
#   run:     set sbsm (33 problems: miter-dev v1, binary + multiclass, outer pool <= 1,000 rows):
#            BASE, MAXT1_SF, MAXT2_SF, PSEL, MAXT1_SF_PSEL (all 33), then NOH3, MAXT1_SF_NOH3 (21 binary).
#   summary: the decision table (summarize_maxt.py) against the existing miter-dev A/A raws.
# NSHARDS single-thread workers (default 3), one problem per process, 3.5 GB cap, resumable (one CSV per split;
# a rerun skips what exists). Each worker waits for the compute gate (1-min load <= 12, memory free >= 25%)
# before each arm, and the launcher refuses to start before "T2 end" is in $S/q/evening_T.out.
# Estimate (PREREG section 10): ~9-11 process-h, ~3.5-4.5 h wall on 3 workers.
S=${S:?set S to the scratchpad}
D=$S/wt_maxt/benchmarks/maxt
PY=$S/venv_maxt/bin/python
AA=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/miter_dev/raw/suite
export MX_SUITE=$D/mx_suite.json MX_ARMS=$D/mx_arms.json MX_RAW=$S/maxt/raw MX_CACHE=$S/maxt/raw/_data_cache \
       BENCH=$S/qb/bench MITER_DEV_MEM_LIMIT_MB=3500
unset MITER_EXP_MAXT MITER_EXP_PSEL MITER_EXP_MAXT_LOG MITER_EXP_UGAIN MITER_EXP_UGAIN_Z MITER_EXP_QHIST
mkdir -p $MX_RAW $MX_CACHE
tblock() {  # 0 = blocked: block T2 has not ended yet. MX_IGNORE_T=1 overrides (owner only).
  [ "${MX_IGNORE_T:-0}" = 1 ] && return 1
  grep -q "T2 end" $S/q/evening_T.out 2>/dev/null && return 1
  return 0
}
gate() {
  until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 12 ] && \
        [ "$(memory_pressure | awk '/free percentage/ {print int($5)}')" -ge 25 ] && ! tblock; do sleep 60; done
}
N=${2:-3}
run_arms() {  # role, arms...
  local role=$1; shift
  for A in "$@"; do
    local pids=()
    for i in $(seq 0 $((N-1))); do
      ( gate; nice -n 5 $PY -W ignore $D/run_maxt.py run $A --role $role --shard $i --nshards $N >> $MX_RAW/run_${role}_$A.log 2>&1 ) &
      pids+=($!)
      sleep 5
    done
    for p in $pids; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
  done
}
case $1 in
run)
  if tblock; then echo "block T2 has not ended (no 'T2 end' in $S/q/evening_T.out): not starting"; exit 1; fi
  # The 33 problems' data pickles (copied from QB's / UG's cache: the same loader output, same file names).
  $PY - <<'PYEOF'
import hashlib, json, os, shutil
S = os.environ["MX_CACHE"]
srcs = [os.path.join(os.environ["MX_RAW"], "..", "..", d, "raw", "_data_cache") for d in ("qb", "ug")]
for p in json.load(open(os.environ["MX_SUITE"]))["problems"]:
    f = hashlib.sha256(json.dumps(p["entry"], sort_keys=True).encode()).hexdigest()[:16] + ".pkl"
    for src in srcs:
        if not os.path.exists(os.path.join(S, f)) and os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(S, f))
PYEOF
  $PY -c "import miter, os; assert 'MITER_EXP_MAXT' not in os.environ and 'MITER_EXP_PSEL' not in os.environ; print('miter', miter.__file__)"
  run_arms sbsm BASE MAXT1_SF MAXT2_SF PSEL MAXT1_SF_PSEL NOH3 MAXT1_SF_NOH3
  echo MAXT_RUN_DONE $(date) >> $S/maxt/done.txt ;;
summary)
  $PY $D/summarize_maxt.py $MX_RAW $AA ;;
*) echo "usage: launch_maxt.sh run|summary [NSHARDS]"; exit 2 ;;
esac
