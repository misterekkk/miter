#!/bin/zsh
# Task UG (PREREG notes/ugain/PREREG.md = benchmarks/ugain/PREREG.md). Prepared by agent UG; launched by the
# coordinator AFTER the timing block T. Usage: launch_ug.sh run|summary [NSHARDS]
#   run:     set sbsm (33 problems: miter-dev v1, binary + multiclass, outer pool <= 1,000 rows):
#            BASE, UGAIN, UGAIN_LCB (all 33), then NOH3, UGAIN_NOH3, UGAIN_LCB_NOH3 (21 binary only).
#   summary: the decision table (summarize_ug.py) against the existing miter-dev A/A raws.
# NSHARDS single-thread workers (default 3), one problem per process, 3.5 GB cap, resumable (one CSV per split).
# Each worker waits for the compute-budget gate (1-min load <= 12, memory free >= 25%) before each arm, and
# refuses to start before block T has ended ("T end" in $S/q/evening_T.out).
S=${S:?set S to the scratchpad}
D=$S/wt_ug/benchmarks/ugain
PY=$S/venv_ug/bin/python
AA=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/miter_dev/raw/suite
export UG_SUITE=$D/ug_suite.json UG_ARMS=$D/ug_arms.json UG_RAW=$S/ug/raw UG_CACHE=$S/ug/raw/_data_cache \
       BENCH=$S/qb/bench MITER_DEV_MEM_LIMIT_MB=3500
unset MITER_EXP_UGAIN MITER_EXP_UGAIN_Z MITER_EXP_QHIST
mkdir -p $UG_RAW $UG_CACHE
tblock() {  # 0 = blocked: block T (evening_T.sh) has not ended yet. UG_IGNORE_T=1 overrides (owner only).
  [ "${UG_IGNORE_T:-0}" = 1 ] && return 1
  pgrep -f "^(ba|z)?sh [^ ]*launch_T.sh" >/dev/null && return 0
  grep -q "T end" $S/q/evening_T.out 2>/dev/null && return 1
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
      ( gate; nice -n 5 $PY -W ignore $D/run_ug.py run $A --role $role --shard $i --nshards $N >> $UG_RAW/run_${role}_$A.log 2>&1 ) &
      pids+=($!)
      sleep 5
    done
    for p in $pids; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
  done
}
case $1 in
run)
  if tblock; then echo "block T has not ended: not starting"; exit 1; fi
  # The 33 problems' data pickles (copied from QB's cache: the same loader output, same file names).
  $PY - <<'EOF'
import hashlib, json, os, shutil
S = os.environ["UG_CACHE"]; src = os.path.join(os.environ["UG_RAW"], "..", "..", "qb", "raw", "_data_cache")
for p in json.load(open(os.environ["UG_SUITE"]))["problems"]:
    f = hashlib.sha256(json.dumps(p["entry"], sort_keys=True).encode()).hexdigest()[:16] + ".pkl"
    if not os.path.exists(os.path.join(S, f)) and os.path.exists(os.path.join(src, f)):
        shutil.copy2(os.path.join(src, f), os.path.join(S, f))
EOF
  $PY -c "import miter, os; assert 'MITER_EXP_UGAIN' not in os.environ; print('miter', miter.__file__)"
  run_arms sbsm BASE UGAIN UGAIN_LCB NOH3 UGAIN_NOH3 UGAIN_LCB_NOH3
  echo UG_RUN_DONE $(date) >> $S/ug/done.txt ;;
summary)
  $PY $D/summarize_ug.py $UG_RAW $AA ;;
*) echo "usage: launch_ug.sh run|summary [NSHARDS]"; exit 2 ;;
esac
