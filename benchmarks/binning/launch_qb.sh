#!/bin/zsh
# Task QB (PREREG notes/binning/PREREG.md = benchmarks/binning/PREREG.md). Prepared by agent QB; launched by the
# coordinator. Usage: launch_qb.sh dev|obl|hv|diag [NSHARDS]
#   obl:  miter-dev v1 suite, arm OBL_QBINS (AMENDMENT_1; slow scalar prototype, ~3-5x BASE time; after dev).
#   dev:  miter-dev v1 suite (100 problems): BASE, then QUANT, then QB (QB copies BASE's split where no feature
#         switches, so BASE must come first).
#   hv:   hill-valley-like set (hv_set.json, role hv): BASE BASE_AA QUANT QB QB_AA AXIS QUANT_AXIS QB_AXIS OBL_QBINS.
#   diag: hill-valley (miter-dev pid 49) only: BASE QUANT AXIS QUANT_AXIS (light, one process); add arms with
#         QB_DIAG_EXTRA="QB QB_AXIS" (all 100 columns switch there, so they equal QUANT / QUANT_AXIS).
# NSHARDS single-thread workers (default 1), one problem per process, 3.5 GB cap, resumable (one CSV per split).
# Each worker waits for the compute-budget gate (1-min load <= 12, memory free >= 25%) before each arm.
S=${S:?set S to the scratchpad}
D=$S/wt_qb/benchmarks/binning
PY=$S/venv_qb/bin/python
export QB_SUITE=$D/qb_suite.json QB_ARMS=$D/qb_arms.json QB_RAW=$S/qb/raw BENCH=$S/qb/bench MITER_DEV_MEM_LIMIT_MB=3500
mkdir -p $QB_RAW
gate() {
  until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 12 ] && \
        [ "$(memory_pressure | awk '/free percentage/ {print int($5)}')" -ge 25 ]; do sleep 60; done
}
N=${2:-1}
run_arms() {  # role, arms...
  local role=$1; shift
  for A in "$@"; do
    local pids=()
    for i in $(seq 0 $((N-1))); do
      ( gate; nice -n 5 $PY -W ignore $D/run_qb.py run $A --role $role --shard $i --nshards $N >> $QB_RAW/run_${role}_$A.log 2>&1 ) &
      pids+=($!)
      sleep 5
    done
    for p in $pids; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
  done
}
case $1 in
dev)  run_arms suite BASE QUANT QB; echo QB_DEV_DONE $(date) >> $S/qb/done.txt ;;
obl)  run_arms suite OBL_QBINS; echo QB_OBL_DONE $(date) >> $S/qb/done.txt ;;
hv)   run_arms hv BASE BASE_AA AXIS QUANT QB QB_AA QUANT_AXIS QB_AXIS OBL_QBINS; echo QB_HV_DONE $(date) >> $S/qb/done.txt ;;
diag)
  for A in BASE QUANT AXIS QUANT_AXIS ${=QB_DIAG_EXTRA:-}; do
    gate
    nice -n 5 $PY $S/newton/guard.py 3500 QB_DIAG_$A -- $PY -W ignore $D/run_qb.py one $A --role suite --pid 49 \
      >> $QB_RAW/run_diag.log 2>&1
  done
  echo QB_DIAG_DONE $(date) >> $S/qb/done.txt ;;
*) echo "usage: launch_qb.sh dev|obl|hv|diag [NSHARDS]"; exit 2 ;;
esac
