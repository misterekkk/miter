#!/bin/zsh
# Task DP stage 1a (PREREG §8): Block A (D4, D5, BASE, BASE_AA, D7, D8; P300 etc. replayed) + B0 NO_OBL on D
# (miter-dev suite, 100 problems) and on S (4 datasets x 10k/50k/200k x 3 seeds), + BASE on C_L (50k/200k x 3 seeds).
# Prepared by agent DP; launched by the coordinator. Usage: launch_stage1.sh dev|s|cl [NSHARDS]
#   dev: NSHARDS single-thread workers (default 1), one problem per process, 3.5 GB cap, resumable.
#   s / cl: one 4-thread process at a time (fits in their own processes, 3.5 GB cap), resumable.
# Each worker waits for the compute-budget gate (1-min load <= 12, memory free >= 25%) before each arm.
S=${S:?set S to the scratchpad}
D=$S/wt_dp/benchmarks/depth_patience
PY=$S/venv_dp/bin/python
export DP_SUITE=$D/dp_suite.json DP_ARMS=$D/dp_arms.json DP_RAW=$S/dp/raw BENCH=$S/dp/bench MITER_DEV_MEM_LIMIT_MB=3500
mkdir -p $S/dp/raw $S/dp/raw_s $S/dp/raw_cl
gate() {
  until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 12 ] && \
        [ "$(memory_pressure | awk '/free percentage/ {print int($5)}')" -ge 25 ]; do sleep 60; done
}
ARMS=(BASE BASE_AA D8 D4 D7 D5 NO_OBL)
N=${2:-1}
case $1 in
dev)
  for A in $ARMS; do
    for i in $(seq 0 $((N-1))); do
      ( gate; nice -n 5 $PY -W ignore $D/run_dp.py run $A --role suite --shard $i --nshards $N >> $S/dp/raw/run_$A.log 2>&1 ) &
      sleep 5
    done
    wait
  done
  echo DP_DEV_DONE $(date) >> $S/dp/done.txt ;;
s)
  for A in $ARMS; do
    gate
    nice -n 5 $PY -W ignore $D/run_sdp.py all --data /Users/kacperpiotrowski/Studia/Projekt/miter/notes/speed_set/data \
      --datasets higgs,airlines,pm10,covtype --sizes 10000,50000,200000 --arms $A --seeds 0,1,2 --threads 4 \
      --out $S/dp/raw_s >> $S/dp/raw_s/run.log 2>&1
  done
  echo DP_S_DONE $(date) >> $S/dp/done.txt ;;
cl)
  gate
  nice -n 5 $PY -W ignore $D/run_sdp.py all --data /Users/kacperpiotrowski/Studia/Projekt/miter/notes/depth_patience/large_data \
    --datasets albert,buzzinsocialmedia_twitter,yolanda,hls4ml_lhc_jets_hlf --sizes 50000,200000 --arms BASE --seeds 0,1,2 \
    --threads 4 --out $S/dp/raw_cl >> $S/dp/raw_cl/run.log 2>&1
  echo DP_CL_BASE_DONE $(date) >> $S/dp/done.txt ;;
*) echo "usage: launch_stage1.sh dev|s|cl [NSHARDS]"; exit 2 ;;
esac
