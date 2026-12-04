#!/bin/zsh
# Task K full run (prepared by agent K, NOT launched by it; the coordinator launches it when q/pool.py and
# the stage-4 pool are done). Usage: launch_mc1.sh [NSHARDS] (default 2). Each problem runs in its own
# process, killed above 3.5 GB (<pid>.failmem). Resumable: finished (arm, pid, split) CSVs are skipped.
S=${S:?set S to the scratchpad}
cd $S/mc1
export MC1_SUITE=mc1_suite.json MC1_ARMS=mc1_arms.json MITER_DEV_RAW=$S/mc1_raw BENCH=$S/mc1/bench MITER_DEV_MEM_LIMIT_MB=3500
PY=$S/venv_mc1/bin/python
N=${1:-2}
K3_SUITE=70,72,75
K4_SUITE=14,15,16,17,18,19,20,21,22,69,71,73,74,76,77,78,79,80,81
job() { # arm role pids
  for i in $(seq 0 $((N-1))); do
    MC1_PIDS=$3 nice -n 5 $PY -W ignore run_dev.py run $1 --role $2 --shard $i --nshards $N >> $S/mc1_raw/run_$1_$2.log 2>&1 &
  done
  wait
}
# 1) K = 3: BASE vs SH_ALL (+ A/A), 3 suite + 12 extra problems
for A in BASE SH_ALL BASE_AA; do job $A suite $K3_SUITE; job $A xk3 ""; done
# 2) K >= 4: BASE vs SH_CAP30K (round cap 30,000 instead of 10,000; identical where no child reaches 10,000)
for A in BASE SH_CAP30K; do job $A suite $K4_SUITE; done
echo MC1_DONE $(date) >> $S/mc1_raw/done.txt
