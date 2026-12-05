#!/bin/zsh
# mc2 full run (PREREG_2.md). Prepared by agent MC2, NOT launched by it. Usage: launch_mc2.sh [NSHARDS] (default 2).
# Each problem runs in its own process, killed above 3.5 GB (<pid>.failmem). Resumable: finished
# (arm, pid, split) CSVs are skipped. Before each arm it waits (10-min sleeps) while the exclusive
# timing block T runs or is pending, and while the 1-min load is >= MC2_MAX_LOAD (default 12).
S=${S:?set S to the scratchpad}
W=${MC2_DIR:-$S/mc2}
cd $W || exit 1
export MC1_SUITE=mc1_suite.json MC1_ARMS=mc2_arms.json MITER_DEV_RAW=$S/mc2_raw BENCH=$S/mc1/bench MITER_DEV_MEM_LIMIT_MB=3500
mkdir -p $S/mc2_raw
[ -e $S/mc2_raw/_data_cache ] || ln -s $S/mc1_raw/_data_cache $S/mc2_raw/_data_cache  # loaders' pickles (read-only)
PY=$S/venv_mc2/bin/python
N=${1:-2}
MAXL=${MC2_MAX_LOAD:-12}
K3_SUITE=70,72,75
K4_SUITE=14,15,16,17,18,19,20,21,22,69,71,73,74,76,77,78,79,80,81
gate() {
  while true; do
    tbusy=0
    ps -axo command | grep "launch_T.sh" | grep -v -e grep -e pgrep -e "tail " >/dev/null && tbusy=1
    grep -q "DP dev ended" $S/q/evening_T.out 2>/dev/null && ! grep -q "T end" $S/q/evening_T.out && tbusy=1
    l=$(sysctl -n vm.loadavg | awk '{print $2}')
    [ $tbusy = 0 ] && awk "BEGIN{exit !($l < $MAXL)}" && return
    echo "WAIT T=$tbusy load=$l $(date +%H:%M)"; sleep 600
  done
}
job() { # arm role pids
  gate
  for i in $(seq 0 $((N-1))); do
    MC1_PIDS=$3 nice -n 5 $PY -W ignore run_dev.py run $1 --role $2 --shard $i --nshards $N >> $S/mc2_raw/run_$1_$2.log 2>&1 &
  done
  wait
}
arm() { job $1 suite $K3_SUITE; job $1 xk3 ""; [ "$2" = k3only ] || job $1 suite $K4_SUITE; echo "ARM_DONE $1 $(date)" >> $S/mc2_raw/done.txt; }
# stage 1: BASE (shared for every K), A/A, today's per-class K=3 reference, the four arms
arm BASE; arm BASE_AA; arm BASE_PC k3only
for A in SH_FH SH_HW SH_ORTHO SH_TB; do arm $A; done
# stage 2 (prereg rule, printed by the summary): SH_FH + the better of HW / ORTHO, if both medians < 0
A2=$(MITER_DEV_RAW=$S/mc2_raw $PY mc2_summarize.py --stage2 | tail -1)
echo "STAGE2 $A2 $(date)" >> $S/mc2_raw/done.txt
[ "$A2" = NONE ] || arm $A2
echo MC2_DONE $(date) >> $S/mc2_raw/done.txt
