#!/bin/zsh
# Task DP Block B (PREREG 5, amendment 1): runs of the arms in dp_arms_blockb.json on build exp/dp-blockb.
# Prepared by agent DPB; launched by the coordinator (one stage at a time, after stage 1a/1b).
#
#   launch_blockb.sh dev  ARM[,ARM...] [NSHARDS]   miter-dev suite D (100 problems), NSHARDS single-thread workers
#   launch_blockb.sh s    ARM[,ARM...]             speed set S: 4 datasets x 10k/50k/200k x seeds 0-2, 4 threads
#   launch_blockb.sh p    ARM[,ARM...]             pilot P (4 problems, all splits) -- B1's kill rule (PREREG 5.7)
#   launch_blockb.sh kill ARM                      kill verdict of ARM vs BASE on P (median rel > +2% and worse on >= 3/4)
#   launch_blockb.sh cdev ARM[,ARM...] [NSHARDS]   confirmation C_dev (155 problems) -- B5 with BASE
#   launch_blockb.sh cs   ARM[,ARM...]             C_S = taxi 10k/50k/200k x seeds 0-2 -- B5 with BASE
#
# Amendment-1 order: (i) dev + s: OBL_CONT,OBL_TREEFEAT,OBL_HONEST,H3_ALL (no pilot kill);
# (ii) p BASE,OBL_DEB -> kill OBL_DEB -> if kept, dev + s OBL_DEB; (iii) B2/B3 as frozen (not in this build);
# B5 OBL_RIDGEGATE only on C (cdev / cs, with BASE), with TAU=<tau* from stage 1b> in the environment.
# BASE must be run on this build too: stage 1a's build (07d49c7) predates main's honest_min_depth="auto" (H3 on
# binary fits <= 1,000 rows), so its BASE differs on those fits; elsewhere it is identical (62/62 hash gate vs 5c69511).
# Resumable (a finished problem / fit is skipped); every problem / fit in its own process, 3.5 GB cap;
# each worker waits for the compute-budget gate (1-min load <= 12, memory free >= 25%).
S=${S:?set S to the scratchpad}
D=${D:-$S/wt_dpb/benchmarks/depth_patience}
PY=${PY:-$S/venv_dpb/bin/python}
OUT=${OUT:-$S/dpb/runs}
export DP_SUITE=$D/dp_suite.json DP_RAW=$OUT/raw BENCH=${BENCH:-$S/dp/bench} MITER_DEV_MEM_LIMIT_MB=3500
export DP_CACHE=${DP_CACHE:-$S/dp/raw/_data_cache}   # read only (stage 1a's data cache)
mkdir -p $OUT/raw $OUT/raw_s $OUT/raw_cs
ARMS_SRC=$D/dp_arms_blockb.json
export DP_ARMS=$OUT/dp_arms_blockb.json
if [[ "$2" == *OBL_RIDGEGATE* ]]; then
  [ -n "$TAU" ] || { echo "OBL_RIDGEGATE needs TAU=<tau*>"; exit 2; }
fi
sed "s/TAU_STAR/${TAU:-TAU_STAR}/" $ARMS_SRC > $DP_ARMS
gate() {
  until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 12 ] && \
        [ "$(memory_pressure | awk '/free percentage/ {print int($5)}')" -ge 25 ]; do sleep 60; done
}
ARMS=(${(s:,:)2})
N=${3:-1}
SPEED=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/speed_set/data
dev_role() {  # $1 = role
  for A in $ARMS; do
    pids=()
    for i in $(seq 0 $((N-1))); do
      ( gate; nice -n 5 $PY -W ignore $D/run_dp.py run $A --role $1 --shard $i --nshards $N >> $OUT/raw/run_$A.log 2>&1 ) &
      pids+=($!)
      sleep 5
    done
    for p in $pids; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
  done
}
case $1 in
dev) dev_role suite; echo DPB_DEV_DONE $2 $(date) >> $OUT/done.txt ;;
p) dev_role pilot; echo DPB_P_DONE $2 $(date) >> $OUT/done.txt ;;
cdev) dev_role conf; echo DPB_CDEV_DONE $2 $(date) >> $OUT/done.txt ;;
s|cs)
  if [ "$1" = s ]; then DS=higgs,airlines,pm10,covtype; RAW=$OUT/raw_s; else DS=taxi; RAW=$OUT/raw_cs; fi
  for A in $ARMS; do
    gate
    nice -n 5 $PY -W ignore $D/run_sdp.py all --data $SPEED --datasets $DS --sizes 10000,50000,200000 --arms $A \
      --seeds 0,1,2 --threads 4 --out $RAW >> $RAW/run.log 2>&1
  done
  echo DPB_${1:u}_DONE $2 $(date) >> $OUT/done.txt ;;
kill)
  $PY - $OUT/raw/pilot $2 <<'EOF'
import sys, glob, numpy as np, pandas as pd
root, arm = sys.argv[1], sys.argv[2]
def load(a):
    fs = glob.glob(f"{root}/{a}/*_s*.csv")
    return pd.concat([pd.read_csv(f) for f in fs]).groupby("pid")["err"].mean() if fs else pd.Series(dtype=float)
b, x = load("BASE"), load(arm)
common = b.index.intersection(x.index)
rel = 100 * (x[common] / b[common] - 1)
print(rel.round(3).to_string())
worse = int((rel > 0).sum()); med = float(np.median(rel)) if len(rel) else float("nan")
kill = len(common) == 4 and med > 2.0 and worse >= 3
print(f"{arm}: P problems {len(common)}/4, median rel {med:+.3f}%, worse on {worse} -> {'KILLED' if kill else 'KEPT'}"
      + ("" if len(common) == 4 else " (incomplete)"))
EOF
  ;;
*) echo "usage: launch_blockb.sh dev|s|p|kill|cdev|cs ARM[,ARM...] [NSHARDS]"; exit 2 ;;
esac
