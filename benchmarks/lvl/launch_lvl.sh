#!/bin/zsh
# Task LVL (PREREG notes/lvl/PREREG.md = benchmarks/lvl/PREREG.md). Prepared by agent LVL; launched AFTER the
# exclusive timing block T2. Usage: launch_lvl.sh run|summary [NSHARDS]
#   run:     role sbsm (33 problems: miter-dev v1, binary + multiclass, outer pool <= 1,000 rows):
#              BASE, LVL08, LVL08_MVS, BAYES_LVL (candidates), LOO_F (own prereg PREREG_LOO_F.md), LVL_TREE08, MVS_TREE08, BAYES_TREE (references),
#              NOH3, LVL08_MVS_NOH3 (binary references);
#            then role mid (17 problems, pool 1,001-5,000 rows, secondary): BASE, LVL08, LVL08_MVS, BAYES_LVL, LOO_F.
#   summary: the decision table (summarize_lvl.py) against the existing miter-dev A/A raws.
# NSHARDS single-thread workers (default 3). Each worker runs its shard of every arm in the order above (no barrier
# between arms). One problem per process (all its fits), killed above 3.5 GB RSS; resumable (one CSV per split).
# Before each arm a worker waits until the 1-min load <= 12 and free memory >= 25%. Nothing starts before block
# T2 has ended: the line "T2 end" in $S/q/evening_T.out ("T end" alone does not count).
S=${S:?set S to the scratchpad}
D=$S/wt_lvl/benchmarks/lvl
PY=$S/venv_lvl/bin/python
AA=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/miter_dev/raw/suite
export LVL_SUITE=$D/lvl_suite.json LVL_ARMS=$D/lvl_arms.json LVL_RAW=$S/lvl/raw LVL_CACHE=$S/lvl/raw/_data_cache \
       BENCH=$S/qb/bench MITER_DEV_MEM_LIMIT_MB=3500
unset MITER_EXP_LOO_F MITER_EXP_LVL MITER_EXP_LVL_RATE MITER_EXP_LVL_TEMP MITER_EXP_LVL_MIN_ROWS MITER_EXP_QHIST
mkdir -p $LVL_RAW $LVL_CACHE
t2open() {  # 0 = T2 has ended. LVL_IGNORE_T=1 overrides (owner only).
  [ "${LVL_IGNORE_T:-0}" = 1 ] && return 0
  grep -q "T2 end" $S/q/evening_T.out 2>/dev/null
}
gate() {
  until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 12 ] && \
        [ "$(memory_pressure | awk '/free percentage/ {print int($5)}')" -ge 25 ] && t2open; do sleep 60; done
}
N=${2:-3}
SBSM_ARMS=(BASE LVL08 LVL08_MVS BAYES_LVL LOO_F LVL_TREE08 MVS_TREE08 BAYES_TREE NOH3 LVL08_MVS_NOH3)
MID_ARMS=(BASE LVL08 LVL08_MVS BAYES_LVL LOO_F)
worker() {  # shard
  local i=$1
  for A in $SBSM_ARMS; do
    gate; nice -n 5 $PY -W ignore $D/run_lvl.py run $A --role sbsm --shard $i --nshards $N >> $LVL_RAW/run_sbsm_$A.log 2>&1
  done
  for A in $MID_ARMS; do
    gate; nice -n 5 $PY -W ignore $D/run_lvl.py run $A --role mid --shard $i --nshards $N >> $LVL_RAW/run_mid_$A.log 2>&1
  done
}
case $1 in
run)
  if ! t2open; then echo "block T2 has not ended (no 'T2 end' in $S/q/evening_T.out): not starting"; exit 1; fi
  # The problems' data pickles (copied from QB's cache: the same loader output, same file names).
  $PY - <<'EOF'
import hashlib, json, os, shutil
S = os.environ["LVL_CACHE"]; src = os.path.join(os.environ["LVL_RAW"], "..", "..", "qb", "raw", "_data_cache")
for p in json.load(open(os.environ["LVL_SUITE"]))["problems"]:
    f = hashlib.sha256(json.dumps(p["entry"], sort_keys=True).encode()).hexdigest()[:16] + ".pkl"
    if not os.path.exists(os.path.join(S, f)) and os.path.exists(os.path.join(src, f)):
        shutil.copy2(os.path.join(src, f), os.path.join(S, f))
EOF
  $PY -c "import miter, os; assert not any(k.startswith('MITER_EXP_') for k in os.environ); print('miter', miter.__file__)"
  pids=()
  for i in $(seq 0 $((N-1))); do
    worker $i &
    pids+=($!)
    sleep 5
  done
  for p in $pids; do while kill -0 $p 2>/dev/null; do sleep 60; done; done
  echo LVL_RUN_DONE $(date) >> $S/lvl/done.txt ;;
summary)
  $PY $D/summarize_lvl.py $LVL_RAW $AA
  echo; echo "=== LOO_F (PREREG_LOO_F.md)"; $PY $D/summarize_loo_f.py $LVL_RAW $AA ;;
*) echo "usage: launch_lvl.sh run|summary [NSHARDS]"; exit 2 ;;
esac
