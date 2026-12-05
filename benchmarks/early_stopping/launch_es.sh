#!/bin/zsh
# ES logging run (PREREG §6.2). Refuses to start before block T2 has ended or before setup_es.sh wrote GATES_OK.
#   launch_es.sh dev [NWORKERS]    D: copies LOG and AAF on the miter-dev suite problems with estimated n_fit < 5k
#   launch_es.sh conf [NWORKERS]   C_dev < 5k: copy LOG only; ONLY if a primary passed on D (PREREG §9)
# One process per problem and copy (run_es.py run -> one, memory cap 3.5 GB -> FAIL_MEM marker), single-threaded
# fits, workers wait for 1-min load <= 12 and free memory >= 25% before every job. Resumable: start it again.
S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
ES=$S/es
D=$S/wt_es/benchmarks/early_stopping
PY=$S/venv_es/bin/python
grep -q "T2 end" $S/q/evening_T.out 2>/dev/null || { echo "REFUSED: block T2 has not ended"; exit 3; }
[ -f $ES/GATES_OK ] || { echo "REFUSED: no $ES/GATES_OK (run setup_es.sh first)"; exit 3; }
export ES_RAW=$ES/raw ES_CACHE=$ES/raw/_data_cache BENCH=$ES/bench MITER_DEV_MEM_LIMIT_MB=3500
mkdir -p $ES/logs
ROLE=${1:?usage: launch_es.sh dev|conf [NWORKERS]}
[ $ROLE = dev ] && { ROLE=suite; COPIES=(LOG AAF); } || { [ $ROLE = conf ] && COPIES=(LOG) || { echo "usage"; exit 2; }; }
N=${2:-3}
PIDS=($(awk '$1 ~ /^[0-9]+$/ {print $1}' $ES/scope_$ROLE.txt))
JOBS=()
for c in $COPIES; do for p in $PIDS; do JOBS+=("$c $p"); done; done
echo "ES $ROLE: ${#JOBS} jobs (${#PIDS} problems x ${#COPIES} copies), $N workers $(date)" | tee -a $ES/logs/launch.log

gate() {
  until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -le 12 ] && \
        [ "$(memory_pressure | awk '/free percentage/ {print int($5)}')" -ge 25 ]; do sleep 60; done
}
worker() {
  local i=$1 k=0 job c p
  for job in $JOBS; do
    if (( k++ % N == i )); then
      c=${job% *}; p=${job#* }
      gate
      echo "START w$i $c $p $(date +%H:%M:%S) load $(sysctl -n vm.loadavg | awk '{print $2}')" >> $ES/logs/jobs_$ROLE.log
      nice -n 5 $PY -W ignore $D/run_es.py run $c --role $ROLE --pids $p < /dev/null >> $ES/logs/run_${ROLE}_$c.log 2>&1
      echo "END   w$i $c $p $(date +%H:%M:%S) rc=$?" >> $ES/logs/jobs_$ROLE.log
    fi
  done
}
pids=()
for i in $(seq 0 $((N-1))); do worker $i & pids+=($!); sleep 5; done
while true; do  # bounded poll instead of a bare wait
  alive=0; for q in $pids; do kill -0 $q 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break
  sleep 60
done
echo "ES_${ROLE}_END $(date)" | tee -a $ES/done.txt
