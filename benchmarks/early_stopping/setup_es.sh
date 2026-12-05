#!/bin/zsh
# ES setup (PREREG §6.1): venv_es (copy of venv_smallbin_q, pandas 3) with main 524cad7 built from the worktree
# $S/wt_es (branch exp/early-stopping = 524cad7 + benchmarks/early_stopping only), data cache copy, gates:
# defaults, model_hashes == main 524cad7 reference, rule self-checks, A0 replay gate (pilot role, 2 children per
# problem), one smoke problem (pilot role) + audit replay. Writes $S/es/GATES_OK when everything passes.
# Refuses to run before block T2 has ended ("T2 end" in $S/q/evening_T.out).
S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
REPO=/Users/kacperpiotrowski/Studia/Projekt/miter
ES=$S/es
D=$S/wt_es/benchmarks/early_stopping
PY=$S/venv_es/bin/python
REF=$REPO/notes/ugain/gates/H_main_524cad7.txt
grep -q "T2 end" $S/q/evening_T.out 2>/dev/null || { echo "REFUSED: block T2 has not ended (no 'T2 end' in $S/q/evening_T.out)"; exit 3; }
set -e
mkdir -p $ES
[ "$(git -C $S/wt_es merge-base HEAD 524cad740ad3c9fff918e77e8e3583441b0d02ba)" = 524cad740ad3c9fff918e77e8e3583441b0d02ba ]
[ -z "$(git -C $S/wt_es diff --name-only 524cad7 HEAD | grep -v '^benchmarks/early_stopping/')" ]   # library == 524cad7
[ -d $S/venv_es ] || cp -a $S/venv_smallbin_q $S/venv_es
[ "$($PY -c 'import sys; print(sys.prefix)')" = $S/venv_es ]
cd $S/wt_es
CMAKE_BUILD_PARALLEL_LEVEL=4 nice -n 5 $PY -m pip install --no-build-isolation --no-deps -q -C build-dir=$ES/bld_py . \
  > $ES/build.log 2>&1
cd $ES
$PY -c 'import miter, sys; assert miter.__file__.startswith(sys.prefix), miter.__file__; print(miter.__file__)'
$PY -c '
import miter, pandas
c = miter.MiterClassifier().get_params()
assert c["ctr_min_cardinality"] == 4 and c["honest_min_depth"] == "auto", c
assert pandas.__version__.startswith("3"), pandas.__version__
print("defaults ok")'
nice -n 5 $PY $S/wt_es/benchmarks/ci/model_hashes.py $ES/H_es.txt > $ES/model_hashes.log 2>&1
cmp $ES/H_es.txt $REF
nice -n 5 $PY $D/es_rules.py
nice -n 5 $PY $D/report_stats.py selftest | tee $ES/report_stats_selftest.txt
grep -q SELFTEST_OK $ES/report_stats_selftest.txt
# data: copies of the loaders and the miter-dev data cache (read-only sources)
[ -d $ES/bench ] || cp -R $S/dp/bench $ES/bench
mkdir -p $ES/raw/_data_cache $ES/smoke
rsync -a --ignore-existing $S/dp/raw/_data_cache/ $ES/raw/_data_cache/
export ES_RAW=$ES/raw ES_CACHE=$ES/raw/_data_cache BENCH=$ES/bench MITER_DEV_MEM_LIMIT_MB=3500
nice -n 5 $PY -W ignore $D/run_es.py gate --role pilot --kids 2 > $ES/gate_A0.log 2>&1
grep -q GATE_PASS $ES/gate_A0.log
# smoke: pilot pid 0 (BAF_base, binary, 1,000-row pool) (outside the decision set), LOG copy, then the audit replay
ES_RAW=$ES/smoke nice -n 5 $PY -W ignore $D/run_es.py run LOG --role pilot --pids 0 > $ES/smoke.log 2>&1
ES_RAW=$ES/smoke nice -n 5 $PY -W ignore $D/replay_es.py audit --role pilot --copy LOG > $ES/smoke_audit.log 2>&1
grep -q AUDIT_PASS $ES/smoke_audit.log
nice -n 5 $PY -W ignore $D/run_es.py scope --role suite > $ES/scope_suite.txt
nice -n 5 $PY -W ignore $D/run_es.py scope --role conf > $ES/scope_conf.txt
{ echo "GATES_OK $(date)"; echo "worktree $S/wt_es @ $(git -C $S/wt_es rev-parse HEAD)";
  echo "venv $S/venv_es miter $($PY -c 'import miter; print(miter.__file__)')";
  echo "model_hashes == $REF"; tail -1 $ES/scope_suite.txt; tail -1 $ES/scope_conf.txt; } > $ES/GATES_OK
cat $ES/GATES_OK
