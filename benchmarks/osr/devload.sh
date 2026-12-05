#!/usr/bin/env bash
# OSR load check of the miter-dev sources (no fits): one process per source, nice 20, smallest first.
S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
PY=$S/venv_osr/bin/python; R=$S/wt_osr/benchmarks/osr; export BENCH=$S/dpc/bench
SUITE=$S/dpc/dp_suite.json; CL=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/depth_patience/large_data; C=$S/osr/devcache
cd $S/osr
$PY -W ignore $R/dev_sources.py list $SUITE $CL | grep n_meta | sort -t, -k1 | awk '{print}' > /dev/null
names=$($PY -W ignore - <<PYEOF
import sys; sys.path.insert(0, "$R"); import dev_sources as d
src = d.sources("$SUITE", "$CL")
for k, v in sorted(src.items(), key=lambda x: x[1]["n_meta"]):
    if d.sizes_for(v["n_meta"]): print(k)
PYEOF
)
IFS=$'\n'
for n in $names; do
  f=$C/$($PY -c "import sys; sys.path.insert(0,'$R'); import dev_sources as d; print(d.safe('''$n'''))").json
  [ -f "$f" ] && continue
  until [ "$(memory_pressure | awk -F': ' '/free percentage/{print $2+0}')" -ge 40 ]; do sleep 20; done
  echo "== $n $(date +%T) load $(sysctl -n vm.loadavg)"
  /usr/bin/time -l nice -n 20 $PY -W ignore $R/dev_sources.py cache $SUITE $CL $C "$n" 2>&1 | grep -E '^\{|Error|error|maximum resident' | tail -3
done
echo LOADCHECK_DONE
