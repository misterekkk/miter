#!/bin/zsh
# letter diagnosis, miter-dev pilot letter (1000 train rows, 3 draws x 8 children, runner protocol), guarded
S=${S:?set S to the scratchpad}; cd $S/mc1/diag; export MC1_RAW=$S/mc1_raw
run() { nice -n 10 $S/$1/bin/python $S/newton/guard.py 3500 "$2" -- $S/$1/bin/python -W ignore letter_diag.py "$3" --draws 0,1,2 --children all --out dev_diag.jsonl; }
run venv_mc1 dSH_cap30k '{"name":"dSH_cap30k","params":{"multiclass_trees":"shared","n_estimators":30000}}'
run venv_mc1 dPC '{"name":"dPC","params":{"multiclass_trees":"per_class"}}'
echo QUEUE_C_DONE
