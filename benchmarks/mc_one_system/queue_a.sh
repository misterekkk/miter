#!/bin/zsh
# letter diagnosis, E24 splits (full letter, fold 0), one fit at a time, guarded 3.5 GB
S=${S:?set S to the scratchpad}; cd $S/mc1/diag; export MC1_RAW=$S/mc1_raw
run() { # venv name json
  nice -n 10 $S/$1/bin/python $S/newton/guard.py 3500 "$2" -- $S/$1/bin/python -W ignore letter_diag.py "$3" --e24 --draws ${DRAWS:-0} --out e24_diag.jsonl
}
A='"n_estimators":20000,"early_stopping_rounds":"adaptive"'
run venv_mc1 SH_cap '{"name":"SH_cap","params":{"multiclass_trees":"shared","n_estimators":20000}}'
run venv_mc1 SH_ad "{\"name\":\"SH_ad\",\"params\":{\"multiclass_trees\":\"shared\",$A}}"
run venv_mc1 SH_d7 "{\"name\":\"SH_d7\",\"params\":{\"multiclass_trees\":\"shared\",\"max_depth\":7,$A}}"
run venv_mc1 SH_d8 "{\"name\":\"SH_d8\",\"params\":{\"multiclass_trees\":\"shared\",\"max_depth\":8,$A}}"
run venv_mc1 SH_lr10 "{\"name\":\"SH_lr10\",\"params\":{\"multiclass_trees\":\"shared\",\"learning_rate\":0.1,$A}}"
run venv_mc1 SH_mdl20 "{\"name\":\"SH_mdl20\",\"params\":{\"multiclass_trees\":\"shared\",\"min_data_in_leaf\":20,$A}}"
run venv_smallbin_q SH_R "{\"name\":\"SH_R\",\"env\":{\"MITER_EXP_E26\":\"R\",\"MITER_EXP_GATE\":\"mc:10000000\"},\"params\":{\"multiclass_trees\":\"shared\",$A}}"
run venv_smallbin_q SH_Z "{\"name\":\"SH_Z\",\"env\":{\"MITER_EXP_E26\":\"Z\",\"MITER_EXP_GATE\":\"mc:10000000\"},\"params\":{\"multiclass_trees\":\"shared\",$A}}"
run venv_mc1 PC_ad "{\"name\":\"PC_ad\",\"params\":{\"multiclass_trees\":\"per_class\",$A}}"
echo QUEUE_A_DONE
