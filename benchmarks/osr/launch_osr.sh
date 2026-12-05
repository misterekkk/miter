#!/usr/bin/env bash
# OSR launch (notes/osr/PREREG.md). Do NOT start before the owner approves the frozen prereg.
#   bash launch_osr.sh quality   # gate set (must be bit-identical, else stop) -> main -> noharm; W workers (default 3)
#   bash launch_osr.sh timing    # exclusive timing block: quiet machine only, one fit at a time, holds the timing lock
#   bash launch_osr.sh summary   # rules -> notes/osr/SUMMARY_raw.md
# Restartable: finished fits are skipped. Load <= 12, free memory >= 25 %, 3.5 GB per fit, waits during any timing block.
set -u
S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
PY=$S/venv_osr/bin/python             # copy of venv_tt = miter main 524cad7 (_core sha256 in the prereg)
R=$S/wt_osr/benchmarks/osr
D=$S/osr/data                          # frozen by select_osr.py freeze (manifest sha256 in the prereg)
O=$S/osr/out
N=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/osr
W=${W:-3}
COMMON="--data $D --out $O --cap-mb 3500 --max-load 12 --min-free 25 --nice 10"
mkdir -p $O $N
case "${1:-quality}" in
  quality)
    $PY $R/run_osr.py run --set gate $COMMON --workers $W || exit 1
    $PY $R/run_osr.py check-gate --out $O --set gate || { echo "GATE FAILED: stop, analyse (PREREG 5.1)"; exit 1; }
    $PY $R/run_osr.py run --set main $COMMON --workers $W || exit 1
    $PY $R/run_osr.py run --set noharm $COMMON --workers $W || exit 1
    rsync -a --include='*/' --include='*.json' --include='*.failmem' --exclude='*' $O/ $N/raw/ ;;
  timing)
    $PY $R/run_osr.py run --set timing --data $D --out $O --cap-mb 3500 || exit 1
    rsync -a --include='*/' --include='*.json' --exclude='*' $O/ $N/raw/ ;;
  summary)
    $PY $R/run_osr.py summarize --data $D --out $O --md $N/SUMMARY_raw.md ;;
  *) echo "usage: $0 quality|timing|summary"; exit 2 ;;
esac
