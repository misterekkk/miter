#!/usr/bin/env bash
# OSR launch (notes/osr/PREREG.md). Do NOT start before the owner approves the frozen prereg.
#   bash launch_osr.sh cache     # load the miter-dev sources once (no fits; already done as the load check)
#   bash launch_osr.sh quality   # miter-dev sources: gate (must be bit-identical, else stop) -> main -> noharm; W workers
#   bash launch_osr.sh timing    # exclusive timing block: quiet machine only, one fit at a time, holds the timing lock
#   bash launch_osr.sh fresh     # secondary, descriptive: the 12 fresh OpenML datasets, main sizes (optional)
#   bash launch_osr.sh summary   # rules -> notes/osr/SUMMARY_raw.md (+ SUMMARY_fresh_raw.md)
# Restartable: finished fits are skipped. Load <= 12, free memory >= 25 %, 3.5 GB per fit, waits during any timing block.
set -u
S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
PY=$S/venv_osr/bin/python             # copy of venv_tt = miter main 524cad7 (_core sha256 in the prereg)
R=$S/wt_osr/benchmarks/osr
DEV=$S/osr/devcache                    # dev_sources.py cache output (miter-dev loaders, cap raised to 1M)
FRESH=$S/osr/data                      # select_osr.py freeze output (secondary set)
O=$S/osr/out_dev
OF=$S/osr/out_fresh
N=/Users/kacperpiotrowski/Studia/Projekt/miter/notes/osr
W=${W:-3}
COMMON="--cap-mb 3500 --max-load 12 --min-free 25 --nice 10"
mkdir -p $O $OF $N
case "${1:-quality}" in
  cache)
    bash $R/devload.sh ;;
  quality)
    # AMENDMENT_2 (draft): data provenance check before any fit (pickles, loaders, C_L pid map)
    $PY $R/verify_dev.py check $DEV $S/dpc/bench $S/dpc/dp_suite.json $N/../depth_patience/large_data \
        $R/loader_hashes.json || { echo "DATA CHECK FAILED: stop (AMENDMENT_2 §2)"; exit 1; }
    $PY $R/run_osr.py run --set gate --data $DEV --out $O $COMMON --workers $W || exit 1
    $PY $R/run_osr.py check-gate --out $O --set gate || { echo "GATE FAILED: stop, analyse (PREREG 5.1)"; exit 1; }
    $PY $R/run_osr.py run --set main --data $DEV --out $O $COMMON --workers $W || exit 1
    $PY $R/run_osr.py run --set noharm --data $DEV --out $O $COMMON --workers $W || exit 1
    rsync -a --include='*/' --include='*.json' --include='*.failmem' --exclude='*' $O/ $N/raw_dev/ ;;
  timing)
    $PY $R/run_osr.py run --set timing --data $DEV --out $O --cap-mb 3500 || exit 1
    rsync -a --include='*/' --include='*.json' --exclude='*' $O/ $N/raw_dev/ ;;
  fresh)
    $PY $R/run_osr.py run --set fresh --data $FRESH --out $OF $COMMON --workers $W --datasets codrna vehicle_sensit \
        medical_appointment_no_shows lt_vehicle_loan_default_prediction fars dgf_6af37c98_0933_4ae4_8380_5f63212fb52a \
        eda_home_mortgage_ny uber_ride_analytics public_procurement soilhydrodb || exit 1
    rsync -a --include='*/' --include='*.json' --include='*.failmem' --exclude='*' $OF/ $N/raw_fresh/ ;;
  summary)
    $PY $R/run_osr.py summarize --data $DEV --out $O --md $N/SUMMARY_raw.md
    $PY $R/run_osr.py summarize --data $DEV --out $O --md $N/SUMMARY_noC_raw.md --exclude wikipedia_talk_labels \
        tamilnadu_electricity interest_rate albert hls4ml_lhc_jets_hlf buzzinsocialmedia_twitter yolanda
    $PY $R/run_osr.py summarize --data $DEV --out $O --md $N/SUMMARY_nosim_raw.md --exclude bates_classif_20 chen_10_null
    [ -d $OF/fresh ] && $PY $R/run_osr.py summarize --data $FRESH --out $OF --md $N/SUMMARY_fresh_raw.md ;;
  *) echo "usage: $0 cache|quality|timing|fresh|summary"; exit 2 ;;
esac
