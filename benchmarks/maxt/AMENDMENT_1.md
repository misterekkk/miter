# MAXT AMENDMENT_1 (2026-12-05 ~22:50, owner OK) — exclude darwin (pid 39) and movement_libras (pid 71)

**What:** pids 39 (darwin, binary, n_fit 116, 450 features) and 71 (movement_libras, multiclass 15 classes, n_fit 240)
are removed from the run and from every summary (all arms, incl. references).

**Why (runtime, not results):** in BASE (main 524cad7 default) these fits run to the ~10,000-round cap (8,303 and
9,598 trees; 1,500 s and 928 s per split single-threaded) because early stopping does not fire — the audit's
BOOST B1 (absolute tolerance 1e-12), seen also on binary. Together they were ~70-75% of the run's CPU time
(~13 of ~17 process-h). Their result would also come from a build with a known ES bug. They are to be re-checked
on the integrated build (notes/INTEGRATION_PLAN.md).

**Not looked at:** no error value, no arm comparison was read to decide this; only tree counts and seconds of BASE
splits (run log time column and the trees column of the CSV) were used. Only BASE had run for these pids.

**Code:** run_maxt.py skips EXCLUDED_PIDS = {39, 71}; summarize_maxt.py drops them after load. Workers on these pids
killed at the time of this amendment (no marker written; BASE s0 CSVs of both remain on disk and are ignored).
Other hard cases with high round counts (hill-valley, regime_alimentaire: 7-10k trees but <= 150 s) stay in.
Suite left at 31 problems.
