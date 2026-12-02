# E24a summary: shared symmetric multiclass from K ≥ 4 (`G4`): passes

Pre-registration: `exp_e24a_mc_shared_gated_prereg.md` (frozen before stage 1).

## Stage 1: 17 fresh data sets (11 with K ≥ 4, 6 with K = 3 as the E24b reference)

`G4` (K ≥ 4): 11 data sets, 8 not near zero. Log-loss relative to `BASE`:
- median −2.38% (mean −5.79%), better on 7/8;
- worst +0.18%, none above +3%;
- one-sided Wilcoxon p = 0.0117;
- training time 0.42×.

All rules (0-3) pass.

E24b reference (K = 3, not decided on): 5 not near zero, median −0.16%, better 3/5, worst +3.15%.
`"auto"` therefore keeps K = 3 per class.

## Stage 2: benchmark gates

| rule | result | |
|---|---|---|
| 4: BeyondArena Lite, K ≥ 4 (13 tasks), median < 0 and ≥ 8 better | −4.34%, 10/13 better | pass |
| 5: miter's Elo among all methods (115 tasks), `G4` ≥ `BASE` | 1122 vs 1107 | pass |
| 6: TabArena anneal and MIC, each ≤ +3% | MIC −5.22%, anneal −0.86% | pass |

**TabArena splits:** OpenML's split endpoint was down (openml/OpenML#1341). The fold-0 splits
of MIC and anneal, the only ones TabArena lite uses, were rebuilt from 150 earlier TabArena results
per task. All 150 agree on the indices, and their labels match the data set's.

## `LIB` gate (this change)

- **The shared path is gated in the library:** `multiclass_trees="auto"` (the default) uses it for
  symmetric trees without bagging and 4 to 64 classes.
- **Bit-identity with the experiment:** predictions equal E24a's `MITER_EXP_E24=SH_RP` build at
  K = 4, 5, 8, 12 and 20.
  - Plain, `sample_weight` and early stopping on `eval_set`, each at 1 and 4 threads.
  - Native CTR on categorical features is included.
  - `"shared"` equals `SH_RP` at K = 3 too.
- **Unchanged elsewhere:**
  - `"per_class"` and K = 3 equal `main`;
  - all 62 reference models and predictions (`benchmarks/ci/model_hashes.py`) are identical to
    `main` 948dd1b.
- **Save and load** reproduce every prediction exactly.
- **Tests:** C++ 90/90; Python 308 passed, 32 skipped; ruff and mypy clean.
