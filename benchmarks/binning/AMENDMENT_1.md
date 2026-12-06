# QB loose prereg - Amendment 1 (2026-12-05, owner OK): arm OBL_QBINS

Written before any OBL_QBINS run and before the queued D / HV runs. PREREG.md (sha256 1793510c...) is unchanged.
Only light checks (hill-valley pid 49, Diabetic Retinopathy pid 56, kc2 pid 240) may run before the queue;
they are reported as such and decide nothing.

## Why
Hill-valley diagnostic (3 splits, before this amendment): QUANT -73.8%, QB = QUANT; AXIS +235%, QUANT_AXIS +229%.
The whole gain is in the oblique splits, whose projections of linear codes are scanned in 64 EQUAL-WIDTH bins.

## Design (switch MITER_EXP_OBL_QBINS=1; unset / "0" = off)
- Codes and axis splits are untouched (today's linear Q16 codes).
- Symmetric-tree oblique search only: for every candidate direction, the level's valid projections (the same
  int64 projections of the linear codes) are sorted and binned into ~64 equal-count bins: edge i =
  sorted[i * v / 64], i = 1..63, ties collapsed, unused edges padded with pmax + 1 (`oblique_equal_count_edges`,
  `oblique_qbin_index` in core/oblique.hpp). The scan is unchanged; the threshold of a split after bin b is edges[b].
- Chosen over "project per-feature rank codes used only for oblique": that needs a second code matrix AND per-feature
  knots stored for the oblique nodes (a model-format change, lignum too). Equal-count bins keep the stored split a
  threshold on exactly the projection used at predict time ("p < thr", int64 of the linear codes): **no model-format
  change**, predict path untouched.
- What it does not do: the projection itself is still on linear codes (a heavy-tailed column still dominates a
  projection's VALUE); only the candidate thresholds follow the data's mass. So it isolates "threshold placement"
  from "projection scale" (QUANT changes both).
- Implementation: when the switch is on, the search takes the existing exact int64 projection path (the k>3
  fallback, scalar) with equal-count bins; one sort per candidate per level. The sampled path
  (oblique_sample_rows, > 65,536 rows) keeps equal-width bins for its exact refit (not reached on miter-dev, cap
  25k). Leaf-wise trees unchanged.
- Slower (scalar path + a sort per candidate): time is reported; rule 4 (time <= 1.35x) applies.

## Arm and decision
`OBL_QBINS` = {env MITER_EXP_OBL_QBINS=1}, on D (all 100 problems: it changes every model with oblique splits) and HV.
Decision rules of PREREG section 5 apply to it unchanged, over all D problems (not only "changed" ones):
median <= 0; no problem > band + 1 (3.96%); QUANT winners: OBL_QBINS median gain >= half QUANT's, hill-valley
<= -50%; time <= 1.35x BASE. Reported next to QUANT and QB. If both QB and OBL_QBINS are "useful", the
follow-up prereg compares them (and QB+OBL_QBINS) on fresh data.

## Gates (done before any run)
Unset: model_hashes 62/62 identical to main 5c69511. Set: 46/62 lines change (the oblique configurations),
1 thread == 4 threads (8,000 x 7, parallel candidate path), save -> load, pickle, lignum == miter evaluator
(test_lignum_parity.py with the switch set: 25 passed), C++ unit test: 6,400 distinct heavy-tailed projections
-> exactly 100 per bin; ties collapse to the pad. C++ 109/109, Python 393 passed.

## Compute
OBL_QBINS adds one arm to `launch_qb.sh dev` and `hv` (order: BASE, QUANT, QB, OBL_QBINS). Its time per problem
from the light checks (see report); estimate updated there.
