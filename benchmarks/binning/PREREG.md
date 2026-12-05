# Task QB: per-feature automatic binning (MITER_EXP_QB) - loose pre-registration

Written 2026-12-05 before any QB run on the sets below (agent QB; branch exp/binning from main 5c69511).
Loose: one exploratory decision ("useful -> stage a confirmatory prereg" or "close"), not a default change.
Methodology: notes/METHODOLOGY_v2.md (miter-dev v1, A/A band, harm against noise).

## 1. What the quantizer does (code reading, 5c69511)
- Every numeric column is first coded to 16-bit codes `u` (Q16): `linear` (default) = equal-width between the
  0.01% and 99.99% quantiles; `quantile` = piecewise-linear through 257 type-7 quantiles (a rank transform);
  `auto` (per feature: quantile when some 1/16 mass slice spans < 32 of 65,535 linear codes) and
  `auto_dataset` (E17: all-quantile when the median column has log1p(kurtosis) >= 3).
- **Axis splits** use `AxisBinner` bins built on the codes with *quantile* edges (max_bin 255). A monotone
  recoding changes them only through ties: linear codes merge distinct values when the bulk of a heavy-tailed
  column sits in a few codes (hill-valley: values 0.92-1.8 all map to code 0; half the rows in codes 0-168).
- **Oblique splits** project the int16 codes themselves (`w0*c0 + w1*c1 (+ w2*c2)`) and scan **64 equal-width
  bins** between the node's projection min and max (`kObliqueBins`). So the quantizer is the projection's scale:
  with linear codes a heavy-tailed column puts most rows into one or two of the 64 bins.
- The model stores per-feature knots (`QuantizerInfo.knots`), JSON and lignum export already handle a mix of
  linear and quantile columns (`auto` uses it): no model-format change.

## 2. The rule (MITER_EXP_QB=1; label-free, per feature, per fit)
Only when `quantizer="linear"` (the default); an explicit quantile/auto/auto_dataset is never overridden.
For each numeric column of the training rows: code it linearly; count the finite rows in 64 equal-width bins of
the codes (`bin = u * 64 / 65536`, the oblique scan's resolution); `H = -sum p log p / log 64`.
**Quantile codes iff H < 0.5 and the column has >= 64 distinct finite values**; else linear.
Options (`MITER_EXP_QB="tau=T,bins=B,min_distinct=M"`) exist for later sensitivity; this prereg fixes
tau 0.5, bins 64, min_distinct 64.

Why 0.5 (label-free; outcomes not looked at except hill-valley's E2 QUANT -74.6%, disclosed): on synthetic data
H is ~1.0 uniform, 0.86-0.89 normal, 0.72-0.77 exponential, 0.49-0.63 lognormal(sigma 1), 0.08-0.33 lognormal
(sigma 2) for n 150-20k. 0.5 switches log-normal-or-heavier columns and keeps exponential-like ones; hill-valley's
100 columns have H 0.37-0.48 (all switch; at 0.4 only 12 would). On miter-dev v1 (source rows, n_train-sized
subsample; `$S/qb/feat_desc.csv`) 720 of 3,504 numeric columns switch, in 50 of 100 problems; >= half the
columns in 14 problems.

## 3. Sets
- **D**: miter-dev v1 suite, 100 problems (frozen, sha256 d66a8478...), its protocol (3 outer splits/draws, inner
  8-fold or 5x5 bagging, adaptive early stopping, lr 0.05, 1 thread). Role `suite`.
- **HV** (hill-valley-like): chosen by `select_hv_like.py` (rule in its docstring, fixed before running it: the
  miter-dev candidate pool minus miter-dev problems/families and BeyondArena duplicates; >= 8 numeric columns
  with >= 64 values and >= half of them switching; random order seed 20261205; one per family; first 6).
  Role `hv`. Hill-valley itself is miter-dev pid 49 and is reported with HV. Candidates may have been seen in
  E22-E28 (pool datasets); none was chosen by a binning outcome.

## 4. Arms
- D: `BASE` (this build, switch unset = main 5c69511 bit for bit, 62/62), `QUANT` (quantizer="quantile"),
  `QB` (MITER_EXP_QB=1; a split where no child switches any column copies BASE's result - bit-identical by
  construction, verified by a one-tree probe of every child).
- HV: `BASE`, `BASE_AA` (seed offset 7), `QUANT`, `QB`, `QB_AA`, and the mechanism arms `AXIS` (m_mult 0, no
  oblique), `QUANT_AXIS`, `QB_AXIS`.
- k-means binning: not run (not implemented; would only be worth it if QB shows that the resolution of switched
  columns matters beyond the rank transform).
- A/A band for D: 95th percentile of |BASE_AA / BASE - 1| over the D problems from the miter-dev pool run
  (notes/miter_dev/raw, build feat/vector-leaves; 98 problems: **2.96%**). Recomputed on HV from its own
  BASE/BASE_AA.

## 5. Decision ("useful" if all hold; else close with the failed-prereg analysis)
Over D problems where QB changes the model (not copied):
1. median relative error QB vs BASE <= 0;
2. no problem worse than band + 1 point (rel > +3.96%);
3. the big winners are kept: on problems where QUANT beats BASE by more than the band, QB's median gain is at
   least half QUANT's median gain there; and hill-valley QB <= -50%;
4. time: total QB seconds over D <= 1.35 x BASE (reported per problem too: QUANT on hill-valley grew to ~6k-9k
   trees and 10x time in E2).
HV is descriptive (mechanism + generalisation): reported, not part of the decision, except that a QB loss
beyond its A/A band + 1 point on an HV problem is reported as a harm.

If useful: a confirmatory prereg (fresh datasets + BeyondArena transfer, METHODOLOGY_v2 section 4) before any
default discussion. If not: analysis why (which columns, which problems), and whether a narrower rule (axis tie
repair only, oblique-only quantile view, tau sensitivity) deserves a follow-up.

## 6. Descriptive outputs
Overall (median, 90% bootstrap CI over problems, better/worse, harm count vs A/A); by bucket (kind x size bin x
natural/sub); the "when" table per problem: share of columns switched (model's n_quantile_features / numeric
columns), median and min H, median skew, tail mass (share beyond 3 IQR), row-scale spread (log10 q90/q10 of the
per-row median |x|), vs QUANT and QB gains; Spearman correlations of each descriptor with the QUANT gain.
Descriptors are shared with DP block B (oblique "when").

## 7. Compute (queued after the timing block T, through the coordinator)
`S=... $S/wt_qb/benchmarks/binning/launch_qb.sh dev 4` then `... hv 2`. Estimate from the pool's BASE times
(5.0-8.6 process-h per arm on D, largest problem relative_location_of_ct 1.4-2.3 h): BASE 5-9 + QUANT 6-12 + QB
3-6 process-h (QB fits only the ~50 changed problems) = 14-27 process-h, ~4-7 h wall on 4 workers; HV ~1-2 h
wall on 2 workers. Memory: one problem per process, 3.5 GB cap.
