# E8 verdict: no default changes

Pre-registration `exp_e8_defaults_prereg.md` and amendments 1–3. Confirmation on `conf` (H1–H3, 31
datasets) and `ctr_conf` (H4, 6 datasets, 5 loadable); no-harm check on the 32 held-out datasets
(`colleges_aaup` does not load: a class with one row, left out in every arm, as the
pre-registration says). Error is TabArena's: 1 − AUC for binary tasks, log-loss for multiclass,
RMSE / std for regression. `banknote-authentication` has AUC 1 in both arms and counts as a tie.

## Confirmation (rule 1: median < 0 and Holm-corrected Wilcoxon over the changed datasets, worst ≤ +5%; rule 2: time ≤ 1.5×)

| arm | hypothesis | changed | wins | median | worst | one-sided p | Holm threshold | time | rule 1 | rule 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `MSHFIX01_CLF` | H3 primary | 26/26 | 18 | −0.61% | +4.15% | 0.0146 | 0.0071 | 0.73× | fail (p) | pass |
| `DEPTH_T1000` | H1 primary | 5/30 | 5 | −3.48% | −0.83% | 0.0312 | 0.0083 | 1.00× | fail (p) | pass |
| `DEPTH_T4000` | H1 secondary | 18/30 | 13 | −2.70% | +49.7% (madeline) | 0.0368 | 0.0100 | 0.77× | fail | pass |
| `CTR_K16` | H4 primary | 5/5 | 4 | −12.1% | +0.83% | 0.094 | (no test, rule 1 for H4) | 1.57× | pass | **fail** |
| `MSH_ADAPT` | H3 secondary | 20/30 | 11 | −0.15% | +10.1% (Asteroid_Dataset) | 0.392 | | 0.78× | fail | pass |
| `MSHFIX` | H3 secondary | 20/30 | 8 | +0.02% | +10.1% (Asteroid_Dataset) | 0.636 | | 1.05× | fail | pass |
| `LR_N10K` | H2 primary | 8/30 | 3 | +0.22% | +2.31% | 0.926 | | 0.77× | fail | pass |

Holm step-down over the seven tests stops at the first one (`MSHFIX01_CLF`, p = 0.0146 > 0.05/7);
nothing is confirmed. `CTR_K16` meets H4's rule 1 but fails the time rule.

## Held-out 32 (rule 3: median ≤ +0.25%, Wilcoxon (worse) p ≥ 0.05, worst ≤ +5%), reported for all arms

| arm | median | p (worse) | worst |
|---|---:|---:|---:|
| `DEPTH_T1000` | 0.00% | 0.975 | +2.15% (forest_fires) |
| `LR_N10K` | 0.00% | **0.031** | **+5.72%** (fps_benchmark) |
| `MSHFIX01_CLF` | −0.15% | 0.892 | **+20.8%** (sick) |
| `CTR_K16` | 0.00% | 0.812 | +4.58% (cylinder-bands) |
| `DEPTH_T4000` | 0.00% | 0.797 | **+13.5%** (sick) |
| `MSHFIX` | 0.00% | 0.180 | **+5.37%** (car) |
| `MSH_ADAPT` | 0.00% | 0.812 | +1.15% (spambase) |

## Decision

No candidate is adopted; the defaults stay as they are, and the `enforce_min_hessian` and
`ctr_min_cardinality` options stay off. TabArena (rule 4) is not run.

## Observations (post hoc, for the next pre-registration, not decisions)

- **Near-zero errors make relative error unstable.** The largest swings are on datasets whose
  error is close to zero:
  - Asteroid_Dataset: 1 − AUC 0.00033, `MSHFIX` +10%;
  - Is_fraud: from −58% to +7% depending on the arm;
  - shuttle and wall-robot: log-loss ≤ 0.01, per-fold changes from −16% to +26%.

  The next pre-registration should check the per-fold sign consistency and the absolute change,
  and report near-zero datasets separately.
- **Depth 4 on small data helps where there are few interactions and hurts where there are many.**
  madeline (a synthetic set built on feature interactions) is +49.7% with depth 4. A rule on n
  alone is not enough.
- **CTR above 16 categories is the one large effect**:
  - musk −99%, open_payments −43%, RelevantImagesDatasetTEST −12%;
  - most of its extra time is more trees before early stopping (musk 2847 → 4076, the model keeps
    improving), not slower trees, except open_payments (6.2×).
- **The `min_sum_hessian_in_leaf` fix alone (`MSHFIX`) is neutral** (median +0.02%). The bug changes
  few models at the default bound 1e-3, so its practical effect is small.
