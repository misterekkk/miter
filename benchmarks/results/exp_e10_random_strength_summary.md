# E10 result: split-selection noise does not help miter

Pre-registration `exp_e10_random_strength_prereg.md` (commit `f9bcb9e`).

## Rule 1 (confirmation, `conf`): fail

- **Decision set:** 28 datasets. 30 of 31 changed; Asteroid_Dataset and sylva_prior are near zero,
  and banknote-authentication is unchanged.
- **Result:** wins 14, losses 14; median +0.007%; worst +53.5% (Satellite, 1 − AUC 0.0086 →
  0.0132); one-sided Wilcoxon p = 0.50.
- **Largest gains:** Is_fraud −67% (5/5 folds), climate-model-simulation-crashes −18%.
- **Largest losses:** Satellite +53%, wdbc +20%, pc2 +10%, texture +6.4% (0/5 folds).
- **Time:** 0.71× per tree. D0's times are E8's, measured under another load, so this is not
  evidence of speed.

## Decision

`random_strength` stays 0 (off). Rule 1 decides the outcome, so the held-out run was stopped after
about half of its folds and TabArena is not run.

## Why it helps CatBoost and not miter (a hypothesis, not tested)

In CatBoost, switching the noise off cost a median +1.2% (18/20 datasets). miter's split search is
already randomised:
- the oblique candidates are random projections (`m_mult`), drawn anew for every tree and level;
- miter evaluates exact K1 splits where CatBoost scores CTRs;
- miter's default single model was better than CatBoost's on the same folds (median 2.1%).

The noise appears to make up for something CatBoost lacks, not to add something miter lacks.
