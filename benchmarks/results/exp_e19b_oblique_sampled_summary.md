# E19b summary: the audit's fixes of the sampled oblique search

**Pre-registration:** `exp_e19b_oblique_sampled_prereg.md`.
- sha256 `2d88d13ce5304ad2ca4d4528be1536384f826a14c79a361bfcecd9ca6754a985`, commit `18d344e`.
- The experiment ran on that build. There were 80 results and no failure.
- The raw output of `bench_exp_e19b.py summarize` is at the end.

**Outcome:** all three fixes are adopted, as one change. They are:
- L2 scaled to the sample;
- a sample spread with one row per block at a hashed offset;
- a single-value projection with missing rows kept in the exact pass.

Only nodes above `oblique_sample_rows` (65,536 rows) are affected.

## Confirmation set: passes

8 new OpenML datasets with 77k–96k training rows, so the sampled search runs at the root. All 8
changed. drug-directory is near zero.

| rule | required | result |
|---|---|---|
| changed, not near zero | ≥ 4 | 7 |
| median relative error | ≤ +0.1% | +0.004% (3 better, 4 worse) |
| worst dataset | ≤ +2% | +1.74% (methane_emissions_rice_crop) |
| total time | ≤ 1.2× | 0.92× (largest per dataset 1.20×) |

The one-sided Wilcoxon p (better) is 0.77. It is reported only: this is a consistency fix, tested
for non-inferiority.

## Library code

The switch became library code (26084e4):
- **Reference hashes:** the library build gives the same 62 reference hashes as the switch arm.
  6 of them differ from `main`; these configurations use a small `oblique_sample_rows`.
- **Confirmation set:** arm `LIB` reproduced `E19B` bit for bit on all 40 folds (metric, AUC and
  number of trees).

## TabArena: passes

51 lite tasks, early stopping "adaptive", against the cached `E18`. The full per-task table is in
`tabarena_speedup_e19b_51_summary.md`.

| rule | required | result |
|---|---|---|
| median relative error | ≤ +0.25% | +0.000% (1 better, 49 identical, 1 worse; worst +0.03%) |
| one-sided Wilcoxon (worse) | p ≥ 0.05 | p = 0.75 |
| Elo, table with the GBDT baselines | ≥ `E18` | **1067.2 vs 1067.2** (CAT tuned 1093.3, CAT default 986.0) |

- Elo in the table of all 120 methods: 1361.1 for both (positions 51 and 52).
- As expected, only the tasks with more than 65,536 rows in a bagged fit could change:
  customer_satisfaction_in_airline (−0.22%) and GiveMeSomeCredit (+0.03%).
- The training time ratio of 0.90× in total is mostly noise between two runs on different nights.
  Tasks whose models are identical also show 0.76–1.03×.

## Raw output (`bench_exp_e19b.py summarize`)

```
E19B vs BASE (noninf): 8 datasets, 8 changed, near zero ['drug-directory']
  decision set (7): wins 3, losses 4; median +0.004%, worst +1.74%; one-sided Wilcoxon (better) p 0.7656
  rule (noninf): PASS
  time: total 0.92x, largest per dataset 1.20x
  dataset                                  kind       BASE       E19B      rel        abs folds-better time
  drug-directory                           mc      0.00665    0.00664   -0.15%   -0.00001 2/5 0.89x (near zero)
  FOREX_eurchf-minute-Close                clf     0.47864    0.47805   -0.12%   -0.00059 4/5 1.20x
  federal_election                         reg     0.82062    0.82035   -0.03%   -0.00027 4/5 1.00x
  light_inferred                           reg     0.86104    0.86101   -0.00%   -0.00003 3/5 0.83x
  opensubtitles_inferred                   reg     0.66913    0.66916   +0.00%   +0.00003 2/5 0.93x
  criteo-uplift-balanced                   mc      0.72079    0.72085   +0.01%   +0.00006 2/5 1.08x
  RandomRBF_0_0                            mc      0.20432    0.20480   +0.24%   +0.00048 0/5 0.91x
  methane_emissions_rice_crop              reg     0.08938    0.09093   +1.74%   +0.00155 1/5 0.92x
```
