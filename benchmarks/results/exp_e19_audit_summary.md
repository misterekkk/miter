# E19 summary: the audit's model-changing fixes (part a)

**Pre-registration:** `exp_e19_audit_prereg.md`.
- sha256 `340e2defec5dd7409002e39f9a2bc394b857e8a128e7ab0ec5815b973d5f9905`, commit `1a1c0c1`;
- the experiment ran on that build;
- 480 results, no failure.

The raw output of `bench_exp_e19.py summarize` is at the end.

| hypothesis | result | decision |
|---|---|---|
| H1 exact bins | passes the confirmation rules, fails the TabArena Elo rule (−1.4) | **not adopted** |
| H2 categorical `min_data_per_group` fallback | changes no dataset | **not adopted** |
| H3 encoder threshold `n // 20` (on top of H2) | worst dataset +3.69% (limit +2%); H2 not adopted | **not adopted** |
| H4 leaf-wise parent L2 | passes non-inferiority | **adopted** (leaf-wise only) |

## H1: `EXACT_BINS` against `BASE`

### Confirmation set: passes

| rule | required | result |
|---|---|---|
| changed, not near zero | ≥ 4 | 6 of 7 changed (national-longitudinal-survey-binary is near zero) |
| median relative error | < 0 | −0.151% |
| datasets better | ≥ half | 4 of 6 |
| worst dataset | ≤ +2% | +0.18% (compass) |
| total time | ≤ 1.2× | 0.94× |

The one-sided Wilcoxon p is 0.109 (reported only).

Before TabArena, the switch became library code. That build reproduced `EXACT_BINS` bit for bit on all 80 folds: metric, AUC and number of trees.

### TabArena: fails (51 lite tasks, early stopping "adaptive", against the cached `E18`)

The full per-task table is in `tabarena_speedup_e19_51_summary.md`.

| rule | required | result |
|---|---|---|
| median relative error | ≤ +0.25% | +0.000% (18 better, 10 identical, 23 worse; mean +0.02%, worst +1.10%) |
| one-sided Wilcoxon (worse) | p ≥ 0.05 | p = 0.28 |
| Elo, table with the GBDT baselines | ≥ `E18` | **1069.3 vs 1070.7** (CAT tuned 1093.3, CAT default 986.0) |

Elo in the table of all 120 methods: 1359.8 (position 52) vs 1361.5 (51).

The Elo difference is far inside the intervals (about ±50–70), but the rule fixed beforehand is "not lower", so exact bins are not released.

Exact bins change most tasks: 41 of 51, against 7 of 16 datasets in the confirmation set. On TabArena the changes cancel out, so the confirmation set's gain was not reproduced:
- largest gains: diabetes −1.6%, maternal_health_risk −1.1%, Bioresponse −0.9%;
- largest losses: Marketing_Campaign +1.1%, taiwanese_bankruptcy_prediction +1.0%, qsar-biodeg +0.8%.

## H2: `CAT_FB` against `BASE`: no effect

The fallback lowers `min_data_per_group` when a categorical split would have fewer than two groups. It changed no fold of the 16 datasets. In the 62 reference models it changes 2. The rule needs at least 4 changed datasets, so it is not adopted and the code is removed.

## H3: `CAT_FB_ENC` against `CAT_FB`: fails

| dataset | relative error |
|---|---:|
| soybean | −18.5% |
| dgf_96f4164d | −3.7% |
| pak_cities | −2.9% |
| Accidents_Prediction_Dataset | +1.7% |
| Mammographic-Mass-Data-Set | +3.7% |

Over these 5 changed datasets, the median is −2.90% and the worst is +3.69%, above the +2% limit. H3 also required H2 to be adopted. Not adopted; the code is removed.

The large gains on small multiclass data (soybean) suggest that rare categories matter there. A narrower rule could be a later, separately pre-registered experiment.

## H4: `LW_L2` against `LW`: adopted

| rule | required | result |
|---|---|---|
| changed, not near zero | ≥ 4 | 4 of 6 changed (mushroom and national-longitudinal-survey-binary near zero) |
| median relative error | ≤ +0.1% | −0.104% |
| worst dataset | ≤ +2% | +0.04% (shrutime) |
| total time | ≤ 1.2× | 0.86× |

The leaf-wise many-category split now scores the parent with `lambda_l2 + cat_l2`, like the children, as the symmetric learner already did. Default (symmetric) models are unchanged; 2 of the 62 reference models (leaf-wise) change.

On the datasets whose bins did not change, the library build reproduced `LW_L2` bit for bit. On the others it differed only because that build also had exact bins.

## Shipped with E19, outside the hypotheses

Neither change alters a model trained without sample weights; all 62 reference hashes are unchanged by both.

- **Rows with `sample_weight` 0 are dropped before training.**
  - Before, they still shaped the bins, the categories kept, the CTR statistics, the row counts of `min_data_in_leaf`, the adaptive early-stopping rounds and the classes. A weight of 0 was therefore not the same as removing the row, although the release notes said it was.
  - A label seen only in such rows is no longer a class of the model. Before, `classes_` listed it while `predict_proba` had no column for it.
  - Found because exact bins made sklearn's `check_sample_weight_equivalence` fail.
- **`feature_importances_` counts each symmetric tree level once.**
  - A level's split is stored in each of its 2^d nodes, so it was counted 2^d times.
  - The gain importance already counted it once.

## Raw output

```
EXACT_BINS vs BASE (improve): 16 datasets, 7 changed, near zero ['national-longitudinal-survey-binary']
  decision set (6): wins 4, losses 2; median -0.151%, worst +0.18%; one-sided Wilcoxon (better) p 0.1094
  rule (improve): PASS
  time: total 0.94x, largest per dataset 1.27x
  dgf_96f4164d-956d-4c1c-b161-68724eb0ccdc mc      6.37280    6.28367   -1.40%   -0.08914 3/5 1.11x
  Accidents_Prediction_Dataset             clf     0.51085    0.50926   -0.31%   -0.00159 1/5 1.27x
  beijing_pm                               reg     0.39503    0.39424   -0.20%   -0.00080 4/5 0.93x
  nwtco                                    reg     0.88928    0.88840   -0.10%   -0.00088 4/5 1.05x
  shrutime                                 reg     0.78747    0.78768   +0.03%   +0.00021 1/5 0.87x
  compass                                  reg     0.81652    0.81802   +0.18%   +0.00149 1/5 0.81x
  national-longitudinal-survey-binary      clf     0.00000    0.00001  +60.02%   +0.00000 0/5 1.14x (near zero)
  (9 datasets unchanged)

CAT_FB vs BASE (improve): 16 datasets, 0 changed, near zero []
  time: total 0.96x, largest per dataset 1.18x

CAT_FB_ENC vs CAT_FB (improve): 16 datasets, 5 changed, near zero []
  decision set (5): wins 3, losses 2; median -2.900%, worst +3.69%; one-sided Wilcoxon (better) p 0.3125
  rule (improve): FAIL
  time: total 0.92x, largest per dataset 1.60x
  soybean                                  mc      0.25453    0.20733  -18.54%   -0.04720 4/5 1.04x
  dgf_96f4164d-956d-4c1c-b161-68724eb0ccdc mc      6.37280    6.13794   -3.69%   -0.23486 4/5 0.85x
  pak_cities                               reg     0.89624    0.87025   -2.90%   -0.02599 5/5 1.60x
  Accidents_Prediction_Dataset             clf     0.51085    0.51966   +1.72%   +0.00881 2/5 0.81x
  Mammographic-Mass-Data-Set               clf     0.14393    0.14925   +3.69%   +0.00531 1/5 1.16x
  (11 datasets unchanged)

LW_L2 vs LW (noninf): 16 datasets, 6 changed, near zero ['mushroom', 'national-longitudinal-survey-binary']
  decision set (4): wins 3, losses 1; median -0.104%, worst +0.04%; one-sided Wilcoxon (better) p 0.1875
  rule (noninf): PASS
  time: total 0.86x, largest per dataset 1.13x
  Midwest_Survey                           mc      3.61948    3.60181   -0.49%   -0.01767 3/5 0.94x
  compass                                  reg     0.81574    0.81432   -0.17%   -0.00141 3/5 0.89x
  Mammographic-Mass-Data-Set               clf     0.15409    0.15404   -0.03%   -0.00005 2/5 0.93x
  shrutime                                 reg     0.79211    0.79240   +0.04%   +0.00029 2/5 0.90x
  (10 datasets unchanged)
```
