# E9 result: CTR above 16 categories becomes the default (rule 2 passed after the speed-up)

Pre-registration `exp_e9_ctr_prereg.md` (sha256 `3d5dbdcc…`, commit `1f003cd`).

**Left out:** 13 of the 15 chosen datasets ran. `kdd_el_nino-small` and `water-treatment` have
missing target values, so the fit refuses them in both arms. Selection rule 5 did not check the
target, and they are left out as the pre-registration says for failures.

## Rule 1, confirmation: pass

Decision set: 13 changed datasets, none near zero.
- wins 12, losses 1;
- median −0.53%, worst +0.27% (arsenic-male-bladder);
- one-sided Wilcoxon p = 0.0012.

| dataset | task | D0 | CTR_K16 | relative | absolute | folds better |
|---|---|---:|---:|---:|---:|---:|
| profb | binary | 0.36467 | 0.24066 | −34.01% | −0.12401 | 5/5 |
| meta | regression | 1.42906 | 1.13163 | −20.81% | −0.29744 | 4/5 |
| Traffic_violations | multiclass | 0.28534 | 0.24662 | −13.57% | −0.03872 | 5/5 |
| ipums_la_99-small | multiclass | 0.40650 | 0.39680 | −2.39% | −0.00971 | 5/5 |
| la_crimes | regression | 0.82807 | 0.81300 | −1.82% | −0.01507 | 5/5 |
| KDDCup09_upselling | binary | 0.13815 | 0.13695 | −0.87% | −0.00120 | 4/5 |
| airlines | binary | 0.30052 | 0.29894 | −0.52% | −0.00158 | 4/5 |
| ada_prior | binary | 0.10103 | 0.10075 | −0.28% | −0.00028 | 2/5 |
| Kaggle_bike_sharing_demand_challange | regression | 0.36279 | 0.36192 | −0.24% | −0.00087 | 3/5 |
| Agrawal1 | binary | 0.00732 | 0.00731 | −0.17% | −0.00001 | 2/5 |
| porto-seguro | binary | 0.39559 | 0.39503 | −0.14% | −0.00056 | 2/5 |
| LoanDefaultPrediction | regression | 1.00019 | 1.00018 | −0.00% | −0.00001 | 1/5 |
| arsenic-male-bladder | regression | 0.59444 | 0.59607 | +0.27% | +0.00163 | 3/5 |

## Rule 2, time: fail

- time per tree 2.32× (limit 1.5×);
- total 2.09× (limit 3×).

## Rule 3, no harm: met

From E8's run: median 0.00%, p(worse) 0.812, worst +4.58%.

## Rule 4, TabArena

Not run, since rule 2 failed.

## Decision

`CTR_K16` does not become the default now.

## Declared next step (before any further run)

The quality result stands. The cost is in the CTR code itself: four ordered permutations of target
statistics per candidate and tree. A speed-up that leaves every model bit-identical (checked with
model hashes and on these 13 datasets) does not change rule 1. Only rule 2 is then measured again,
on the same 13 datasets with the same rule (per tree ≤ 1.5×, total ≤ 3×). If it passes, rule 4
(TabArena) runs.

A cheaper configuration, such as `ctr_n_permutations=1`, would change the models. It is a new
candidate and needs its own confirmation on new data.

## Rule 2 measured again after the speed-up (2026-11-28)

Build: branch `exp/e9-ctrsub` (exp/e9 + CTR histogram subtraction, CTR groups of 4).
- Identity: all 130 (arm, dataset, fold) results equal to the run above (metric to 12 digits and
  tree count); 62/62 reference model hashes unchanged. Rule 1 therefore stands.
- Time, both arms in the same process, under the same load: **per tree 1.33× (limit 1.5×), total
  1.20× (limit 3×). Rule 2 passes.**
- Four folds first failed to load (OpenML downloads racing on a fresh cache) and were run again
  afterwards; their results are also identical.


## Rule 4, TabArena: pass (2026-11-28)

All 51 lite tasks, one configuration, `E9_CTR_K16` against the cached default `DEF2`
(`tabarena_speedup_e9_ctr_k16_51_summary.md`):
- median relative error +0.000% (limit +0.25%); one-sided Wilcoxon (worse) p = 0.863 (limit ≥ 0.05);
- Elo with the GBDT baselines, each run alone in the table: `CTR_K16` 1002.8, `DEF2` 1001.1
  (`CAT (default)` 996.6). Not lower;
- the 13 tasks with a categorical feature of more than 16 categories (OpenML feature metadata) are
  exactly the 13 that changed: median −0.55% (< 0), 9 better, 4 worse. Largest: Amazon_employee_access
  −25.2%, Is-this-a-good-customer −4.8%, kddcup09_appetency −3.5%; airfoil_self_noise +9.7%,
  in_vehicle_coupon_recommendation +2.8%, coil2000 +1.9%.

Training time on TabArena (8-fold bag, under other load): total 1.25×; not a TabArena rule.

## Decision

All four rules hold. `max_ctr_complexity=1, ctr_n_permutations=4, ctr_min_cardinality=16` becomes
the default.
