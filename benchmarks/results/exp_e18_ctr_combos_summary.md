# E18 summary: CTR feature combinations by default

Pre-registration: `exp_e18_ctr_combos_prereg.md` (sha256 `9a5a3fce0c68d28587d5806638c98fac7db706cdc59f9944bb3c07723b670386`,
commit `5bdef68`), run on that build. 150 results, no failure. Raw output of `bench_exp_e18.py summarize`
at the end.

## H1: `K2P4G` against `K1` — passes all three rules; the new default

| rule | required | result |
|---|---|---|
| changed, not near zero | ≥ 4 | 6 of 6 |
| median relative error | < 0 | −0.200% |
| datasets better | ≥ 2/3 | 5 of 6 |
| worst dataset | ≤ +3% | +0.04% (delays_zurich_transport) |
| total time | ≤ 1.3× | 0.99× |
| largest per dataset | ≤ 2× | 1.42× (essex-house-prices-2025) |

One-sided Wilcoxon (better), reported only: p = 0.031.

The gains are small and consistent: −0.09% to −0.34%, better in 3–4 of 5 folds on each of the five
winners. Before TabArena, the gate and the bound became the library default
(`max_ctr_complexity=2`, `ctr_max_combo_partners=4`, `ctr_combo_min_rows=1000`), and an arm with
the new defaults and no options reproduced `K2P4G` bit for bit on all 30 folds (metric, trees and
number of CTR pairs).

### Rule 3: TabArena (51 lite tasks, early stopping "adaptive", against the cached `MITER_DEF_AGES`)

Full per-task table: `tabarena_speedup_e18_51_summary.md`.

| rule | required | result |
|---|---|---|
| median relative error | ≤ +0.25% | 0.000% (13 better, 32 identical, 6 worse; mean −0.66%) |
| one-sided Wilcoxon (worse) | p ≥ 0.05 | p = 0.986 |
| tasks with a categorical feature of > 16 categories (13) | median < 0 | −0.79% (10 better, 1 worse) |
| tasks with < 1000 training rows (10; 14 counting the rows of each bagged fit) | median ≤ +0.25% | 0.00%, all identical (the gate) |
| Elo, table with the GBDT baselines | ≥ `MITER_DEF_AGES` | 1072.1 vs 1049.8 (CAT tuned 1093.3, CAT default 986.0) |

Elo in the table of all 120 methods: 1361.3 (position 51) vs 1342.0 (55); CAT (default) 1338.7.

Largest changes: Amazon_employee_access −19.7%, customer_satisfaction_in_airline −5.4%,
Is-this-a-good-customer −2.5%, in_vehicle_coupon_recommendation −2.2%, online_shoppers_intention
−1.8%; worst splice +2.25%, E-CommereShippingData +0.66%. anneal and credit-g, which made
`max_ctr_complexity="auto"` fail its confirmation, are unchanged (the gate).

Training time was 0.63× `MITER_DEF_AGES`'s, also on tasks whose models are identical, so the
difference is the machine's load, not the change (E18 on the 6 datasets: 0.99×). The 1–2 h estimate
of the pre-registration was wrong: the run took about 30 min (3 shards).

## H2: the gate (reported)

Not informative, as the pre-registration expected: every training part has at least 1000 rows,
so `K2P4` = `K2P4G` in every fold.

## H3: bagged-rows CTR statistics — fails, not adopted

`BAG_FIX` against `BAG` (both `K2P4G` with `bagging_fraction=0.7`): 0 of 6 better, median +0.195%
(rule ≤ +0.1%), worst +1.21% (fliarbi-layoffs-2019-2026); total time 1.41×, up to 3.40×, since
bag-dependent CTR columns cannot be cached. The experimental switch is removed. Computing the
ordered statistics over all rows is not a harmful leak here: each row still sees only the targets
of rows before it in the permutation, and out-of-bag rows add data to the statistics.

## Raw output

```
E18; error = 1 - AUC (binary), log-loss (multiclass), RMSE / std (regression); negative = better

K2P4G vs K1: 6 datasets, 6 changed, near zero []
  decision set (6): wins 5, losses 1; median -0.200%, worst +0.04%; one-sided Wilcoxon (better) p 0.0312
  time: total 0.99x, largest per dataset 1.42x
  dataset                          kind        K1     K2P4G      rel        abs folds-better time
  fliarbi-layoffs-2019-2026        reg    0.97884   0.97549   -0.34%   -0.00335 3/5 1.13x
  essex-house-prices-2025          reg    0.67337   0.67171   -0.25%   -0.00167 4/5 1.42x
  pbcseq                           reg    0.18020   0.17981   -0.22%   -0.00039 4/5 0.92x
  Dota2-Games-Results-Data-Set     clf    0.38739   0.38667   -0.19%   -0.00072 3/5 1.02x
  hcdr                             reg    0.96516   0.96427   -0.09%   -0.00089 4/5 0.91x
  delays_zurich_transport          reg    0.89064   0.89102   +0.04%   +0.00037 2/5 1.00x

BAG_FIX vs BAG: 6 datasets, 6 changed, near zero []
  decision set (6): wins 0, losses 6; median +0.195%, worst +1.21%; one-sided Wilcoxon (better) p 1.0000
  time: total 1.41x, largest per dataset 3.40x
  dataset                          kind       BAG   BAG_FIX      rel        abs folds-better time
  hcdr                             reg    0.96499   0.96521   +0.02%   +0.00022 2/5 1.38x
  essex-house-prices-2025          reg    0.67353   0.67385   +0.05%   +0.00033 2/5 2.85x
  Dota2-Games-Results-Data-Set     clf    0.38614   0.38681   +0.17%   +0.00067 1/5 1.37x
  delays_zurich_transport          reg    0.88695   0.88888   +0.22%   +0.00193 3/5 1.64x
  pbcseq                           reg    0.19815   0.19874   +0.30%   +0.00059 2/5 1.05x
  fliarbi-layoffs-2019-2026        reg    0.96476   0.97642   +1.21%   +0.01166 2/5 3.40x

K2P4 vs K2P4G: 6 datasets, 0 changed, near zero []
  time: total 1.01x, largest per dataset 1.13x
  dataset                          kind     K2P4G      K2P4      rel        abs folds-better time
  Dota2-Games-Results-Data-Set     clf    0.38667   0.38667   +0.00%   +0.00000 0/5 1.01x (unchanged)
  delays_zurich_transport          reg    0.89102   0.89102   +0.00%   +0.00000 0/5 0.89x (unchanged)
  essex-house-prices-2025          reg    0.67171   0.67171   +0.00%   +0.00000 0/5 1.13x (unchanged)
  fliarbi-layoffs-2019-2026        reg    0.97549   0.97549   +0.00%   +0.00000 0/5 0.99x (unchanged)
  hcdr                             reg    0.96427   0.96427   +0.00%   +0.00000 0/5 1.09x (unchanged)
  pbcseq                           reg    0.17981   0.17981   +0.00%   +0.00000 0/5 1.01x (unchanged)

K2P4 vs K1: 6 datasets, 6 changed, near zero []
  decision set (6): wins 5, losses 1; median -0.200%, worst +0.04%; one-sided Wilcoxon (better) p 0.0312
  time: total 1.01x, largest per dataset 1.61x
  dataset                          kind        K1      K2P4      rel        abs folds-better time
  fliarbi-layoffs-2019-2026        reg    0.97884   0.97549   -0.34%   -0.00335 3/5 1.12x
  essex-house-prices-2025          reg    0.67337   0.67171   -0.25%   -0.00167 4/5 1.61x
  pbcseq                           reg    0.18020   0.17981   -0.22%   -0.00039 4/5 0.93x
  Dota2-Games-Results-Data-Set     clf    0.38739   0.38667   -0.19%   -0.00072 3/5 1.04x
  hcdr                             reg    0.96516   0.96427   -0.09%   -0.00089 4/5 1.00x
  delays_zurich_transport          reg    0.89064   0.89102   +0.04%   +0.00037 2/5 0.89x
```
