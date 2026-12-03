# E27b pre-registration: honest stop below a minimum depth (symmetric trees)

**Status:** frozen 2026-12-03, approved by the owner, before any run on real data.

**Runs so far:** checks and a smoke test (below). No run on a real dataset.

**Code** (branch `exp/e27b-mindepth`, from origin/main b66abac, which includes E24a):
- E27's four commits, cherry-picked unchanged;
- 95bf67e: the switch;
- a3559fa: the runner `benchmarks/bench_exp_e27b.py`, a copy of `bench_exp_e27.py` with the arms
  and the pick changed.

## 0. Why (E27's stage-1 failure, analysed 2026-12-03)

E27 (`H`) stopped at stage 1 for every type. It failed the large-data rule: the large-data median
had to be ≤ +0.25%. The harm is not noise: it is the same sign on every seed, and the bootstrap
CI excludes 0 for binary and regression.

| type | small: median H | large: median H | large, seeds 0/1/2 | large, 90% CI |
|---|---|---|---|---|
| binary | −0.83% | +1.45% | +2.3 / +0.4 / +1.9 | [+0.2, +2.1] |
| multiclass | −4.37% (seeds −3.5 / −4.8 / −4.4) | +0.86% | +1.2 / +0.9 / +0.5 | [−0.1, +1.9] |
| regression | −0.19% | +0.68% | +1.2 / +1.6 / +0.9 | [+0.3, +4.5] |

Source: `notes/analysis_2026-12-03/`.

**The losses concentrate on data with deep interactions:**

| dataset | type | H | HN | BASE → H trees |
|---|---|---|---|---|
| HMEQ | binary | +85% | +1% | 960 → 1193 |
| gina | binary | +40% | +20% | |
| debutanizer | regression | +33% | +1% | 2355 → 1375 |
| SAT11 | regression | +24% | +0.4% | |
| appliances | regression | +17% | +2% | 4130 → 2476 |
| puma32H | regression | +15% | −0.1% | 664 → 275 |

- `HN` (choose on half A, never stop) is close to `BASE` on most of these. So the **stop** does the
  damage, not the choice on half the rows.
- Reading: a split whose own gain is small but which opens an interaction one or two levels lower
  has honest gain ≈ 0 on B. The tree then stops at depth 0 to 2.
- These trees add little. Early stopping then ends the model with fewer trees, at a worse error.

**Hypothesis:** keeping the first k levels unconditionally protects these interactions, while the
stop still trims the noisy deep levels where small data gains.

## 1. The change

`MITER_EXP_E27` gains the values `H1` … `H5`. The values `H` and `HN`, and the unset build, are
unchanged.

- **`Hk`:** as `H` (every level chosen on half A; leaf values on all rows), but levels 1…k are
  always kept. The honest stop is tested only for levels k+1 and below.
- **`H0` is `H`:** with k = 0 no level is protected, which is E27's arm. There is no separate value
  `H0`; the reference arm is `H`.
- **Arms decided on:** `H2` and `H3`. The others exist for later.
- **Scope:** as E27, symmetric trees, every task.
  - On main, multiclass with K ≥ 4 classes uses the shared structure (E24a), which grows on the
    sketch gradient through the same `grow_tree`, so the change applies there.
  - Leaf-wise trees are unchanged.

**Checks done (2026-12-03):**
- Unset: 62/62 reference hashes are equal to main (b66abac).
- `H` gives the same predictions as E27's build (948dd1b base) for binary and regression.
  Multiclass differs, as expected: its base changed with E24a.
- `H1`, `H2`, `H3`, `H5`, `HN`: predictions are equal at 1 and 4 threads (binary, multiclass,
  regression), and save/load is exact.
- `H6` raises.
- Tree depths on synthetic binary data:

  | arm | n | depth: trees |
  |---|---|---|
  | `H` | 3,000 | 0: 115, 1: 52, 2: 34, … |
  | `H2` | 3,000 | 2: 86, 3: 46, 4: 32, 5: 18, 6: 15 |
  | `H3` | 3,000 | 3: 83, … |

- **Smoke test:** 3 tiny dev datasets × 4 arms, 180 fits. The dev summary and pick work, and so do
  the conf run and summary with fake candidates.

## 2. Stage 1: pick (seen data, not evidence)

**Set:** E26's development set (`e26_dev_set.json`, 126 datasets), the same as E27.

- This set is **doubly seen**: E27's results on it motivated E27b.
- So stage 1 only picks k. The evidence is stage 2.

**Arms:** `BASE`, `H2`, `H3`, and `H` (reference, E27's arm rerun on the new base).

**Protocol:** E27's, unchanged:
- 5 folds, early stopping 50, 1 thread, 3 seeds per fold;
- one process per fit, with the switch checked on entry;
- shared queue, largest first.

**Errors and near-zero cut-offs:** as E27.

**Pick rule** (fixed now, before any run), per task type:
1. Each of `H2` and `H3` is **kept** if, against `BASE`:
   - on that type's datasets of ≤ 1,000 rows, the median relative error is < −0.3% and it is better
     on ≥ 55% of them;
   - on datasets above 1,000 rows, the median is ≤ +0.25%.
2. If both are kept, the candidate is the one with the lower small-data median; a tie goes to `H3`.
   If neither is kept, the type stops at stage 1.
3. **Reported, not decided on:**
   - `H`;
   - time and median trees per arm;
   - fits at the tree cap;
   - per-seed medians.

## 3. Stage 2: confirmation (fresh data)

**Set:** `e27_set.json`, E27's confirmation set, 47 datasets. No experiment has run on it: E27
stopped at stage 1.

| type | 150-500 | 501-1000 | 1001-10k | >10k |
|---|---|---|---|---|
| binary | 6 | 5 | 4 | 3 |
| regression | 6 | 6 | 4 | 3 |
| multiclass | 3 | 3 | 2 | 2 |

- 13 of these datasets (tier 3) were in E26's confirmation set. E26 failed and is not in `main`, so
  `BASE` holds nothing confirmed on them.
- E26's `R` was run on them. That has nothing to do with depth or honest splits.

**Decision rule:** E27's rules 1-5, unchanged. All must hold for a type:
1. every dataset complete;
2. small data (≤ 1,000 rows): median < 0, and one-sided Wilcoxon p under Holm over the types tested;
3. large data: median ≤ +0.25%;
4. worst dataset ≤ +5%, and at most 2 datasets above +3%;
5. total time ≤ 1.35× `BASE`.

The fallback with a size gate below 10,000 training rows is allowed, as in E26 and E27.

## 4. Stage 3 and `LIB`

As E27 §4-5. `Hk` would become a parameter, for example `honest_split=True` with
`honest_min_depth=k`, reproducing `C` bit for bit.

## 5. Estimated time

| stage | estimate |
|---|---|
| stage 1 | 126 datasets × 4 arms × 15 fits. `H2` and `H3` grow deeper trees than `H`, so about 1.5 h on 4 workers. |
| stage 2 | about 1 h |
| stage 3 | one night |

## 6. Known limit, left for later

- The first k levels are still **chosen** on half A. `HN` shows this costs a little on large binary
  data (+0.84%).
- A variant choosing levels 1…k on all rows, and only the deeper levels on A, needs the histogram
  source to change inside a tree.
- It is a separate experiment if E27b's stage 2 fails on large data only.
