# E27 pre-registration DRAFT: honest split selection (UnbiasedGBM, two-part form) in symmetric trees

**Status:** frozen 2026-12-02, approved by the owner, before any run on real data. Its sha256
is recorded in the commit that follows the freeze.

**Runs so far:**
- hash, threading and save/load checks;
- synthetic runs (below).

No run on any real dataset.

**Code (branch `exp/e27-honest`, from origin/main 948dd1b):**
- 6f1ba50: the switch;
- cf5a403: the runners and the set selection.

**Runners:**
- `benchmarks/bench_exp_e27.py` (stages 1-2, shared queue).
- `benchmarks/tabarena/run_e27_stage3.py` (stage 3).
- Both are copies of E26's, which were smoke-tested, with the switch, arms and pick changed.
- Smoke test (2026-12-02): `bench_exp_e27.py` on 3 tiny dev datasets (binary, multiclass,
  regression), all 135 fits, and the summary with trees and cap hits.

**Stacking rule** (template §3a):
- If E26 (or E24a) passes and enters `main` before E27's stage 2, this branch is rebased onto it
  and its `BASE` is rebuilt.
- The honest gain must then use `main`'s split score: with `U`, Σ G_A·G_B/(W + λ) (see §1).
- Stage 1 runs on today's `main`. If the rebase changes `BASE`, stage 1's pick stands, and stage
  2 confirms against the new `BASE`.

## 1. The change

`MITER_EXP_E27` takes one value. Unset, the build is bit-identical to `main`.

- **`H`:**
  - Each tree splits its rows at random into halves A and B, using a hash of (random_state, tree,
    original row index).
  - Every level, both candidate and threshold, is chosen on A only. A's rows keep their g and h;
    B's are set to zero.
  - The level is kept only if its **honest gain** on B is > 0: Σ_children G_A·G_B/(H + λ) −
    Σ_parents G_A·G_B/(H + λ), with H on all rows.
  - Otherwise the level is undone and the tree stops, so each tree's depth comes from the data.
  - Leaf values use all rows.
- **`HN`** (reference, not decided on): the same choice on A, but every level is kept. It
  separates the cost of choosing on half the rows from the effect of the stop.
- This is UnbiasedGBM's two-part form (Zhang, Zhang, Li, IJCAI 2023: D1 = D2, their best). The
  three-part form (HON3) is left for later.
- **Scope:** symmetric trees, every task. Leaf-wise trees are unchanged.
- **Simplifications:**
  - B rows still count for `min_data_in_leaf`. `min_sum_hessian` sees A's hessians.
  - A CTR registered by a level that is then undone stays in the model unused.

**The mechanism does not depend on the loss.** It needs only that A and B are independent random
halves of the node's rows: then E[G_A·G_B] = E[G_A]·E[G_B], and a useless split has expected
honest gain 0.

**If the split score changes on `main`:**
- With `U`: Σ G_A·G_B/(W + λ).
- With Cosine: leaf values a_A fitted on A, scoring B's gradients:
  Σ a_A,l·G_B,l / √(Σ a_A,l²·W_l), minus the same for the parents.

**Checks done (2026-12-02):**
- Unset: 62/62 reference hashes are equal to origin/main 948dd1b.
- `H` and `HN`: predictions are equal at 1 and 4 threads on binary, multiclass and regression.
- Save and load reproduce the predictions exactly, including trees of depth 0.
- An unknown value raises.

**Tree depths under `H`** (synthetic binary, defaults, early stopping; `BASE` is always 6):

| n | depth 0 / 1 / 2 / 3 / 4 / 5 / 6 |
|---:|---|
| 300 | 11 / 28 / 17 / 7 / 7 / 3 / 2 |
| 3,000 | 59 / 37 / 18 / 23 / 8 / 10 / 9 |
| 20,000 | 78 / 38 / 20 / 17 / 12 / 10 / 63 |

**Synthetic, 8 data seeds** (binary, 20 features, 1 − AUC; not evidence):

| n | `H` | `HN` | trees (median), `H` / `HN` / `BASE` |
|---:|---|---|---|
| 300 | median −2.3%, 4/8 better | +0.6%, 3/8 | 126 / 80 / 50 |
| 3,000 | median −0.9%, 6/8 better | +0.1%, 4/8 | 418 / 212 / 175 |

- `H` needs 2-2.5× more trees, which are shallower; a tree of depth 0 is a constant.
- Per tree, `H` is faster: in the smoke test the time was about 0.35× `BASE`.

## 2. Stage 1: development and pick (seen data, does not count as evidence)

**Set:** E26's development set, unchanged: 126 datasets (52 binary, 57 regression, 17
multiclass). It is seen data, and E26 runs on it the same night.

**Arms:** `BASE`, `H`, and `HN` (reference), for every task type.

**Protocol:**
- E26's: 5 folds, early stopping 50 on the validation split, 1 thread, 3 seeds per fold
  (random_state = 10 × fold + seed, the same for every arm).
- Each fit runs in its own process, with the switch checked on entry.
- Jobs come from a shared queue, largest first, with a (dataset, fold)'s arms back to back.

**Errors:** binary 1 − AUC, multiclass log-loss, regression RMSE/std. Near zero (left out): binary
0.005, regression 0.01, multiclass 0.05.

**Pick rule (fixed now, before any run), per task type:**
- `H` is kept for a type if, relative to `BASE`:
  - on that type's datasets of at most 1,000 rows, the median relative error is < −0.3% and `H`
    is better on ≥ 55% of them;
  - on its datasets above 1,000 rows, the median is ≤ +0.25%.
- Types where `H` is kept go to stage 2. The others stop, and their result is reported.
- **Reported, not decided on:**
  - `HN`;
  - time and median trees per arm;
  - fits at the tree cap (5,000).

## 3. Stage 2: confirmation on fresh data

**Set** (`select_e27_set.py`, owner's option (a), seed 27; loader `e26_sources.py`):
- **Hard-excluded:**
  - E27's development set (= E26's; E25 also tested depth rules);
  - E26's confirmation set (E26 confirms on it, and E27's `BASE` may contain what is chosen
    there);
  - E8's sets (E8 tested depth rules);
  - BeyondArena and TabArena (stage 3's gates).
- Tier 1 fresh, then tier 2 reused (OpenML datasets of E7-E24 that have nothing to do with depth
  or honest splits).
- Quotas as E26: binary and regression 6/6/4/3, multiclass 3/3/2/2.
- Pool before loading: 157 tier-1 and 207 tier-2 candidates.
- Tiers 1 and 2 gave 34 datasets (20 reused). The 501-1000 stratum stayed almost empty:
  binary 0/6, regression 0/6, multiclass 1/3.
- **Tier 3 (owner, 2026-12-02):** `add_e27_tier3.py` fills only the 501-1000 stratum, up to its
  quota, from E26's confirmation set.
  - It skips fingerprints already chosen, and uses seed 27 when E26 offers more than the room.
  - It added 13: binary 5 (E26 had only 5), regression 6, multiclass 2.
- **Final set: 47/48** (`e27_set.json`); the missing one is binary 501-1000.
- **Consequence:** these 13 datasets confirm both E26 and E27. If E26 passes and is rebased in
  before E27's stage 2, E27's `BASE` includes a change already confirmed on them. E27 is then
  measured against that `BASE`, so its effect is still a separate comparison; this is written down,
  not corrected.

**Decision rule, per type with a candidate (all must hold):** E26's rules 1-5, unchanged:
1. Every dataset is complete.
2. Small data (≤ 1,000 rows): median < 0, and one-sided Wilcoxon p under Holm over the types
   tested.
3. Larger data: median ≤ +0.25%.
4. Worst dataset ≤ +5%, and at most 2 datasets above +3%.
5. Total time ≤ 1.35× `BASE`.

The fallback with a size gate below 10,000 training rows is allowed, as in E26.

## 4. Stage 3: benchmark gates (after a stage-2 pass)

As E26's §4, with `run_e27_stage3.py`:
- BeyondArena Lite: median < 0 on changed tasks of ≤ 1,000 rows, and Elo `C` ≥ `BASE`.
- TabArena lite: median ≤ +0.25% on changed tasks, and the worst task ≤ +5%.

## 5. Gate after a pass (`LIB`)

- `H` becomes a parameter, for example `honest_split=True`, not the env switch. It reproduces `C`
  bit for bit on stage 2.
- **Model format:** symmetric trees of depth 0 to 6 already load and predict (checked). lignum,
  miter's separate inference library, must be checked too.

## 6. Estimated time

- **Stage 1:** 126 datasets × 3 arms × 5 folds × 3 seeds, about 40% of E26's stage 1. `H` is
  faster per fit, so about 2-3 h on 4 workers.
- **Stage 2:** about 1-2 h.
- **Stage 3:** one night.

## 7. Later (one at a time; template §3a)

- HON3 (stop on a third part);
- A:B = 2:1;
- a new A/B split per level;
- with MVS;
- leaf-wise trees (per node);
- depth-0 runs as a stopping signal (backache).
