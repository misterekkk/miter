# E26 pre-registration: CatBoost's small-data mechanisms in miter

**Status:** frozen 2026-12-02, approved by the owner, before any stage-1 run. Its sha256 is recorded in the commit
that follows the freeze.

**Runs so far:**
- hash and threading checks;
- one timing run on synthetic data (n = 300 / 3,000 / 30,000).

No run on any real dataset.

**Code (branch `exp/e26-cb-mech`, from origin/main 948dd1b):**
- cc6260b: the switch;
- 3c941d9: one noise stream per candidate;
- 9881596: `Z` also for regression;
- be0bb7d and fdeb410: runner queue and summary guard. These are the last code commits before the
  freeze.

Runner: `benchmarks/bench_exp_e26.py` (smoke-tested: all 21 arm × dataset combinations on one
binary, one regression and one multiclass dataset; the switch check refuses a mismatch).

**Stage-2 set** (`benchmarks/e26_set.json`, commit bc36641): 47 of the 48 quota places filled.
- Tier 1 (fresh): 31 datasets. Tier 2 (reused): 16.
- 108 datasets were rejected.
- One place is short: binary 501-1000 has 5 of 6.

**Stage-3 runner smoke test** (2026-12-02, fake candidates: binary `R,Z`, regression `R` gated):
- two BeyondArena tasks through the queue, both arms;
- a second queue run skipped everything;
- the summary printed every rule and the Elo, and rule 0 caught the incomplete run;
- the switch checks refuse a wrong value, a type with no candidate, and `--kind` with `BASE`.

**Stacking rule** (template §3a): if E24a passes and enters `main` before E26's confirmation,
this branch is rebased onto it, and E26's multiclass `BASE` becomes `SH_RP` for K >= 4.

## 1. The change

Switch `MITER_EXP_E26`, a comma-separated list of tokens. Unset: bit-identical to `main`.

| token | mechanism | applies to |
|---|---|---|
| `R` | split-score noise as CatBoost's `random_strength = 1`, faithful: one draw per (candidate, threshold) for axis and oblique candidates (the threshold is chosen on noisy scores), then a fresh draw per candidate to compare candidates | symmetric trees, all tasks |
| `R1` | per-candidate draw only (E10's scheme, but per oblique direction, not once per level) | symmetric, all tasks |
| `Z` | boosting starts from 0, not from the class prior (classification) or the weighted mean (regression) | every tree type, all tasks |
| `U` | classification split scores with unit hessians (the sample weight); leaf values stay Newton | symmetric, binary, multiclass |

**Noise, as in CatBoost** (source read 2026-12-02; see IDEAS):
- sd per tree = RMS(g) / sqrt(mean h) × 1 / (1 + exp(round × learning_rate − ln n)).
- The noise is added to sqrt(level score), the scale of CatBoost's Cosine score. Under `U`,
  mean h = 1 and the scale is exactly CatBoost's.
- Relative to the score, the noise falls as 1/√n, so it is strong on tiny data and nearly off on
  large data, by design.
- **Simplifications against CatBoost:**
  - categorical (K1) and CTR candidates get only the per-candidate draw; CTR only on the level's
    CTR winner;
  - with `oblique_sample_rows` active (large n), the direction is chosen on the sample without
    noise, and the exact refit carries the noise;
  - the stored split gain (feature importance, CTR combination ranking) is the noisy one, as in
    CatBoost.

**Checks done:**
- Unset: 62/62 reference hashes are equal to origin/main 948dd1b.
- Set (`R`, `R1`, `Z`, `U`, `R,Z,U`): predictions are equal at 1 and 4 threads.
- `R`, `R1` and `U` leave leaf-wise trees unchanged. `Z` changes the starting value for every tree
  type.
- `U` leaves regression bit-identical: the hessians are already the sample weights. Checked again
  after `Z` was extended (see below).
- `Z` does not change a balanced binary task (prior 0).
- **`Z` on regression** (owner, 2026-12-02; commit after bc36641):
  - With the switch unset, the 62 reference hashes are still equal.
  - `Z` and `R,Z` on regression give equal predictions at 1 and 4 threads.
  - Synthetic check (y mean 50, 150 trees, no early stopping): RMSE 1.114 for `BASE`, 1.105 for
    `Z`.
  - Note: CatBoost's default for RMSE is `boost_from_average = True`, which starts from the mean,
    so `Z` on regression is not CatBoost's behaviour. It is tested because it might help anyway
    (owner).
- An unknown token raises.

**Fit time** (synthetic binary data, 200 trees, 1 thread; another job ran on the machine):

| rows | `R1` | `R` |
|---:|---:|---:|
| 300 | 1.20× | 1.32× |
| 3,000 | 1.11× | 1.21× |
| 30,000 | 1.03× | 1.05× |

**History:**
- E10 (bb95448, failed, e896d71) tested `R1`'s scheme on 28 mostly mid-size datasets and got a
  median of +0.007% (14/14).
- The CatBoost factorial (`scratchpad/gap/fact_summary.txt`, 25 tiny binary datasets) found these
  effects of switching each mechanism off:

  | mechanism | effect | worse on |
  |---|---:|---:|
  | random_strength | +4.35% | 22/25 |
  | start from 0 | +1.48% | 19/25 |
  | MVS | +0.73% | — |
  | Cosine | +0.41% | — |

  Interactions were under 1%.
- Hypothesis: the mechanisms help on **tiny** data (where E10 did not look) and are neutral on
  large data.

## 2. Stage 1: development and pick (seen data, does not count as evidence)

**Sets** (all seen; same loader, folds and protocol as E25):
- **Binary and regression:** E25's dev set (80) plus E25's set (29) = 109 datasets (52 binary,
  57 regression), of which 52 have at most 1,000 rows (the gap diagnostic's set).
- **Multiclass:** E24a's stage-1 set (17), all arms on per-class trees. `SH_RP` is not combined
  here. If E24a passes, its interaction with E26 is checked in E26's `LIB` gate.

**Arms (9):**
- `BASE`;
- the 2³ factorial of `R`, `Z` and `U`: `R`, `Z`, `U`, `R,Z`, `R,U`, `Z,U`, `R,Z,U`;
- `R1` (reference, not decided on: the factorial is built on `R`).
- Regression runs `BASE`, the 2² factorial of `R` and `Z` (`R`, `Z`, `R,Z`) and `R1`. `U` is
  bit-identical to `BASE` there.

**Protocol:** E25's: 5 folds, early stopping 50 on the validation split, 1 thread, 3 seeds per fold
(random_state = 10 × fold + seed, the same for every arm), each fit in its own process with the
switch checked on entry.
- **Scheduling (mechanical; it does not change any result):** one shared queue of (dataset, fold)
  jobs, largest first (rows × √features). Each worker takes the next job and runs the job's arms
  back to back. Finished fits are skipped, so an interrupted run resumes.
- Stage 3 uses the same kind of queue over (benchmark, arm, type, task). The `BASE` and `C` runs of
  a task are queued next to each other.
- A fit's result does not depend on which worker runs it. Only wall time does, and time is
  compared within a (dataset, fold), whose arms run back to back.

**Errors:**
- binary: 1 − AUC;
- multiclass: log-loss;
- regression: RMSE.

Relative error per dataset is (arm − BASE) / BASE, as a mean over 5 folds × 3 seeds. Near zero
(left out): E25's thresholds (binary 0.005, regression 0.01) and E24a's for multiclass (0.05).

**Pick rule (fixed now, before any run):**
1. **Noise variant:** `R`, CatBoost's scheme. `R1` is reported, to compare with E10.
2. **Main effect of each mechanism** (from the factorial, so R means the chosen variant): for each
   dataset, the mean over the other factors' cells of log(err with) − log(err without).
   - `R` and `Z` over all datasets;
   - `U` over classification datasets only.
3. **Per task type** (binary, multiclass, regression; owner, 2026-12-02): a weak result on one
   type does not sink the others. A mechanism is kept **for a type** if, on that type's datasets
   of at most 1,000 rows, its main effect has median < −0.3% and is better on ≥ 55% of them, and
   on that type's datasets above 1,000 rows its median is ≤ +0.25%.
   - `U` can be kept only for binary and multiclass; `R` and `Z` for any type.
4. **Candidates:** `C_bin`, `C_mc` and `C_reg`, each the mechanisms kept for its type. A type with
   nothing kept stops at stage 1. Its result is reported and nothing is confirmed for it.

**Owner decisions (2026-12-02):**
- The size criterion in rule 3 (≤ 1,000 rows), decided per task type, is kept.
- `Z` is also tested on regression. `U` is not: it is bit-identical there.

## 3. Stage 2: confirmation on fresh data

**Set** (`select_e26_set.py`, rules in its docstring; loader `e26_sources.py`): OpenML, PMLB and
UCI, binary, multiclass and regression.
- **Hard-excluded**, by name, family and fingerprint:
  - E26's development set (E25's dev and confirmation sets, E24a's stage 1; this includes the gap
    diagnostic and the factorial);
  - E8's sets, which E10 used for random_strength;
  - BeyondArena and TabArena, which are stage 3's gates.
- **Tier 1, fresh:** never seen in any experiment.
- **Tier 2, reused** (owner, 2026-12-02): datasets of earlier experiments (E7-E24) that have nothing
  to do with R, Z or U. They are used only where tier 1 cannot fill a quota, in a fixed random
  order. The summary reports results per tier.
- Synthetic generators are left out (PMLB toys, Friedman `fri_*`, `BNG*`).
- **Pool** (metadata, before loader checks): 194 tier-1 and 224 tier-2 candidates.

Quotas per task type × size stratum:

| | 150-500 | 501-1000 | 1001-10k | > 10k |
|---|---:|---:|---:|---:|
| binary | 6 | 6 | 4 | 3 |
| regression | 6 | 6 | 4 | 3 |
| multiclass | 3 | 3 | 2 | 2 |

That is 48 datasets. Shortfalls are reported, not filled by hand. Multiclass is thin because the
fresh multiclass pool is nearly exhausted (E24a).

**Protocol:** as stage 1, with arms `BASE` and each type's candidate, on that type's datasets;
3 seeds; time measured on a quiet machine.

**Decision rule, separately for each type with a candidate (all must hold for that type):**
1. Every dataset of the type is complete in both arms.
2. **Small data** (≤ 1,000 rows, not near zero): median relative error < 0, and one-sided
   Wilcoxon p below the Holm threshold over the types tested (0.05 / m for the smallest p, with m
   types having a candidate).
   - Smallest achievable p: binary and regression 1/2^12 ≈ 0.0002; multiclass 1/2^6 ≈ 0.016.
   - So multiclass passes only with all 6 small datasets better, or nearly all if m = 1. Its
     power is low; the fresh multiclass pool is nearly exhausted.
3. **Larger data** (> 1,000 rows): median ≤ +0.25%; this is a no-harm bound.
4. **Bounds:** worst dataset ≤ +5%, and at most 2 datasets of the type above +3%.
5. **Time:** total over the type ≤ 1.35× `BASE`.

**Fallback, fixed now:** if rule 2 passes and only rule 3 fails for a type, the size-gated
variant (the type's mechanisms only below 10,000 training rows) passes if rule 3 holds for it on
the same runs. The large stratum's datasets are then unchanged by construction, so this is checked
directly. No other rescue is allowed.

Medians per stratum are reported, not decided on.

## 4. Stage 3: benchmark gates (after a stage-2 pass)

Runner: `benchmarks/tabarena/run_e26_stage3.py` (`plan`, `run`, `summarize`). The types that
passed stage 2 and their switch values are read from `benchmarks/e26_passed.json`, which stage 2's
summary writes.

Both arms run fresh on the same build, as in E24a's stage 2.
- **`BASE`** runs every task.
- **`C`** runs once per passed type, on that type's tasks only, because the switch is read once
  per process. On every other task `C` is `BASE` (the switch unset is bit-identical), and the
  `BASE` row is used.
- **A type passed through the fallback** (size gate) runs `C` on tasks of fewer than 10,000 rows
  in total. Larger tasks count as unchanged. This is approximate: tasks of 10,000 to about 12,500
  rows have fewer than 10,000 training rows, so the library gate would change them.
- **"Changed tasks"** are the tasks of the passed types (after the gate). Near-zero tasks are left
  out of relative errors with the same cut-offs as stages 1-2: binary 1 − AUC 0.005, multiclass
  log-loss 0.05. Regression in these benchmarks is unnormalised RMSE, so it has no cut-off.

Rules (all must hold):
0. Both arms complete on all 115 BeyondArena and all 51 TabArena tasks.
1. **BeyondArena Lite:** median relative error < 0 on the changed tasks of at most 1,000 rows.
2. **BeyondArena Lite:** miter's all-methods Elo with `C` ≥ with `BASE`, over all 115 tasks.
3. **TabArena lite**, on the changed tasks: median relative error ≤ +0.25%, and no task worse
   than +5%.

Reported, not decided on: medians per type and per size stratum, and train time C / BASE on the
changed tasks.

**Power, for example with binary and regression passing:**
- BeyondArena Lite has 57 binary, 35 regression and 23 multiclass tasks. 21 binary and 10
  regression tasks have at most 1,000 rows.
- TabArena lite has 30 binary, 13 regression and 8 multiclass tasks, of which 5 have at most
  1,000 rows. Its rule is therefore a no-harm bound on mostly mid and large data.

Stage 3 takes about one night: the full BeyondArena Lite run took about 3.5 h per arm on 6 static shards (the queue removes their idle tail), plus TabArena lite. It runs only after a stage-2 pass.

## 5. Gate after a pass

`LIB`:
- the chosen mechanisms become library defaults (params, not the env switch);
- they reproduce `C` bit for bit on stage 2;
- regression and leaf-wise trees are unchanged except where `C` changes them (`R` changes
  symmetric regression; `Z` changes the start for every tree type and task);
- if E24a has passed, `SH_RP` × `C` is checked on E24a's stage-1 set (no worse than `SH_RP`
  alone: median ≤ +0.25%).

## 6. Estimated time

- **Stage 1:** 126 datasets (52 binary, 57 regression, 17 multiclass); 9 arms (5 for regression) × 5 folds × 3 seeds. About 3-5 h on 4 workers; the larger E25
  datasets dominate.
- **Stage 2:** 48 × 2 arms; about 1-2 h.
- **Stage 3:** about one night (BeyondArena about 3.5 h per arm, plus TabArena lite).

## 7. Out of scope (later, in IDEAS order)

- MVS (bootstrap; the factorial gave +0.73%), alone and for speed on large data.
- HON2/HON3 and adaptive depth: the other tool against split-selection optimism. E26 tests
  random_strength first, as decided.
- A minimum tree count / internal CV when the validation split is tiny (backache).
- Synthetic benchmark validation (owner's idea, 2026-12-02; see IDEAS).
