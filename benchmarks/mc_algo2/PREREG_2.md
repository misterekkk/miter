# mc2 prereg: shared multiclass algorithm variants (SH_HW, SH_ORTHO, SH_FH, SH_TB, SH_FH+X)

Written by agent MC2 on 2026-12-05 before any run of these arms on these sets (only synthetic gate data and
unit tests ran). Owner-approved idea list: `ALGO_REVIEW.md` §4. Rule: METHODOLOGY_v2 §4 with the
amendments in §7. Freeze = `PREREG_2.sha256` (this file + the package files in §11), recorded before the
run; a copy of this file is committed as `benchmarks/mc_algo2/PREREG_2.md` on `exp/mc-algo2`.

## Glossary

| name | meaning |
|---|---|
| K | number of classes |
| shared tree | one symmetric tree per round for all K classes, K leaf values per leaf |
| per-class (PC) | K trees per round, one per class (today's default at K = 3) |
| sketch | the 1-D split target of a shared round: s_i = sum_k v_k g_ik, today v ~ N(0, I) fresh per round, unit hessians |
| diagonal leaf | today's leaf: class k gets -lr G_k / (H_k + lambda), H_k = sum 2 p (1 - p) (the factor-2 bound) |
| BASE | main 524cad7 with shared trees for every K (`multiclass_trees="shared"`: forced at K = 3, = today's auto at K >= 4) |
| BASE_AA | BASE with seeds + 7 (A/A noise floor) |
| BASE_PC | main 524cad7 defaults (per-class at K = 3); K = 3 only; reported and used for the K = 3 adoption check |
| SH_HW | hessian-weighted sketch: the sketch's hessian is sum_k v_k^2 h_ik / sum_k v_k^2 (h = today's 2p(1-p), weights included) |
| SH_ORTHO | sketch directions cycle through a random orthonormal basis of the zero-sum subspace, re-drawn every K - 1 rounds, scaled by sqrt(K - 1) |
| SH_FH | full-Hessian Newton leaves (CatBoost MultiClass): v_l = -lr (sum_{i in l} w_i (diag p_i - p_i p_i^T) + lambda I)^-1 G_l, Cholesky, K <= 16; K > 16 keeps the diagonal leaf |
| SH_TB | tree-budget stopping for shared fits: patience x K rounds, round cap x min(K, 3) = 30,000 here |
| SH_FH_X | stage 2: SH_FH + the better of SH_HW / SH_ORTHO (§3) |
| capped | problems where the round cap binds (fixed list, §4); reported separately |
| rel | 100 (arm log loss / BASE log loss - 1); negative = better |

## 1. The change

Four switches, each read once per fit from the environment, each changing only shared multiclass fits
(`use_shared_multiclass()` true); per-class, binary and regression fits are untouched:

| switch | value in this test | code (src/core) |
|---|---|---|
| `MITER_EXP_SH_HW` | 1 | booster.cpp, sketch row loop |
| `MITER_EXP_SH_ORTHO` | 1 | booster.cpp sketch draw; `ortho_sketch_direction` in shared_multiclass_exp.hpp |
| `MITER_EXP_SH_FH` | 1 | booster.cpp `full_hessian_leaves`; `cholesky_solve_spd` / `full_hessian_newton_step` |
| `MITER_EXP_SH_TB` | 3 | booster.cpp round loop and patience check |

- SH_FH: the softmax Hessian is singular (H 1 = 0); lambda_l2 (3, the symmetric default) makes S + lambda I
  positive definite, so the Cholesky always succeeds; a non-SPD system (lambda <= 0) falls back to the
  diagonal leaf. Because G is zero-sum and (S + lambda I) 1 = lambda 1, the step is zero-sum. SH_FH uses the
  **true** Hessian p(1 - p) on the diagonal (no factor 2), as CatBoost does, so it changes both "full vs
  diagonal" and the step size (ALGO_REVIEW's SH_FH_D2 sub-arm is not run; see §9).
- Model format unchanged: leaves are still K values per leaf (format 3, same vector-tree layout); the
  training evaluator and lignum prediction agree to 0.0 on a non-CTR fit with all switches on.
- **Correctness checks done (REPORT_2.md):** switches unset: the 62 reference hashes
  (`benchmarks/ci/model_hashes.py`) equal main 524cad7 (and agent UG's `H_main_524cad7.txt`), and 36 extra
  shared-fit hashes (`h_shared.py`: K 3 forced / 5 / 9 / 20 / 6 at 20k rows, weights, CTR, early stopping)
  equal main. Each switch set: the 62 standard lines unchanged (no shared fit there), shared lines changed
  (FH: all but K = 20, as designed), predictions identical at 1 and 4 threads. Save/load (JSON, binary)
  and pickle exact. Full-Hessian leaf values equal numpy's `solve` (C++ unit test on 4 systems up to K = 16;
  Python end-to-end on round 2 of depth-2 fits, K 3 / 4 weighted / 6). C++ 111/111, Python 404 passed.

## 2. Development evidence (does not count)

No run of any of these arms exists. Motivation (ALGO_REVIEW §2): in mc1 the K = 3 harm of shared trees sat on
cap-bound problems (capped median +11.4%, uncapped -0.24%); single-tree multiclass needs 2-7x the rounds of
one-vs-all; CatBoost ships full-Hessian leaves; the sketch is blind to one class pair in ~1 round of 5 at
K = 3. Data seen before: all 34 problems were in mc1 (same splits, same runner), so BASE behaviour per
problem is known (that is how the capped list was fixed).

## 3. Arms

All on one build (`exp/mc-algo2`, venv `$S/venv_mc2`), arms in `mc2_arms.json`:

| arm | switches / params | runs on |
|---|---|---|
| BASE | multiclass_trees = "shared" | all 34 |
| BASE_AA | BASE, seeds + 7 | all 34 |
| BASE_PC | none (today's default) | 15 K = 3 problems |
| SH_HW | BASE + `MITER_EXP_SH_HW=1` | all 34 |
| SH_ORTHO | BASE + `MITER_EXP_SH_ORTHO=1` | all 34 |
| SH_FH | BASE + `MITER_EXP_SH_FH=1` | all 34 |
| SH_TB | BASE + `MITER_EXP_SH_TB=3` | all 34 |
| SH_FH_X (stage 2) | BASE + `MITER_EXP_SH_FH=1` + the switch of X | all 34, only if run (below) |

**Stage 2 rule (fixed now, applied by `mc2_summarize.py --stage2` after stage 1):** X = the one of SH_HW /
SH_ORTHO with the lower median rel on its scope; SH_FH_X runs only if SH_FH's median and X's median are
both < 0; else it is not run and counts as failed (p = 1) in Holm.
**SH_VEC** (exact vector gain) is not built: it runs as a later, separate prereg only if SH_ORTHO's median on
the uncapped K = 3 problems is < 0 (ALGO_REVIEW: SH_ORTHO is its cheap proxy).

## 4. Sets

The mc1 sets unchanged (`mc1_suite.json` sha256 683d3d22...; splits from the miter-dev protocol):
- **K = 3 (15):** 70 balance-scale, 72 seeds, 75 ann_thyroid, 200 BraidFlow, 201 cmc, 202 hayes-roth,
  203-205 Interest_Rate 500 / 1,000 / 3,000, 206 MyIris, 207 new_thyroid, 208 penguins, 209 PopularKids,
  210 Waveform, 211 Wholesale.
- **K >= 4 (19):** 14-16 kr-vs-k (K 18), 17-19 ldpa (11), 20-22 Dry Bean (7), 69, 71 movement_libras (15),
  73, 74, 76 JapaneseVowels (9), 77, 78, 79 nursery (4), 80, 81.
- **Capped (fixed before the run, 7):** K = 3 {200, 206, 207, 208} (mc1 BASE: >= 20% of children at the
  10k cap, ALGO_REVIEW §2.1a); K >= 4 {71, 76, 79} (`capped_set.py`, mc1). **Uncapped = the other 27.**
- Letter (pid 13 / full) is not included (K = 26: SH_FH does not apply; diagnosed in mc1).
- Size strata of the 34 outer training sizes (very small <= 500, of which 4 below 150 / small 501-1,000 /
  mid 1,001-10,000 / large > 10,000): 16 / 5 / 12 / 1. No quota (reused set); the summary prints n_train.

## 5. Power check

1. Problems changed: SH_HW, SH_ORTHO: every shared fit (34/34); SH_FH: 31/34 (kr-vs-k K = 18 is
   bit-identical, so it is outside SH_FH's scope); SH_TB: every fit where patience or the cap binds
   (expected nearly all; patience x K).
2. Smallest p: bootstrap p >= 1/10,001; Holm's first step is 0.05/5 = 0.01, reachable with 24-34 problems.
3. Effect vs noise: mc1 A/A median +0.04%, band (p95 |rel|) 1.24%; the expected effects are unknown (that is
   the question); ALGO_REVIEW expects SH_FH to give the largest change. A median of ~-0.5% with most
   problems better is detectable; a ~0 effect will fail R1.
4. Harm bound: relative to the A/A band (rule R2), not a fixed %.
5. Near-zero: BraidFlow (7e-6) and nursery (7e-4) are capped (reported only); ann_thyroid, Room Occupancy,
   RT-IoT (~0.01) stay in scope (median is robust; no cut-off).

## 6. Protocol

miter-dev runner (`run_dev.py` of mc1 + one change: `at_cap` uses the arm's `cap_rounds`); outer splits as
mc1; inner 5x5 / 8-fold children, each early-stopped on its fold ("adaptive" patience), log loss of the
children's mean on the outer test; lr 0.05, cap 10,000 rounds (SH_TB: 30,000), n_jobs 1. Each problem in its
own process capped at 3.5 GB. Time = per-split wall seconds, arms run one after another on 2 shards on a
machine shared with other light jobs (noted; the launcher waits for block T and for load < 12).

## 7. Decision rules

Per problem err = mean log loss over its outer splits; rel = 100 (arm / BASE - 1); a problem counts only when
both arms finished all splits. **Band** = 95th percentile of |rel(BASE_AA)| over the 34 problems (this run).

**Scopes:** SH_HW, SH_ORTHO: the 27 uncapped problems; SH_FH and SH_FH_X: the 24 uncapped with K <= 16;
SH_TB: all 34 (its target is the capped problems; its patience change acts everywhere).

For each arm:
1. **R1 effect:** median rel < 0, and the one-sided bootstrap p (10,000 resamples of the scope's problems,
   seed 0; p = (#resampled medians >= 0 + 1) / 10,001) rejected by **Holm at alpha 0.05 over the 5
   hypotheses** {SH_HW, SH_ORTHO, SH_FH, SH_TB, SH_FH_X}.
2. **R2 harm:** #scope problems with rel > band <= #scope problems with rel(BASE_AA) > band, + 2.
3. **R3 time:** sum of secs (arm) / sum of secs (BASE) over the scope <= 1.35.

An arm passes when R1-R3 hold. **Winner:** the passing arm with the lowest median; SH_FH_X wins over its
best passing single component only if its median is lower by > 0.25 points (else the simpler arm).
**Capped problems** (7) are reported per arm and not decided on; a passing scoring arm with a capped problem
above +5% is flagged for the owner.

**What a pass adopts:** the winner becomes the shared-tree algorithm (default for K >= 4). Shared trees at
K = 3 are adopted additionally only if the winner also passes mc1's SH_ALL rule against BASE_PC on the 15
K = 3 problems (upper end of the 90% bootstrap CI of the median rel <= +0.5%, harm <= A/A + 2, time <= 1.0x);
this check is printed by the summary.

Reported (not decided): per problem table, K = 3 vs K >= 4 medians, size strata, at-cap fractions, time per arm.

## 8. Gates after a pass

1. `LIB`: the switch's behaviour as a library default reproduces the arm bit for bit on the set.
2. BeyondArena small-multiclass guard (the cell where miter trails CatBoost by +5.2%): no worse.
3. Joint check with any other mechanism accepted meanwhile (stacking rule).

## 9. Outcomes

- Pass: §7 adoption, then §8. Fail: today's shared algorithm stays; failed-prereg analysis (memory rule):
  per-mechanism diagnosis (e.g. for SH_FH whether the true-Hessian step size or the off-diagonal terms
  drive the change: SH_FH_D2 as follow-up), no quiet re-run.
- SH_ORTHO median < 0 on the uncapped K = 3 problems -> prepare SH_VEC prereg.
- SH_TB: expected to cost time on capped problems (SH_CAP30K was 1.87x on them); a fail on R3 alone goes
  to the owner with the effect numbers.

## 10. Estimated time

From mc1's raw seconds (same problems, same runner): one shared arm ~5,200 s on one process (K = 3 ~640 s,
K >= 4 ~4,550 s, of which movement_libras ~2,200 s); per-class K = 3 ~1,400 s; a 30k cap on K >= 4 ~7,400 s.
- BASE, BASE_AA, SH_HW, SH_ORTHO: 4 x 5,200 = 20,800 s; SH_FH ~5,700 s (O(n K^2) leaf sums);
  BASE_PC 1,400 s; SH_TB ~1,300 + ~9,000-11,000 s; SH_FH_X ~5,700 s.
- **Total ~44,000-46,000 s of one process (~12.5 h): ~6.5-7 h wall on 2 shards, ~3.5-4 h on 4** (tail:
  movement_libras under SH_TB, up to ~1 h). Peak memory ~1-2 GB per fit.

## 11. Files (sha256 in `PREREG_2.sha256`; `$S/mc2` = copies of `benchmarks/mc_algo2/` on exp/mc-algo2)

mc1_suite.json, miter_dev_v1.json, mc2_arms.json, run_dev.py, mc2_summarize.py, launch_mc2.sh, fh_ref.py,
h_shared.py, and this file.

Launch (coordinator, after block T ends):

    S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
    S=$S nohup $S/mc2/launch_mc2.sh 2 > $S/mc2_raw_launch.log 2>&1 &
    # summary (never trains):
    cd $S/mc2 && MITER_DEV_RAW=$S/mc2_raw $S/venv_mc2/bin/python mc2_summarize.py
