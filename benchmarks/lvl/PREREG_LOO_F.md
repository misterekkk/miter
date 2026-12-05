# LOO_F: leave-one-out training-score update, dev pre-registration (agent LVL, 2026-12-05)

**Status:** FROZEN 2026-12-05 by agent LVL, before any LOO_F fit on any problem of the set. The only LOO_F fits so far
are the unit tests, the hash / thread gates, and a smoke on 2 pilot problems outside the set (§4). The sha256 of this file is in `PREREG_LOO_F.sha256`. It is a separate
prereg added to the LVL package (owner approval relayed by the coordinator, 2026-12-05); `PREREG.md` (LVL) is not
changed by it.

**Kind:** dev pre-registration on miter-dev v1 (seen data): it can decide "default-change proposal → confirmatory
prereg on fresh data" or "close". It cannot change a default by itself.
**Source:** `notes/novelty/GITHUB_SCAN.md`, "Follow-up: measured effects" F2; `notes/IDEAS.md` (GH follow-up, LOO_F).
ChimeraBoost's `ordered_boosting` (the same update) was its default before 0.9.0 and was switched off for classifiers
there (author-measured, 8 datasets, negative or neutral). Low prior.

## 1. The change

Branch `exp/lvl` (same build as LVL). Switch `MITER_EXP_LOO_F=1` (unset or `0` = off; other values raise), read in
every fit's workspace setup.
- **Stored model unchanged:** leaves are the normal Newton values −lr·G_l/(H_l + λ); prediction, the model format,
  lignum, and the early-stopping validation scores (computed from the stored trees) are unchanged.
- **Only the training scores change:** after each tree, training row i in leaf l moves by
  −lr·(G_l − g_i)/(H_l − h_i + λ) instead of −lr·G_l/(H_l + λ). G_l, H_l are the same all-row sums as the stored
  leaf value. A one-row leaf gives its row 0. If H_l − h_i + λ ≤ 0 (only possible with a user λ = 0) the row gets 0.
- **Binary / regression and per-class multiclass (K = 3) trees:** in `grow_symmetric_tree`, per row, with that
  tree's (class's) g and h.
- **Shared multiclass trees (K ≥ 4):** per class k with that class's diagonal Newton sums G_lk, H_lk (the leaf rule in
  use there): row i of class k moves by −lr·(G_lk − g_ik)/(H_lk − h_ik + λ) (`booster.cpp`).
- **H3:** the leaf values are computed on all rows (half A and B), so LOO uses those all-row sums, the same way.
- **Bagging** (off by default): in-bag rows get the LOO update; out-of-bag rows the normal leaves (as before).
- **MITER_EXP_LVL:** compatible (leaf sums are all-row there too); not combined in this test.
- **Not covered:** leaf-wise trees (switch ignored). `MITER_EXP_QHIST` with the switch raises.
- Cost: one O(n) pass per tree replacing the existing one; no histogram change.

**Gates passed before freezing:**
- switch unset: model_hashes 62/62 identical to main 524cad7; `MITER_EXP_LOO_F=1`: 50/62 lines change (the
  symmetric configurations; leaf-wise and data lines identical);
- `tests/python/test_exp_loo_f.py` (17 tests): off = unchanged; on changes the model (regression, binary, per-class
  and shared multiclass) but a 1-round model is bit-identical to BASE (stored leaves unchanged); 1 vs 4 threads
  identical at 40k rows (regression, binary, shared multiclass); the validation loss equals the log loss of
  `predict_proba` (validation uses the stored leaves); one-row leaves leave their row unmoved; H3, bagging,
  with MITER_EXP_LVL; leaf-wise unchanged; save/load and pickle; bad values and QHIST raise;
- Python suite 433 passed / 34 skipped; C++ 108/108; clang-format, clang-tidy, ruff, mypy clean.

## 2. Set and BASE

- **Set:** LVL's `sbsm` (`benchmarks/lvl/lvl_suite.json`): the 33 miter-dev v1 binary/multiclass problems with
  outer pools ≤ 1,000 rows (21 binary, 12 multiclass), the same as UGAIN; protocol as LVL PREREG §4 (3 outer splits,
  inner 5×5 / 8-fold children with adaptive early stopping, lr 0.05, cap 10,000, 1 thread, 3.5 GB per process).
  Reported also on `mid` (17 problems, pools 1,001–5,000), no decision there.
- **BASE:** main 524cad7 bit for bit (switch unset), H3 auto on (the LVL run's BASE arm, shared).
- **Arm:** `LOO_F` = BASE + `MITER_EXP_LOO_F=1` (`benchmarks/lvl/lvl_arms.json`).
- **Near-zero:** BASE error < 0.01 excluded from rules 1–2 and reported (5 binary sbsm problems, see LVL §4).
- **All-categorical problems** (every feature categorical, from the cached data, fixed before the run): **none.** No problem of sbsm or mid has only categorical
  features (checked from the cached data: the most categorical are Internet-Advertisements 1555/1558, Skin_Cancer
  20/25, regime_alimentaire 16/19, CKD 15/28, cylinder-bands 19/37). The owner's blow-up bar (§5.4) is therefore
  applied to these **categorical-majority** problems (≥ 50% categorical columns; pids 42, 43, 46 in sbsm, 51, 54 in
  mid), near-zero ones included. ChimeraBoost's blow-up was on kr-vs-kp (all-categorical), which is not in the set:
  a confirmatory prereg must add all-categorical problems (e.g. kr-vs-kp, mushroom, tic-tac-toe, car).

## 3. Noise (A/A from existing raws, as LVL §6)

Binary (16 in scope): band 2.33%, AAharm 1, SD 1.05%. Multiclass (12): band 0.81%, AAharm 1, SD 0.41%.

## 4. Power

- Changed problems: all (every fit after the first round).
- One-sided bootstrap p floor 1/10,001; Holm over the 2 types, first threshold 0.025.
- Expected effect: unknown sign; ChimeraBoost's experience suggests ≤ 0 benefit for classifiers. A −1% median is
  detectable on multiclass, borderline on binary (as LVL §5).

Smoke (outside the set, not counted; machine load ≈ 20, CPU = `process_time`): BAF_base (binary, 1000 rows):
err 0.2322 vs BASE 0.2310, CPU 1.22×, trees per child 156 vs 134. letter (26 classes, shared trees, 1000 rows): log
loss 0.5524 vs 0.5514, CPU **0.17×**, trees per child 1,304 vs 9,283 (BASE runs near the 10,000 cap; why LOO_F
stops earlier is not checked). Seen before the freeze; nothing changed.

## 5. Decision rule (`benchmarks/lvl/summarize_loo_f.py`)

Per type T ∈ {binary, multiclass}, rel = err_LOO_F / err_BASE − 1 per problem (mean over the 3 outer splits; all 3
needed), scope = problems of type T with BASE err ≥ 0.01:
1. **Effect:** median rel < 0 and one-sided bootstrap p ≤ its Holm threshold (10,000 resamples of problems, seed 0;
   p = (#{resampled median ≥ 0} + 1)/10,001; Holm over the 2 types, α = 0.05).
2. **Harm:** #problems with rel > band_T ≤ AAharm_T + 2.
3. **(LOO_F, T) passes** iff 1 and 2 hold.
4. **Owner's bar for a default-change proposal:** a passing type is promoted to a default-change proposal (a
   confirmatory prereg on fresh data) only if, in addition, its median ≤ −1% **and** no categorical-majority problem
   (§2; the set has no all-categorical one) of any type, sbsm or mid, has rel > +10% (blow-up). Otherwise the result is reported and LOO_F stays a research switch.
5. **Time:** total CPU of LOO_F vs BASE per type is reported (no rule: the update costs one O(n) pass per tree;
   any change comes from the number of trees).

Reported whatever the outcome: median, 90% CI, better counts, worst problem, per problem (with the all-categorical
flag and CPU ratio), the mid set.

## 6. Outcomes

- **Pass + owner bar:** confirmatory prereg on fresh data (C_dev ≤ 1k binary/multiclass + BeyondArena SB/SM), then a
  LIB gate (a parameter instead of the switch, 62/62 off, bit-for-bit equal on).
- **Pass without the bar:** reported; no default proposal.
- **Fail:** failed-prereg analysis: does LOO_F lengthen fits (trees), do the losses sit on small pools (the LOO
  correction is largest at small leaves), on categorical/CTR-heavy problems, or on one type? No quiet re-run.

## 7. Compute

Runs inside the LVL launch (`launch_lvl.sh run 4`, after "T2 end"): one extra arm on sbsm and mid, ≈ 1.35 + 0.49
process-h × (trees ratio, about 1.0–1.3) ≈ 2–2.4 process-h, included in REPORT.md's total.
