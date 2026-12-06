# MAXT: SFLIP-calibrated level stop and multiplicity-adjusted family choice, dev pre-registration (agent MAXT, 2026-12-05)

**Status:** FROZEN 2026-12-05 by agent MAXT, before any run of §3's arms on any problem of §4. The only fits so far
are the synthetic checks, unit-test / hash-gate fits and the 2-problem smoke outside the set (§2). The sha256 of
this file is in `PREREG.sha256`; any change after the freeze is an amendment (a new dated file).

**Kind:** a dev pre-registration like UGAIN's (`notes/ugain/PREREG.md`). The set is miter-dev v1 (seen in earlier
work), so the result can only decide "go to a confirmatory prereg on fresh data" or "close". It cannot change a
default. **Methodology:** `notes/METHODOLOGY_v2.md` (A/A band, harm counted against noise),
`notes/PREREG_TEMPLATE.md`. **Source:** `notes/novelty/OPTIMISM_SURVEY.md` (agent OPT), top rules #1–#3, approved
by the owner. Prior art is in the survey (§2.1–2.3): MAXT is agtboost's expected-optimism rule with a
Westfall–Young / multiplier-bootstrap calibration instead of an analytic Gumbel term; PSEL is ctree / GUIDE-style
unbiased variable selection. The symmetric-level, oblique + CTR form was not found.

## 0. Names (glossary)

- **g, h**: per-row gradient, hessian. **G, H, Q**: their sums and Σg² over a leaf. **λ** = `lambda_l2` (3).
- **Level d** (0-based): the (d+1)-th split of a symmetric tree; it has L = 2^d parent leaves. Depth 6 → d = 0..5.
- **S_max(d)**: the gain of the split the level picks (sum over its L leaves, children minus parents).
- **ν_d (null scale)** = s²·ρ, computed per tree and level from the level's leaves over the rows the search sees:
  s² = Σ_l (Q_l − G_l²/n_l) / Σ_l H_l (pooled within-leaf gradient variance per unit hessian; ≈ 1 for a calibrated
  log-loss), ρ = mean_l (H_l/2)/(H_l/2 + λ) (λ shrink of a typical child). ν puts gains of different trees (and
  of the shared-multiclass gradient sketch, whose scale changes every round) on one scale.
- **SFLIP**: before the fit's first tree, R = 16 *shadow growths* of that tree with every row's gradient multiplied
  by a random sign ε_i ∈ {±1}. τ_d = mean over the shadows of S̃_max(d)/ν̃_d: the expected winner of a level that
  has no signal, in ν units. **T_d** (in gain units, for tree t) = τ_d · ν_d(t).
- **MAXT(κ)**: at levels d ≥ D_f keep the level iff S_max(d) > κ·T_d; else the tree stops at depth d.
- **PSEL**: rank split *families* by gain − ν_d·pen(family), pen = 2·ln m_eff (§1.3); the threshold inside a family
  is still its best gain.
- **H3**: `honest_min_depth` auto (binary fits ≤ 1,000 rows): search on half A, a level d ≥ 3 kept only if its
  half-B gain > 0. Main since stage 4.

## 1. The change

Branch `exp/maxt` from main 524cad7: 0efc191 (mechanism + tests); the next commit adds `benchmarks/maxt/`. Two environment switches, read once per fit
(`SymmetricWorkspace::prepare`); symmetric trees only (leaf-wise ignores them):
- `MITER_EXP_MAXT = "kappa=K[,floor=F][,reps=R][,h3=stack|replace]"` (or just `K`); defaults F = 3, R = 16,
  h3 = stack. Unset / `0` = off.
- `MITER_EXP_PSEL = 1`.
- `MITER_EXP_MAXT_LOG = path` (diagnostic): the calibration appends one line per fit (τ_d, raw null winner, ν_d,
  shadows reaching d, seconds).

### 1.1 SFLIP (calibration, once per fit)
- Runs inside the first `grow_symmetric_tree` call of the fit: for r = 0..15 the same function grows a shadow tree
  with g̃_i = ε_{r,i}·g_i, same h, same tree index → **same rows (bagging), same feature subset, same oblique
  directions** (they are drawn from a counter RNG keyed by (seed, tree, level, j)), same CTR candidates and
  permutation, same λ, min_data_in_leaf, min_sum_hessian, cat_l2 / cat_smooth, same H3 half-A masking in stack
  mode, and PSEL selection when PSEL is on.
- A shadow records, per level, the chosen split's gain and ν; it never stops early (no H3 keep test, no MAXT), does
  not register CTRs or add to the categorical gain tally, writes no scores. The tree is discarded.
- **Signs**: ε_{r,i} is a hash of (random_state, r, original row index), not a draw from any stream of the fit. With
  the switch unset nothing runs. With κ = 0 (keep every valid level) the fitted model is bit-identical to the
  switch unset: tested for regression, binary (H3 on, CTR, oblique), per-class and shared multiclass, with and
  without bagging (`test_sflip_leaves_the_fit_untouched`), so the shadows have no side effect on the real fit.
- **Multiclass: the same sign for all classes of a row.** The row is the resampling unit of a multiplier
  bootstrap: its K gradients (Σ_k g_ik = 0 for softmax) are one observation, and only "rows are exchangeable /
  symmetric under the null" is assumed. Independent signs per class would break Σ_k g_k = 0 and change the
  variance of the shared trees' gradient sketch Σ_k v_k g_k (it would become Σ v_k² g_k² instead of (Σ v_k g_k)²),
  i.e. calibrate a different statistic. By construction the sign depends only on the row. In practice
  calibration uses the first tree's own gradient vector: class 0's tree (per-class, K ≤ 3) or round 0's sketch
  (shared, K ≥ 4); ν rescales it to the later trees and classes.
- The plain sign flip (no per-leaf centring) is used, as the owner's brief says; the shadow's own partitions are
  grown on the flipped gradients (a null tree), not tree 1's real partitions.
- τ_d is the mean over the shadows that reached level d with a valid split; if none did, τ_d = 0 (MAXT never stops
  there).

### 1.2 MAXT
- Applied to the real trees at levels d ≥ D_f, after the level's split is chosen and before anything is recorded:
  keep iff S_max(d) > κ·τ_d·ν_d; otherwise stop the tree at depth d (like H3's stop: the leaves are those of
  depth d; no CTR registered for the refused level).
- **D_f = 3 (fixed): MAXT acts on levels 3, 4, 5 (the 4th–6th split), the levels where H3 tests.** Reasons:
  - The survey's rule and derivation are for d ≥ d₀ = 3 ("keep H3's depth floor"; §4.1).
  - The owner's brief puts the floor "below depth 3": read as "levels below 3 are never stopped".
  - Stop rules that act at the root kill boosting at small n: UGAIN_LCB (no floor) left 90–97% empty trees;
    any noise-calibrated stop at the root does the same once the residual is mostly noise (survey §3, finding 5).
  - The χ² formula is useless at d ≥ 3 (λ shrink), which is where SFLIP is needed (survey §3, finding 3).
  - `floor=0` exists for the unit test and for a later, separate question.
- **MAXT vs H3.** Both modes are built: `h3=stack` (default: H3 stays as on main; on binary ≤ 1k the search,
  S_max, ν and the SFLIP shadows all use half A, and a level d ≥ 3 must pass both H3's half-B test and MAXT) and
  `h3=replace` (H3 ignored while MAXT is on: all rows, MAXT only). `h3=replace` = stack with
  `honest_min_depth="off"` bit for bit (`test_h3_replace_equals_stack_with_h3_off`).
  **Primary arms use stack** (BASE = main with H3; a primary must improve on main as it is). The replacement
  question is the reference arm MAXT1_SF_NOH3 (binary only, H3 does not act on multiclass). On multiclass the two
  modes are identical.
- κ = 1: the winner must beat the expected null winner (the owner's formulation). κ = 2: Mallows Cp /
  covariance-penalty bar (training gain − 2·GDF, GDF = τ under the null; survey §4.1).
- The analytic "_CHI" variant (Gumbel τ from χ²_L) is not built; the survey's simulation already showed it is off
  by 4× at d ≥ 3. Not part of any rule.

### 1.3 PSEL and the frozen m_eff
- Families and their k (candidate cutpoints tried; fixed per fit, no per-level counting):
  - axis feature: k = (number of regular bins) − 1;
  - oblique: the winning direction (all directions have 64 bins): k = 63; the oblique winner competes as one
    family, ranking among directions is unchanged (equal penalty);
  - CTR: the winning column, k = `ctr_max_borders` (15); ranking among CTR columns unchanged;
  - categorical with C codes ≤ `max_cat_to_onehot` (4, one-vs-rest): k = C, ordered formula;
  - categorical with C > 4 (sorted-ratio grouped partitions): grouped formula.
- **Penalty** (in ν_d units, L = 2^d; L ≥ 32 uses the L = 32 row):
  - ordered families: pen = 2·ln m_eff, **m_eff = 1 + a_L·ln k**;
  - grouped categoricals: pen = max(0, b_L·(C − 1) − c_L).

  | L | 1 | 2 | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|---|
  | a_L | 0.65 | 0.97 | 1.60 | 2.51 | 5.37 | 14.17 |
  | b_L | 0.50 | 0.43 | 0.35 | 0.28 | 0.23 | 0.07 |
  | c_L | 0.60 | 0.65 | 1.15 | 2.60 | 5.85 | 2.75 |

  So a 255-bin feature counts as m_eff ≈ 4.6 independent tests at the root and ≈ 15 at L = 8 (the survey's
  "8–20 per feature" is the L = 8 regime); a binary feature (k = 1) pays nothing.
- **Derivation** (`notes/maxt/scripts/meff_sim.py`, `fit_meff.py`, outputs next to them; numpy, ~6 s): the null of
  the survey's §3 (binary log-loss at init, g = 0.5 − y, h = 0.25, y independent of x; λ = 3; min_data_in_leaf 1;
  random partitions with L leaves; n = 150, 300, 1,000; 300 repetitions), miter's exact level gain and its
  categorical scan (one-hot ≤ 4; else groups sorted by g/(h + cat_smooth 10), λ + cat_l2 = 13, up to 32 cutpoints
  from each end). pen(family) = E[max over the family / ν] − E[max over one binary cut / ν]; m_eff = e^{pen/2}
  (Gumbel scale 2). a_L by least squares over k = 3..254 and the three n; b_L, c_L over C = 5..64.

  | L | n | E[max one cut/ν] | pen k=15 sim / fit | k=63 | k=254 | grouped C=16 sim | C=32 | C=64 |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 150 | 1.05 | 1.88 / 2.03 | 2.47 / 2.61 | 2.76 / 3.05 | 5.5 | 12.6 | 24.1 |
  | 1 | 300 | 1.00 | 2.02 / 2.03 | 2.65 / 2.61 | 3.02 / 3.05 | 7.2 | 15.0 | 30.6 |
  | 1 | 1000 | 1.12 | 2.16 / 2.03 | 2.96 / 2.61 | 3.35 / 3.05 | 7.9 | 18.0 | 37.5 |
  | 8 | 150 | 4.42 | 4.03 / 4.11 | 5.01 / 4.87 | 5.38 / 5.40 | 0.0 | 3.4 | 9.2 |
  | 8 | 300 | 5.61 | 4.00 / 4.11 | 5.07 / 4.87 | 5.53 / 5.40 | 0.8 | 5.1 | 13.0 |
  | 8 | 1000 | 7.45 | 4.18 / 4.11 | 5.14 / 4.87 | 5.77 / 5.40 | 3.7 | 10.0 | 23.0 |
  | 32 | 300 | 13.0 | 7.28 / 7.35 | 8.97 / 8.18 | 9.86 / 8.75 | −6.9 | −3.9 | 1.3 |

  Full table (all L, all n, k = 3..254, C = 2..64): `scripts/meff_sim_out.txt`. Ordered fit RMSE 0.2–0.6 units for
  L ≤ 16, 1.2 at L = 32. The grouped formula is rough (RMSE 2.7–3.8, 7.9 at L = 32): its null depends on rows per
  category against λ + cat_l2 = 13, i.e. on n. Accepted: with CTRMC4, categoricals with 5+ categories also get
  CTR columns. Negative simulated penalties (cat_l2 already shrinks those gains) are clamped to 0, so PSEL never
  rewards a family.
- **What PSEL does not cover:** the *number* of families (with m_mult = 4 there are more oblique directions than
  features); oblique and CTR directions compete as one family each. Ranking is unbiased per family, as in ctree.

### 1.4 Cost
- ν: one O(n) pass per level when a switch is on. PSEL: O(families).
- SFLIP: 16 extra trees per fit (each with its own histograms), whatever the fit length. Fits here stop early
  after ~100–1,600 trees, so ~1–15% of BASE per fit, more on problems with very short fits. Measured per arm
  (diagnostic `cal_share` = calibration seconds / fit CPU seconds).

## 2. Development evidence (does not count)

No problem of the set was fitted with a MAXT or PSEL arm. Nothing below changed a frozen choice (κ ∈ {1, 2},
D_f = 3, R = 16 and the PSEL tables were fixed before these fits).

**Synthetic** (n = 500, 8 Gaussian features, binary, H3 off, 30 trees; depth of each tree):
- pure noise, `floor=0`, κ = 1: 23/30 trees depth 0, the rest depth 1 (BASE: all depth 6) — the unit test;
- signal (2·x0 + sin 2·x1 + x2·x3 + noise), `floor=0`, κ = 1: depths 2–6, none below 2;
- D_f = 3: noise trees stop at 3 (κ = 1: 25/30, κ = 2: 30/30); signal trees κ = 1 depth 3–6 (mean 4.9),
  κ = 2 mostly 3–4: κ = 2 is strict.
- SFLIP: 16 shadows ≈ 6–20 ms. τ_d (ν units) 9.0, 9.4–9.8, 11, 13.5–15.4, 17–20, 20–22 for d = 0..5; the raw
  null winner stays ≈ 6–9 gain units at every depth while ν falls from 0.95 to 0.30 (λ shrink): this is the
  survey's finding 3, absorbed by ν.

**Smoke** (2 problems *outside* the set, not counted; full miter-dev protocol, 3 splits; pilot BAF_base pid 0,
binary n_train 1,000, H3 on; Mobile_Price pid 78, multiclass K = 4, shared trees):

| arm | BAF err / CPU s / depth / share < 6 / SFLIP share | Mobile_Price err / CPU s / trees / depth / share < 6 / SFLIP share |
|---|---|---|
| BASE | 0.2310 / 12.1 / 4.35 / 0.74 / — | 0.1526 / 61.7 / 1441 / 6.00 / 0.00 / — |
| MAXT1_SF | 0.2299 / 11.3 / 3.74 / 0.85 / 7.7% | 0.1516 / 57.4 / 1986 / 4.46 / 0.59 / 0.7% |
| MAXT2_SF | 0.2279 / 10.2 / 3.41 / 0.91 / 7.0% | 0.1511 / 46.3 / 2386 / 3.19 / 0.98 / 1.0% |
| PSEL | 0.1987 / 12.7 / 4.26 / 0.76 / — | 0.1530 / 70.3 / 1518 / 6.00 / 0.00 / — |
| MAXT1_SF_PSEL | 0.2044 / 11.1 / 3.60 / 0.88 / 5.6% | 0.1519 / 57.8 / 2065 / 4.47 / 0.58 / 0.9% |

- No empty trees (depth 0 share 0 everywhere): the floor works. MAXT stops levels 3–5 on real data (BAF already
  stops a lot through H3). On Mobile_Price MAXT needs more rounds but cheaper trees (CPU 0.75–0.93×).
- SFLIP cost 1–8% of fit CPU (largest on short fits, as expected); PSEL costs ≈ 1.05–1.14×.
- PSEL's BAF gain (−14%) is one pilot problem; it says nothing about the set. τ_d on BAF (H3 half A, ν units)
  ≈ 2.7–5.0, on Mobile_Price 11–36.

## 3. Arms (`benchmarks/maxt/mx_arms.json`)

| arm | contents | role |
|---|---|---|
| `BASE` | exp/maxt build, switches unset (= main 524cad7 bit for bit, 62/62); H3 auto | reference |
| **`MAXT1_SF`** | `MITER_EXP_MAXT=kappa=1` (floor 3, 16 shadows, h3 stack; H3 auto stays on) | **candidate 1** |
| **`MAXT2_SF`** | `MITER_EXP_MAXT=kappa=2` | **candidate 2** |
| **`PSEL`** | `MITER_EXP_PSEL=1` (H3 auto stays on) | **candidate 3** |
| **`MAXT1_SF_PSEL`** | both switches | **candidate 4** |
| `NOH3` | BASE with `honest_min_depth="off"`, binary only | reference |
| `MAXT1_SF_NOH3` | MAXT1_SF with `honest_min_depth="off"` (= h3=replace), binary only | reference: can MAXT replace H3? |

- Stacking rule: BASE is main with everything accepted (H3, CTRMC4).
- The reference arms answer a replacement question; no decision is taken on them (§7.4).

## 4. Set `sbsm` (`benchmarks/maxt/mx_suite.json` = UGAIN's `ug_suite.json`, rebuilt by `build_mx_suite.py`)

The same 33 problems as UGAIN, by UGAIN's fixed rule: every binary or multiclass problem of the frozen miter-dev v1
suite (`miter_dev_v1.json`, sha256 d66a8478…, role "suite") with an outer training pool ≤ 1,000 rows.
`mx_suite.json` sha256 83bf5dc26c99d36a….
- 21 binary: physionet_sepsis 500/1000, PhiUSIIL 500/1000, road-safety 500/1000, BitcoinHeist 500/1000, SPECTF,
  profb, darwin, haberman, mw1, regime_alimentaire, Risk Factor CKD, planning-relax, mc2, cylinder-bands, breast-w,
  hill-valley, Diabetic Retinopathy Debrecen.
- 12 multiclass: kr-vs-k 500/1000, ldpa 500/1000, Dry Bean 500/1000, user-knowledge, balance-scale,
  movement_libras, seeds, eucalyptus, company_quality_and_valuation_finance.
- Strata "≤ 500" (15 binary, 9 multiclass) and "501–1,000" (6, 3) by outer pool.
- **Near-zero cut-off:** a problem whose BASE error (this run) is < 0.01 is excluded from rules 1–2 and reported
  (expected from the pool run: PhiUSIIL ×2, CKD, regime_alimentaire, breast-w). Rule scope ≈ 16 binary + 12
  multiclass; the exact list is this run's BASE.
- **Protocol** (miter-dev v1 runner, unchanged; `run_maxt.py` = UG's `run_ug.py` + diagnostics): 3 outer
  splits/draws; inner 5×5 repeated k-fold for pools ≤ 500, else 8-fold; each child early-stops ("adaptive") on its
  held-out fold; prediction = mean of the children; lr 0.05, cap 10,000 trees, 1 thread; error 1 − AUC (binary),
  log loss (multiclass); one problem per process, RSS cap 3.5 GB. BASE is run again in this run (same build,
  same machine period) so the CPU ratio compares like with like.
- No secondary 1k–5k check in this prereg (optional in the brief; not run).

## 5. Power check

1. Problems that change: all of them under PSEL (every level can pick another family); under MAXT only fits
   with levels ≥ 3 below κ·T_d (expected: most, see §2).
2. 8 tests (4 candidates × 2 types) under Holm: the first threshold is 0.05/8 = 0.00625; bootstrap floor
   1/10,001. Reachable with e.g. ≥ 13/16 binary or ≥ 10/12 multiclass better by more than noise.
3. A/A (existing raws, as UGAIN): binary 16 problems, band 2.33%, SD 1.1%, AAharm 1; multiclass 12, band 0.81%,
   SD 0.4%, AAharm 1. A true −1% median is detectable on multiclass; on binary effects under ~−1.5% likely fail
   (H3 already acts there). Accepted.
4. Worst problem: bounded through harm against A/A (rule 2); reported.

## 6. A/A band

As UGAIN §6 (same set, same existing raws `notes/miter_dev/raw/suite/{BASE,BASE_AA}`; BASE_AA = seed offset 7,
older build): band = 95th percentile of |BASE_AA/BASE − 1| over the type's problems with pool-run BASE error
≥ 0.01. **Binary: band 2.33%, AAharm 1. Multiclass: band 0.81%, AAharm 1.** Computed again by the summary script
from the same raws. No new A/A run (compute).

## 7. Decision rule (`summarize_maxt.py`)

- **Tests:** C ∈ {MAXT1_SF, MAXT2_SF, PSEL, MAXT1_SF_PSEL} × T ∈ {binary, multiclass} = 8.
- **rel** = err_C / err_BASE − 1 per problem (mean over 3 outer splits; a problem counts only when both arms have
  all 3). Scope: type T, BASE err ≥ 0.01.
1. **Effect:** median rel < 0 and one-sided bootstrap p ≤ its Holm threshold (10,000 problem resamples, seed 0,
   p = (#{resampled median ≥ 0} + 1)/10,001; Holm over the 8 tests at α = 0.05).
2. **Harm:** #problems with rel > band_T ≤ AAharm_T + 2 (≤ 3 for both types).
3. **Time:** total fit CPU seconds of C over all problems of type T ≤ 1.35 × BASE's (`process_time`).
4. **(C, T) passes** iff 1–3 hold. If several pass for a type, the lowest median is taken (per type).
   Reference arms reported, not decided: NOH3 vs BASE; MAXT1_SF_NOH3 vs BASE, vs NOH3 and vs MAXT1_SF. "MAXT can
   replace H3" is **suggested** (not decided) when MAXT1_SF_NOH3 vs BASE has median ≤ 0, passes rules 2 and 3,
   and is not worse than MAXT1_SF (median rel ≤ 0).

Reported whatever the outcome: median and 90% bootstrap CI, better/worse counts, worst problem, per stratum, per
problem; CPU per arm and per tree; capped children; **diagnostics**: per arm and type the mean tree depth, the
empty-tree share (depth 0) and the share of trees shallower than 6; τ_d and raw T_d (d = 0..5) per problem
(MAXT1_SF); SFLIP cost share.

## 8. Gates after a pass

1. Confirmatory prereg on fresh data (C_dev ≤ 1k binary/multiclass problems + BeyondArena SB/SM tasks), only
   the passing (C, T).
2. LIB gate: switches → parameters, 62/62 off, bit-for-bit equal to the switch on the set.
3. If MAXT passes: a separate question whether floor < 3 helps (not tested here).

## 9. Outcomes

- **Pass:** §8.1.
- **Fail:** the failed-prereg analysis (memory "failed-prereg-analysis"): did MAXT stop levels (depth columns)?
  how big were τ_d against the real winners (raw_d)? did PSEL change winners (large |rel|)? is the binary miss
  H3 overlap (NOH3 arms)? No quiet re-run.
- **Partial:** per type.

## 10. Compute

Launch **by the coordinator** (after T2; the launcher refuses before "T2 end" is in `$S/q/evening_T.out`; its
workers also wait for load ≤ 12):
`S=<scratchpad> $S/wt_maxt/benchmarks/maxt/launch_maxt.sh run 3`; summary: `... launch_maxt.sh summary`.

Estimate (from UGAIN's: BASE on these 33 problems ≈ 1.4 process-h, binary half ≈ 0.7; darwin and movement_libras
dominate):

| arms | process-h |
|---|---:|
| BASE | 1.4 |
| MAXT1_SF, MAXT2_SF, MAXT1_SF_PSEL (≈ 1.0–1.3× BASE: SFLIP + ν, fewer deep levels) | 4.2–5.5 |
| PSEL (≈ 1.0–1.1×) | 1.4–1.6 |
| NOH3 + MAXT1_SF_NOH3 (binary) | 1.4–1.7 |
| **total** | **≈ 8.5–10** |

About **3–4 h wall on 3 workers** (arms in sequence; darwin dominates each arm's tail). Memory: one problem per
process, 3.5 GB cap.
