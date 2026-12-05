# UGAIN: debiased all-pairs gain and LCB level stop, dev pre-registration (agent UG, 2026-12-05)

**Status:** FROZEN 2026-12-05 by agent UG, before any run of §3's arms on any problem of §4. The only fits so
far are:
- the synthetic pure-noise calibration of z (§2);
- the unit-test / hash-gate fits;
- a smoke run on 2 problems outside the set (§2).

The sha256 of this file is in `PREREG.sha256`. Any change after the freeze is an amendment (a new dated file).

**Kind:** a dev pre-registration, like QB's. The set is miter-dev v1 (seen in earlier work), so the result
can only decide "go to a confirmatory prereg on fresh data" or "close". It cannot change a default.
**Methodology:** `notes/METHODOLOGY_v2.md` (A/A band, harm counted against noise) and
`notes/PREREG_TEMPLATE.md`.
**Source:** candidate #1 of `notes/novelty/LIT_REVIEW_2.md`. Prior art: `notes/ugain/PRIOR_ART.md`.
UGAIN is the all-pairs / leave-one-out form of UnbiasedGBM's held-out gain, with an SE in the style of
Stochastic Gradient Trees (SGT). Close variants are published, so it is not new as a principle.

## 1. The change

Branch `exp/ugain` from main 524cad7:
- 6d2c0a4: the mechanism and tests;
- the next commit: a faster UGAIN oblique path (each projection computed once). Switch-set hashes are
  identical before and after, so the results do not change;
- the commit after: this benchmark directory.

The environment switch `MITER_EXP_UGAIN` is read in every fit's workspace setup.

**Debiased gain.** For a leaf, write G = Σg (sum of gradients), H = Σh (sum of hessians), Q = Σg² (a new
histogram channel).
- Each child's Newton score G²/(H+λ) becomes (G² − Q)/(H+λ). The parent's score is debiased the same way.
- G² − Q = Σ_{i≠j} g_i g_j: the term Σg_i², each row fitting itself, is dropped.
- The level gain is summed over all leaves of the symmetric level (children minus parents), as today.

**Where it applies.** Every candidate of a symmetric level:
- axis splits (both NaN directions);
- categorical one-vs-rest and grouped partition splits (with λ + cat_l2 where the code uses it);
- oblique splits (every random direction, through the exact int64 projection with the same 64 bins and
  thresholds);
- online CTR splits (ctr_model_size_reg divides the debiased gain).

**Modes.**
- `MITER_EXP_UGAIN=1`:
  - candidates are scored by the debiased gain;
  - a candidate is valid only if its debiased gain is > `min_gain_to_split` (0 by default);
  - so the level stops when no candidate's debiased gain is > 0 ("best gain ≤ 0").
- `MITER_EXP_UGAIN=2`, the same plus the LCB stop for the chosen candidate:
  - D = Σ_i d_i, with d_i = g_i·((G_c − g_i)/(H_c+λ) − (G_p − g_i)/(H_p+λ)) for row i in child c of parent
    p. Σ_i d_i equals the debiased level gain at λ.
  - SE² = Σ d_i² − D²/n, over the n rows the search saw.
  - The level is undone when D − z·SE ≤ 0, with z from `MITER_EXP_UGAIN_Z` (this prereg: **z = 3**, §2).
  - When undone, the leaf ids are restored. What choosing the split recorded (a registered CTR, the
    categorical gain tally) stays, as with H3's undo.

**SE and the "per-candidate" SE.**
- The exact SE needs Σg³ and Σg⁴ per child as well. Only the chosen candidate's SE is needed, so it is
  computed with one pass over the rows.
- A per-candidate SE for every candidate would need those two extra channels. SGT's approximation (leaf
  values held fixed: d_i ≈ g_i·a_c) needs only Q. Not built: no rule here uses it.
- SE-scaled split noise (prior-art item d) is not part of this test.

**Interplay.**
- With H3 (`honest_min_depth`, half B zeroed for the search), g and Q are those of half A. H3's own
  keep-or-stop check on half B is unchanged.
- While the switch is on:
  - no histogram subtraction, no EFB bundles, no `oblique_sample_rows` sample. All are exact or
    near-exact speed paths; the default `oblique_sample_rows` = 65,536 is far above this set's sizes;
  - `MITER_EXP_QHIST` raises.
- Leaf-wise trees are unchanged.
- Unit hessians are not assumed. The Newton leave-one-out form with Σhg and Σhg² (LIT2 "limits") is not
  built: the simple form is the first arm.

**Gates passed before freezing** (`notes/ugain/REPORT.md`):
- switch unset: `benchmarks/ci/model_hashes.py` gives 62/62 lines identical to a main-524cad7 build;
- switch = 1 and = 2 (z 3): 27/27 configurations give identical predictions at 1 and 4 threads; 50/62 lines
  change (all symmetric ones), the 4 leaf-wise lines and the data lines do not;
- tests/python/test_ugain.py (19 tests):
  - off = unchanged; 1 vs 4 threads at 40k rows with categoricals (axis, K1, CTR, oblique);
  - save/load and pickle;
  - leaf-wise unchanged;
  - bad specs raise;
- C++ suite 108/108; Python suite 409 passed / 34 skipped; clang-format and ruff clean; CI (§9 of the
  REPORT).

## 2. Development evidence (does not count)

No miter-dev problem was fitted with a UGAIN arm.

Synthetic pure noise only (`$S/ug/zcal.py`; Gaussian features, y independent of X; binary with H3 off, and
regression; 30 trees; root-stop = share of trees with depth 0):

| task, n, p | z=1 | z=2 | z=3 | z=4 | z=5 |
|---|---:|---:|---:|---:|---:|
| bin 200, 5 | 0.00 | 0.63 | 0.97 | 1.00 | 1.00 |
| bin 200, 30 | 0.00 | 0.00 | 0.90 | 1.00 | 1.00 |
| bin 1000, 5 | 0.00 | 0.60 | 0.93 | 1.00 | 1.00 |
| bin 1000, 30 | 0.00 | 0.03 | 0.80 | 0.97 | 1.00 |
| reg 200, 5 | 0.00 | 0.63 | 0.97 | 1.00 | 1.00 |
| reg 200, 30 | 0.00 | 0.00 | 0.57 | 1.00 | 1.00 |
| reg 1000, 5 | 0.00 | 0.40 | 1.00 | 1.00 | 1.00 |
| reg 1000, 30 | 0.00 | 0.00 | 0.63 | 1.00 | 1.00 |

Findings:
- **Mode 1 alone almost never stops a level when there are many candidates.**
  - Pure noise, 8 features: all 40 trees reach depth 6 under BASE, UGAIN and UGAIN_LCB with z = 1.
  - With a single binary feature (one candidate), mode 1 stops 22/40 trees at the root, as theory predicts
    (a null split's debiased gain is ≤ 0 about half the time); mode 2 with z = 1 stops 31/40.
  - Why: the debiased gain removes the bias of each candidate's own estimate, not the "winner's curse" of
    taking the maximum over ~2,000 candidates (255 bins × features + oblique directions). LIT2 named this
    limit.
- So **mode 1 mainly tests the score change**: it stops penalising splits that isolate a few rows with
  large |g|. The stop rule matters only with few candidates.
- **z fixed by rule, before any real data:** the smallest integer z at which, on pure noise, at least half
  the trees stop at the root in all 8 configurations. z = 2 fails (0.00 at p = 30); z = 3 passes (min 0.57).
  **z = 3.**
- The LIT2 suggestion z = 1 is dead by this calibration (0.00 everywhere).

Expected effect (LIT2, not measured): 0 to −3% median on small binary and small multiclass.

**Smoke** (2 problems *outside* the set, not counted: pilot BAF_base pid 0, binary, n_train 1000; Mobile_Price
pid 78, multiclass, pool 1333; the full miter-dev protocol; after the oblique speedup):

| arm | BAF err / CPU s / trees (3 splits) / depth-0 share | Mobile_Price err / CPU s / trees / depth-0 share |
|---|---|---|
| BASE | 0.2310 / 10.4 / 94-159 / 0 | 0.1526 / 44.9 / 1341-1670 / 0 |
| UGAIN | 0.2299 / 14.6 / 64-158 / 0 | 0.1521 / 71.7 / 1289-2235 / 0 |
| UGAIN_LCB (z 3) | 0.2352 / 9.2 / 123-499 / 0.93-0.97 | 0.1512 / 48.3 / 9877-9978 / 0.90 |

What the smoke shows:
- **UGAIN costs 1.4–1.6× CPU.** Two causes:
  - per tree about 1.2×: Q built from the rows, histogram subtraction off;
  - in part, more trees (Mobile_Price split 0).

  Rule 3 (≤ 1.35×) may fail on cost alone. That is part of the test (a library version could add Q to
  the HistBin kernels; §8.3). The per-tree time ratio is reported too.
- **UGAIN_LCB really stops levels on real data.** About 90% of the trees are empty (depth 0), so the
  model grows a real tree only when a split is significant at z = 3.
  - It is cheap per round, but on Mobile_Price it reaches the 10,000-round cap. The cap is part of the
    protocol and is kept; capped children are reported.
  - These numbers were seen before the freeze. They did not change z, which was fixed by the
    noise calibration above.

## 3. Arms (`benchmarks/ugain/ug_arms.json`)

| arm | contents | role |
|---|---|---|
| `BASE` | exp/ugain build, switch unset (= main 524cad7 bit for bit, 62/62); H3 = `honest_min_depth="auto"` (on for binary fits ≤ 1,000 rows) | reference |
| **`UGAIN`** | `MITER_EXP_UGAIN=1` (H3 auto stays on) | **candidate 1** |
| **`UGAIN_LCB`** | `MITER_EXP_UGAIN=2`, `MITER_EXP_UGAIN_Z=3` (H3 auto stays on) | **candidate 2** |
| `NOH3` | BASE with `honest_min_depth="off"`, binary only | reference |
| `UGAIN_NOH3` | UGAIN with `honest_min_depth="off"`, binary only | reference (can UGAIN replace H3's halving?) |
| `UGAIN_LCB_NOH3` | UGAIN_LCB with `honest_min_depth="off"`, binary only | reference (same question, with the LCB stop) |

- H3 acts only on binary, so the NOH3 arms run on the 21 binary problems.
- Stacking rule: BASE is main with everything accepted (H3, CTRMC4).
- The NOH3 arms answer a replacement question; they are not combinations, and no decision is taken on them
  (§7.4).

## 4. Set `sbsm` (`benchmarks/ugain/ug_suite.json`, built by `build_ug_suite.py`)

**Rule** (fixed, no outcome used): from the frozen miter-dev v1 suite (`miter_dev_v1.json`, sha256
d66a8478…, role "suite", 100 problems), take every problem that:
- is binary or multiclass; and
- has an outer training pool of ≤ 1,000 rows (subsampled: `n_train` ≤ 1000; natural 3-fold: `n_src` ≤ 1500).

**33 problems:**

| stratum (outer pool) | binary | multiclass |
|---|---:|---:|
| ≤ 500 | 15 | 9 |
| 501–1,000 | 6 | 3 |

- Binary: physionet_sepsis 500/1000, PhiUSIIL 500/1000, road-safety 500/1000, BitcoinHeist 500/1000,
  SPECTF, profb, darwin, haberman, mw1, regime_alimentaire, Risk Factor CKD, planning-relax, mc2,
  cylinder-bands, breast-w, hill-valley, Diabetic Retinopathy Debrecen.
- Multiclass: kr-vs-k 500/1000, ldpa 500/1000, Dry Bean 500/1000, user-knowledge, balance-scale,
  movement_libras, seeds, eucalyptus, company_quality_and_valuation_finance.
- The standard strata "very small 150–500" and "small 501–1,000" are used. Pools under 150 rows (darwin
  116, mc2 107, seeds 140, planning-relax 121, regime 134, CKD 133) are reported in "≤ 500".
- No mid/large stratum: the change is aimed at SB/SM.

**Near-zero cut-off:** a problem whose BASE error is < 0.01 is excluded from rules 1–2 and reported.
- From the pool run this is expected for 5 binary problems: PhiUSIIL ×2 (0.0000), CKD (0.0000),
  regime_alimentaire (0.0056), breast-w (0.0090).
- **Rule scope:** about 16 binary and 12 multiclass problems. The exact list is the run's BASE.

**Protocol** (the miter-dev v1 runner, unchanged; `run_ug.py` is a copy of exp/binning `run_qb.py`):
- outer: 3 splits/draws;
- inner: 5×5 repeated k-fold for pools ≤ 500, else 8-fold; each child early-stops ("adaptive") on its
  held-out fold;
- prediction = mean of the children; lr 0.05, cap 10,000 trees, 1 thread;
- error: 1 − AUC (binary), log loss (multiclass);
- one problem per process, RSS cap 3.5 GB;
- the run also records each child's mean tree depth and share of depth-0 trees (the mechanism).

## 5. Power check

1. **Problems that change:** all of them. Every symmetric level is scored differently. Rule scope ≈ 16
   binary + 12 multiclass.
2. **Smallest achievable p:** the one-sided bootstrap p (§7) has a floor of 1/10,001. With 4 tests under
   Holm, the first threshold is 0.0125. Reachable: e.g. ≥ 12/16 binary problems better by more than their
   noise.
3. **Effect vs noise:**

   | | binary (16) | multiclass (12) |
   |---|---|---|
   | A/A band (95th pct of \|rel\|), existing raws | 2.33% | 0.81% |
   | A/A SD | 1.1% | 0.4% |
   | A/A median | +0.06% | +0.07% |

   - A −1% median should be detectable on multiclass.
   - On binary it is borderline: a true −1% with SD ~1–1.5% per problem gives a bootstrap p around
     0.01–0.05. The binary test is likely to fail at effects under about −1.5%. Accepted: binary is
     where H3 already acts.
4. **Worst-problem bound:** a change that acts everywhere. Bounded through harm counted against A/A
   (rule 2), not a fixed worst case. The worst problem is reported.
5. **Near-zero:** 5 binary problems (above).

## 6. A/A band (existing raws, as asked)

- Source: `notes/miter_dev/raw/suite/{BASE,BASE_AA}`, the miter-dev v1 pool run. BASE_AA = BASE with seed
  offset 7, an older build (feat/vector-leaves, before H3 and CTRMC4).
- Per type, over the set's problems with pool-run BASE error ≥ 0.01:
  - band = 95th percentile of \|BASE_AA/BASE − 1\|;
  - AAharm = number of problems with A/A rel > band;
  - **binary: 16 problems, band 2.33%, AAharm 1. Multiclass: 12 problems, band 0.81%, AAharm 1.**
- No new BASE_AA is run (compute). This assumes the seed noise of today's build is like the older
  build's. The REPORT will flag it if BASE moved a lot from the pool run.

## 7. Decision rule (`summarize_ug.py`, printed per rule)

- **Tests:** for each candidate C ∈ {UGAIN, UGAIN_LCB} and type T ∈ {binary, multiclass}, 4 tests.
- **rel** = err_C / err_BASE − 1 per problem. err is the mean over the 3 outer splits; a problem counts
  only when both arms have all 3.
- **Scope:** problems of type T with BASE err ≥ 0.01.

1. **Effect:** the median rel < 0, and the one-sided bootstrap p ≤ its Holm threshold.
   - Bootstrap: 10,000 resamples of problems, seed 0; p = (#{resampled median ≥ 0} + 1) / 10,001.
   - Holm over the 4 (C, T) tests at α = 0.05.
2. **Harm:** #problems with rel > band_T ≤ AAharm_T + 2 (binary: ≤ 3; multiclass: ≤ 3).
3. **Time:** total fit CPU seconds of C over all problems of type T ≤ 1.35 × BASE's (`process_time`, so less
   sensitive to machine load).
4. **(C, T) passes** iff 1–3 hold.
   - If both candidates pass for a type, the one with the lower median is taken. The decision is per type
     (binary and multiclass separately).
   - The reference arms are reported:
     - NOH3 vs BASE;
     - UGAIN_NOH3 and UGAIN_LCB_NOH3 vs BASE, vs NOH3, and vs their H3 twins.
   - "UGAIN can replace H3" is **suggested** (not decided) when UGAIN_*_NOH3 vs BASE has median ≤ 0,
     passes rules 2 and 3, and is not worse than its H3 twin (median rel ≤ 0).

Reported whatever the outcome:
- median and 90% bootstrap CI;
- better/worse counts and the worst problem;
- per stratum;
- per problem, with mean tree depth (does UGAIN_LCB actually stop levels on real data?);
- CPU per arm;
- CPU per tree (separating implementation cost from extra trees);
- the number of children that reach the 10,000-round cap.

## 8. Gates after a pass

1. A confirmatory prereg on fresh data before any default discussion:
   - the ≤ 1k binary/multiclass problems of C_dev (miter-dev inventory minus v1), plus the BeyondArena SB/SM
     tasks;
   - only the passing (C, T).
2. LIB gate on that confirmation: the switch replaced by a parameter, then 62/62 with it off, and bit-for-bit
   equal to the switch on the set.
3. Speed: the experimental code builds a second (Q) histogram from the rows, with histogram subtraction
   off. A library version would add Q to the HistBin kernels; it must keep the time ratio.

## 9. Outcomes

- **Pass (any (C, T)):** write the confirmatory prereg (§8.1). Also an amendment to consider per-candidate
  SE noise (prior-art item d) as a follow-up arm.
- **Fail:** the failed-prereg analysis (memory "failed-prereg-analysis"):
  - Did the LCB stop levels (depth columns)?
  - Did UGAIN change which splits win (problems with large |rel|)?
  - Is the binary miss H3 overlap (compare with the NOH3 arms)?
  - Does the winner's curse dominate? If so, a follow-up arm with an agtboost-style max correction
    (z growing with √(2 ln K), K = candidates per level) or held-out selection.
  - No quiet re-run.
- **Partial** (e.g. multiclass passes, binary fails): per type, as above.

## 10. Compute (after timing block T, through the coordinator)

Launch: `S=<scratchpad> $S/wt_ug/benchmarks/ugain/launch_ug.sh run 3`. It refuses to start before
`T end` is in `$S/q/evening_T.out`. Summary: `launch_ug.sh summary`.

Estimate:
- From the pool run, BASE on these 33 problems took 4,877 s, about 1.4 process-h. darwin (2,100 s) and
  movement_libras (1,519 s) dominate.
- Smoke (§2): UGAIN 1.4–1.6× BASE CPU, UGAIN_LCB 0.9–1.1×.
- Total, assuming UGAIN ≈ 1.4–2× BASE:

  | arms | process-h |
  |---|---:|
  | BASE | 1.4 |
  | UGAIN + UGAIN_LCB | 2 × (1.8–2.8) |
  | NOH3 + UGAIN_NOH3 + UGAIN_LCB_NOH3 (binary half, ~0.7 h of BASE) | 0.7 + 2 × (0.9–1.4) |
  | **total** | **≈ 8–12** |

- About **3–4.5 h wall on 3 workers**: arms run in sequence and darwin dominates each arm's tail.
- Memory: one problem per process, 3.5 GB cap (BASE peak in the smoke ≤ 0.4 GB).
