# Task K prereg: one multiclass system (shared trees for K = 3) + the round-cap fix for large K

FROZEN 2026-12-04 (owner-approved amendments from the coordinator applied), written by agent K before
any run of these arms on these sets (only the letter diagnosis, below, ran). Freeze = the commit of this
file with the files whose sha256 are listed in §6. Rule: METHODOLOGY_v2 §4, amended in §5.

## 1. The changes

**SH_ALL**: multiclass symmetric fits use one shared structure per round with vector leaves
(`multiclass_trees="shared"`) for every K >= 3. Today (`BASE`, `multiclass_trees="auto"`) uses shared only
for K >= 4 (`kSharedAutoMinClasses = 4`, src/core/booster.cpp) and K per-class trees at K = 3.
- No library change is needed for the test: the parameter `multiclass_trees="shared"` exists.
  A later adoption = `kSharedAutoMinClasses` 4 -> 3 (one constant), bit-identical outside K = 3.
- Scope: K = 3 only. At K >= 4 SH_ALL is BASE bit for bit (checked: K 5 and 6, auto == shared
  predictions bitwise; K 3: auto == per_class bitwise, != shared). Binary and regression untouched.
  So SH_ALL runs only on K = 3 problems.

**SH_CAP30K** (the letter fix from the diagnosis, §2): the round cap 10,000 -> 30,000 (runner / TabArena
adapter `n_estimators`; adaptive early stopping unchanged). It changes only fits that reach 10,000 rounds
without stopping; every other fit is identical (training is deterministic, the cap only truncates).
Scope: shared fits (K >= 4). In the miter-dev BASE run, 3 of 19 K >= 4 problems hit the cap
(movement_libras K 15: median child 9,919 rounds; JapaneseVowels K 9: 9,993; nursery K 4: 10,000).

## 2. Development evidence (does not count)

- E24a dev (pre-categorical-fix, pre-vector-leaves): K = 3 SH_RP vs BASE median -0.21%, 4/7 better,
  worst +6.50% (penguins); E24a stage-1 K = 3 reference -0.16%, 3/5, worst +3.15% (Waveform).
- **letter diagnosis (2026-12-04, this task; full table in REPORT):** E24's +5% on letter is the round
  cap, not the shared structure. Full letter, E24 split fold 0 (12,800 train / 3,200 val / 4,000 test):
  per-class 0.0892 (5,000 cap, ES 50, best 4,232; and 0.0892 with 20,000 cap + adaptive ES, best 8,483);
  shared 0.0924 at 5,000 rounds (cap hit: +3.7%, = E24), 0.0854 at 10,202 rounds (-4.3%), 0.0831 at
  20,000 (cap hit again: -6.8%). Depth 7/8, lr 0.1, min_data_in_leaf 20, R, Z did not beat plain shared
  with more rounds (one fold; ±1-2% is within noise).
- miter-dev letter pilot (1,000 rows, 8-fold bagging, runner cap 10,000): 6 of 24 shared children
  reach >= 99% of the cap.

## 3. Arms

| arm | params | runs on |
|---|---|---|
| BASE | runner defaults (lr 0.05, cap 10,000, adaptive ES; multiclass_trees auto) | all problems below |
| BASE_AA | BASE, seeds + 7 | K = 3 problems (A/A floor of the K = 3 scope) |
| SH_ALL | multiclass_trees = "shared" | K = 3 problems |
| SH_CAP30K | n_estimators = 30,000 | the 19 suite problems with K >= 4 |

All arms fresh on one build: `exp/mc-one-system` = feat/compact-default 45390ff (no library change),
venv `$S/venv_mc1` (pandas 3 stack of venv_smallbin_q + this worktree).

## 4. Sets (miter-dev protocol: METHODOLOGY_v2 §3.3; runner = run_dev.py of exp/miter-dev + 3 switches)

**K = 3 scope (15 problems):** suite v1 (frozen, sha256 d66a8478...): balance-scale (70), seeds (72),
ann_thyroid (75); extra role `xk3` = every K = 3 dataset of the miter-dev inventory (E24a-E28 pools)
not in v1 (`build_mc1_suite.py`, no choice by hand), natural form (3-fold, seed = pid) except
Interest_Rate (25,000 rows), which gives only subsampled problems (500 / 1,000 / 3,000 train rows,
3 draws, test <= 20k), as v1 does for large sources:

| pid | dataset | rows (train) | seen in a shared-vs-per-class test? |
|---|---|---:|---|
| 70 | balance-scale | 625 | yes (E12 / E24 dev) |
| 72 | seeds | 210 | no |
| 75 | ann_thyroid | 7,200 | yes (E24a K=3 reference) |
| 200 | BraidFlowSessionLevel | 2,364 | yes (E24 conf) |
| 201 | cmc | 1,473 | no |
| 202 | hayes-roth | 160 | yes (E24a ref) |
| 203-205 | Interest_Rate sub | 500 / 1,000 / 3,000 | no |
| 206 | MyIris | 150 | yes (E24a ref) |
| 207 | new_thyroid | 215 | yes (E24a ref) |
| 208 | penguins | 344 | yes (E24 conf; the +6.5% worst case, pre-categorical-fix) |
| 209 | PopularKids | 478 | yes (E24 conf) |
| 210 | Waveform (v1) | 5,000 | yes (E24a ref; worst +3.15%) |
| 211 | Wholesale customers | 440 | yes (E24a ref) |

Splits are fresh for all (miter-dev seeds, not E24's StratifiedKFold rs 42); data are fresh only for
seeds, cmc, Interest_Rate (5 of 15 problems). No fresh K = 3 pool was searched (owner: E24 K = 3 sets).

**K >= 4 scope (cap arm, 19 problems):** the K >= 4 problems of suite v1 (pids 14-22, 69, 71, 73, 74,
76-81). letter (pilot pid 13 and full letter) is excluded: it was diagnosed.

## 5. Decision rules (METHODOLOGY_v2 §4, amended for these arms; owner-approved 2026-12-04)

Per problem: err = mean log loss over its outer splits; rel = 100 (arm / BASE - 1). A problem counts
only when both arms finished all its splits. **A/A band** = 95th percentile of |A/A rel| over the
multiclass A/A pairs (this run's BASE_AA on the 15 K = 3 problems, miter-dev's BASE vs BASE_AA on the
others; miter-dev multiclass today: 1.17% over 22 problems). **Harm** = #problems with rel above the band
<= #A/A problems above the band (same problems) + 2.

**SH_ALL (scope K = 3, 15 problems): non-inferiority (owner's choice; its purpose is one system).**
1. Effect: the upper end of the 90% bootstrap interval of the median rel (10,000 resamples of problems,
   seed 0) <= +0.5%.
3. Harm over the 15 problems.
5. Time: sum of secs SH_ALL / BASE over the 15 problems <= 1.0x.
SH_ALL passes when 1, 3 and 5 hold.

**SH_CAP30K (scope K >= 4, 19 problems).** 16 of the 19 are expected bit-identical (rel = 0), so the
effect and the time are judged only on the **capped problems**, fixed before the run:
- **Capped set = pids 71 (movement_libras, K 15), 76 (JapaneseVowels, K 9), 79 (nursery, K 4).**
  Derivation (`capped_set.py`): a K >= 4 suite problem is capped when, in miter-dev's BASE run
  (`$S/wt_dev/benchmarks/miter_dev/raw/suite/BASE/<pid>_s<k>.csv`, branch exp/miter-dev, column `trees` =
  median best iteration of the split's children), the median of `trees` over its splits is >= 99% of
  the runner's cap 10,000. Values: 71 9,919; 76 9,993; 79 10,000; all others <= 2,249. (sha256 of the
  sha256 list of the 9 CSVs of pids 71/76/79: cc394a3f...)
1. Effect on the capped set: median rel < 0 and no capped problem with rel above the A/A band.
3. Harm over all 19 K >= 4 problems (expected trivially fine).
5. Time on the capped set: sum of secs SH_CAP30K / BASE <= 1.35x.
- 30,000 can still cut fits off (full letter reached 20,000 without stopping). The runner records, per
  split, the children whose best iteration reaches >= 99% of the arm's cap (`at_cap`); the summary
  reports how many SH_CAP30K children hit 30k.
SH_CAP30K passes when 1, 3 and 5 hold.

Elo (rule 2) is not applicable inside these scopes (no reference pool on the extra K = 3 problems); CB
on the 3 suite K = 3 problems is reported only. Rule 4: both arms are bit-identical outside their scope by
construction (§1). Report by K band (3 | 4-5 | 6-9 | >= 10) and size bin. A failed arm keeps today's default.

**Interaction with stage 4:** the stage-4 switches (R / RZU_H2, gated by MITER_EXP_GATE; their scope
includes multiclass <= 1k rows) are off in this test. If both stage 4 and SH_ALL pass, the combination
(R / RZU_H2 on shared K = 3 fits) is untested and needs a joint check before adoption.

**Known limits:** the K = 3 scope has no large-n problem (largest 7,200 rows, ann_thyroid), so SH_ALL's
speed (and quality) is checked only at small n; the three Interest_Rate subsamples (3 of 15 problems)
share one source and are correlated; 10 of the 15 K = 3 problems were seen in earlier shared-vs-per-class
tests (fresh splits only).

## 6. Files (sha256; `$S/mc1`, identical copies in `benchmarks/mc_one_system/` on exp/mc-one-system)

- mc1_suite.json 683d3d223985475a25a3b9319b70cd137ad21e8cdd466edb5fd1b7f11f3703d0
- mc1_arms.json 554184def5515d83e26bada6111a76609d964d4a8061d8cafbe3898c4aaa00ee
- run_dev.py d7b72fcfb4c3ad38fbbc315d80685b71fdfa7c813245070b44f7a38dbd2b29bb
- mc1_summarize.py c6de19542d1fbb4055e6a858786bcf20fe27b4528789a663a00cf631e21252a5
- capped_set.py 49e1f6647db99433eca4425beada26a2aadec860810ebfc7ffd1d6f5696009fc
- launch_mc1.sh 5a075ac38a05821a7bc9efc62319c2fcc78f17e83237f096c6b5193566b5163b
- build_mc1_suite.py da36b57ff223109b0a47eaaf1388d2b5a22ad98e767a2bf4689729d869ae1efa
- miter_dev_v1.json (the frozen suite inside mc1_suite.json) d66a8478ca6f50a690153774923657fd1ba34daa818251ac04d397b09b3bc2a4

The freeze is the commit of this file (as benchmarks/mc_one_system/PREREG.md) with these files.

## 7. Launch (coordinator, after `pgrep -f q/pool.py` and the stage-4 pool are empty)

    S=/private/tmp/claude-501/-Users-kacperpiotrowski-Studia-Projekt-miter/1f6c6a51-2d6a-4aff-a079-ed693b1ffe42/scratchpad
    S=$S nohup $S/mc1/launch_mc1.sh 2 > $S/mc1_raw/launch.log 2>&1 &
    # summary (never trains):
    cd $S/mc1 && MITER_DEV_RAW=$S/mc1_raw MC1_SUITE=mc1_suite.json DEV_RAW=$S/wt_dev/benchmarks/miter_dev/raw \
      $S/venv_mc1/bin/python mc1_summarize.py

Estimate: see REPORT (dry run).
