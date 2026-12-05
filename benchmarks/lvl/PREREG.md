# LVL: per-tree-level row resampling for the symmetric split search, dev pre-registration (agent LVL, 2026-12-05)

**Status:** FROZEN 2026-12-05 by agent LVL, before any run of §3's arms on any problem of §4. The only fits so
far are:
- the unit tests and the hash / thread gates (§1);
- a smoke run on 2 problems *outside* the set (§2).

The sha256 of this file is in `PREREG.sha256`. Any change after the freeze is an amendment (a new dated file).

**Kind:** a dev pre-registration, like UGAIN's and QB's. The set is miter-dev v1 (seen in earlier work), so the result
can only decide "go to a confirmatory prereg on fresh data" or "close". It cannot change a default.
**Methodology:** `notes/METHODOLOGY_v2.md` (A/A band, harm counted against noise) and `notes/PREREG_TEMPLATE.md`.
**Source:** finding #1 of `notes/novelty/GITHUB_SCAN.md` (CatBoost's `sampling_frequency`), IDEAS.md (GitHub scan, #1).

Glossary:
- **LVL**: this task; the split search of a symmetric tree sees a random reweighting of the rows.
- **per level**: a fresh draw at every depth level of the tree (CatBoost `sampling_frequency=PerTreeLevel`);
  **per tree**: one draw for the whole tree (CatBoost `PerTree`).
- **Bernoulli 0.8**: each row kept with probability 0.8, weight 1 (CatBoost `bootstrap_type=Bernoulli`).
- **MVS 0.8**: minimum-variance sampling: row i kept with p_i = min(1, √(g_i² + λ)/μ), weight 1/p_i, Σp_i = 0.8 n
  (CatBoost `bootstrap_type=MVS`, `subsample=0.8`).
- **Bayesian bootstrap**: every row gets weight (−log U)^T, U uniform, T = `bagging_temperature` = 1 (an Exp(1)
  weight); no row is dropped (CatBoost `bootstrap_type=Bayesian`).
- **H3**: `honest_min_depth="auto"` (on main): on binary fits ≤ 1,000 rows the search sees half A of the rows, and
  a level is kept only if its gain on half B is > 0.
- **BASE**: main 524cad7 (H3 and CTRMC4 included).

## 0. CatBoost's semantics, checked in the source (2026-12-05)

Read through `gh api` on catboost/catboost master and tags v0.10.0 to v1.2.10 (the version of our factorial):
- **Default bootstrap (CPU).** `SetNotSpecifiedOptionsToDefaults` (`catboost_options.cpp`): MVS when the loss is
  neither MultiClass/MultiClassOneVsAll nor a multi-regression, task_type CPU, sampling_unit Object; `subsample`
  default 0.8 for MVS. Otherwise the `TBootstrapConfig` default: **Bayesian**, `bagging_temperature` 1
  (`bootstrap_options.h`). `UpdateSampleRateOption` (`defaults_helper.h`): subsample 1.0 below 100 learn rows.
  Confirmed: **binary → MVS 0.8; multiclass → Bayesian, T = 1.**
- **Default sampling frequency: PerTree, not PerTreeLevel.**
  - `oblivious_tree_options.cpp`: `SamplingFrequency("sampling_frequency", ESamplingFrequency::PerTree, taskType)`, a
    CPU-only option. It has been `PerTree` in every tag checked (v0.10.0 … v1.2.10).
  - The Python docstring (`core.py`, also the installed 1.2.10) says `[default=PerTree]`.
  - Only the docs say otherwise: `docs/en/presets.yaml` has `fit__sampling-frequency: PerTreeLevel`, which the
    training-parameters page prints as the default. **The docs are stale; the code defaults to PerTree.**
  - So **GITHUB_SCAN #1's premise is wrong**: CatBoost's default redraws once per tree. Per level is a non-default
    option. Also, the factorial's B factor (`bootstrap_type="No"` vs default, CatBoost 1.2.10) measured **per-tree**
    MVS 0.8 (+0.73% when switched off, 25 tiny binary sets), not per-level MVS. E28's prereg repeated the docs' claim.
- **Per-level mechanics** (`greedy_tensor_search.cpp`, `GreedyTensorSearchOblivious`): inside the depth loop,
  `if (!isSamplingPerTree) DoBootstrap(...)` before `CalcScores`. The derivatives are those of the tree's start,
  so MVS's p_i are the same at every level; only the random draw changes. The level's score is compared with the
  previous level's best score, which was computed on the previous level's sample.
- **MVS** (`mvs.cpp`): s_i = √(Σ_k g_ik² + λ); one threshold μ per block of 8,192 rows (`CalculateThreshold`),
  p_i = min(1, s_i/μ), weight 1/p_i or 0. λ (`mvs_reg` unset) = (mean over leaves of the previous tree's |leaf
  value|)², or (mean |g|)² on the first tree; leaf values include the learning rate.
- **Bernoulli**: sample weights 1; the random choice of rows is in `TCalcScoreFold::Sample` (`takenFraction`).
- **Bayesian** (`GenerateRandomWeights`): w = (−log(U + 1e−100))^T.
- **Leaf values: on all rows, without the bootstrap weights.** `CalcLeafDersSimple` → `CalcLeafDers(indices,
  target, fold.GetLearnWeights(), ...)` over all learn objects (`approx_calcer.cpp`): only the user's object weights
  enter the Gradient/Newton leaf estimation, the default for Logloss and MultiClass. `fold.SampleWeights` (the
  bootstrap weights) are used only by the `Exact` method (Quantile, MAE, MAPE, ...). So the sample affects the
  **structure** only.

## 1. The change

Branch `exp/lvl` from main 524cad7 (commits in REPORT.md). The switch `MITER_EXP_LVL` is read in every fit's
workspace setup (`SymmetricWorkspace::prepare`), with:
- `MITER_EXP_LVL` = `bern`, `mvs`, `bayes` (redrawn per level) or `bern_tree`, `mvs_tree`, `bayes_tree` (per tree);
  unset or `0` = off;
- `MITER_EXP_LVL_RATE` (Bernoulli/MVS, (0, 1], default 0.8), `MITER_EXP_LVL_TEMP` (Bayesian, ≥ 0, default 1),
  `MITER_EXP_LVL_MIN_ROWS` (default 100: Bernoulli/MVS keep every row in fits with fewer training rows, CatBoost's
  rule; Bayesian always reweights).

**What it does** (symmetric trees only; `grow_symmetric_tree`):
- Row weights w_i are drawn for level 0 (or once, per tree) and again at the start of each level d ≥ 1 (per level).
  Draws are keyed by (random_state, tree index, level, original row index): independent of the thread count.
- The split search sees w_i·g_i and w_i·h_i: every candidate kind (axis, categorical one-vs-rest and grouped,
  **oblique** (all random directions, also the sampled-rows path), online CTR, EFB bundles). At each new level the
  parents' G and H are recomputed on that level's sample, so a level's gain is children minus parents on the same
  sample (CatBoost instead compares with the previous level's score on the previous sample; ours is the cleaner
  form and differs only there).
- **Leaf values: all rows, weight 1** (CatBoost's semantics, §0): after the structure is chosen, G and H of each leaf
  are summed over every row from the unweighted gradients.
- MVS: p_i from the tree's gradients (all rows), one exact threshold over all rows (CatBoost: one per 8,192-row
  block; the same at ≤ 8k rows); λ as CatBoost (previous tree's mean |leaf value|², first tree (mean |g|)²).
- Row counts (`min_data_in_leaf`, empty-leaf checks) count every row, as H3 does; only g and h are weighted.

**Interactions:**
- **H3** (binary ≤ 1,000 rows): the weights multiply H3's half-A view, so the search sees half A × the sample
  (about 40% of the rows' gradient mass with Bernoulli 0.8). H3's keep-or-stop check is unchanged except that its
  G_A term is the sampled half-A sum of the level; its G_B and H terms use every B row unweighted. Leaf values on
  all rows, as before. The MVS probabilities come from all rows' gradients (B rows included).
- **Histogram subtraction**: switched off whenever the switch is on (`use_axis_sub = false`; CTR subtraction follows
  it). A level's parent histogram was built with the previous level's weights, so parent − small child would mix
  two samples. Per-tree draws would allow subtraction; it is off there too, so per-level vs per-tree compares the
  sampling, not the cost path. At ≤ 5k rows histogram building is a small share of a fit (UGAIN measured
  ≈ 1.2× per tree with subtraction off plus an extra channel).
- **Multiclass**: shared trees (K ≥ 4, `multiclass_trees="auto"`): the structure is grown on the round's random
  projection of the K gradients; the weights act on that sketch; the K per-class leaf values are computed in
  `booster.cpp` from every row (unchanged), i.e. CatBoost's semantics. Per-class trees (K = 3): each class's tree
  draws its own weights (keyed by tree index t·K + k), whereas CatBoost's one vector tree shares one draw over the
  classes. MVS on per-class trees uses that class's |g| (CatBoost: the L2 norm over classes).
- **Bagging** (`bagging_fraction` < 1, off by default): the draw acts on the bagged rows.
- `MITER_EXP_QHIST` together with the switch raises. Leaf-wise trees are unchanged.

**Gates passed before freezing** (`notes/lvl/REPORT.md`):
- switch unset: `benchmarks/ci/model_hashes.py` gives 62/62 lines identical to main 524cad7
  (`notes/ugain/gates/H_main_524cad7.txt`);
- switch set (`bern`, `mvs`, `bayes_tree`; and `MITER_EXP_LOO_F=1`): 50/62 lines change (the symmetric
  configurations), the other 12 are identical;
- `tests/python/test_exp_lvl.py` (26 tests): off = unchanged; every mode changes the model and per level ≠ per tree
  (regression, binary, per-class and shared multiclass); 1 vs 4 threads identical at 40k rows with categoricals
  (axis, K1, CTR, oblique paths) for `bern`, `mvs`, `bayes`; all identity-weight paths (rate 1, below MIN_ROWS,
  temperature 0) give the same model; the 100-row floor; leaf values equal the all-row means (a Bayesian-weighted
  stump); H3 interplay; bagging; leaf-wise unchanged; save/load and pickle; bad specs and QHIST raise;
- `tests/python/test_exp_loo_f.py` (17 tests) for the LOO_F switch of the same build;
- Python suite 433 passed / 34 skipped; C++ suite 108/108 (`-DMITER_WARNINGS_AS_ERRORS=ON`); clang-format 23.1.5,
  clang-tidy (changed files), ruff and mypy clean; CI in REPORT.md.

## 2. Development evidence (does not count)

- **Inside CatBoost** (factorial, `notes/scratch_archive_2026-12-02/gap/fact_summary.txt`, 25 tiny binary sets,
  5 folds × 3 seeds, CatBoost 1.2.10): switching the default bootstrap off (per-tree MVS 0.8 → none) = +0.73%
  median log-error contrast (worse), 15/25. Per level was never measured (§0).
- **In miter, E28** (per-tree MVS 0.8, 2026-12-02, `notes/e28_stage1/s1_summary.txt`): small binary median +0.51%
  (worse), 9/25 better; small multiclass +0.02%. Caveats: leaf values on the weighted sample (not all rows, unlike
  CatBoost), before H3 and before the categorical fix (memory: categorical-bug era).
- **Expected effect:** 0 to −1% median on small binary/multiclass; no evidence for per level. An effect under about
  −1.5% on binary is likely to be missed (§5).

**Smoke** (1 problem *outside* the set, not counted: pilot BAF_base pid 0, binary, n_train 1000; the full protocol,
3 outer splits; run under machine load ≈ 20, so only `process_time` ratios mean anything):

| arm | err (1 − AUC) | CPU s | CPU / BASE | trees (mean per child) | depth |
|---|---:|---:|---:|---:|---:|
| BASE | 0.2310 | 11.7 | 1.00 | 134 | 4.35 |
| LVL08 | 0.2243 | 13.2 | 1.13 | 140 | 4.32 |
| LVL08_MVS | 0.2308 | 12.5 | 1.07 | 113 | 4.35 |
| BAYES_LVL | 0.2366 | 13.8 | 1.18 | 111 | 4.09 |
| LOO_F (own prereg) | 0.2322 | 14.3 | 1.22 | 156 | 4.41 |

- The CPU factor f ≈ 1.07–1.18 per arm fits §10's assumption (1.0–1.3).
- These numbers were seen before the freeze; they changed nothing in the arms or rules.
- Multiclass smoke (pilot letter, 26 classes, shared trees): only BASE and LOO_F were run (LOO_F prereg); none of
  the LVL arms.

## 3. Arms (`benchmarks/lvl/lvl_arms.json`)

| arm | contents | role |
|---|---|---|
| `BASE` | exp/lvl build, switch unset (= main 524cad7 bit for bit, 62/62); H3 auto on | reference |
| **`LVL08`** | `MITER_EXP_LVL=bern`, rate 0.8: Bernoulli 0.8 per level | **candidate** (binary, multiclass) |
| **`LVL08_MVS`** | `MITER_EXP_LVL=mvs`, rate 0.8: MVS 0.8 per level | **candidate** (binary) |
| **`BAYES_LVL`** | `MITER_EXP_LVL=bayes`, T = 1: Bayesian weights per level | **candidate** (multiclass) |
| `LVL_TREE08` | `bern_tree`: LVL08 drawn once per tree | reference (per level vs sampling at all) |
| `MVS_TREE08` | `mvs_tree`: LVL08_MVS once per tree (CatBoost's actual CPU default for binary) | reference |
| `BAYES_TREE` | `bayes_tree`: BAYES_LVL once per tree (CatBoost's actual default for multiclass) | reference |
| `NOH3` | BASE with `honest_min_depth="off"`, binary only | reference |
| `LVL08_MVS_NOH3` | LVL08_MVS with H3 off, binary only | reference (can per-level sampling replace H3's halving?) |

- Candidates by type: the uniform per-level sample on both types, and CatBoost's bootstrap of each type redrawn per
  level (MVS for binary, Bayesian for multiclass). `LVL08_MVS` on multiclass and `BAYES_LVL` on binary run (same
  arm, all problems) and are reported as references.
- Stacking rule: BASE is main with everything accepted (H3, CTRMC4). The NOH3 arms answer a replacement question;
  no decision is taken on them.

## 4. Sets (`benchmarks/lvl/lvl_suite.json`, built by `build_lvl_suite.py`)

**Rule** (fixed, no outcome used): from the frozen miter-dev v1 suite (`miter_dev_v1.json`, sha256 d66a8478…,
role "suite", 100 problems), every binary or multiclass problem whose outer training pool has
- ≤ 1,000 rows (subsampled: `n_train` ≤ 1000; natural 3-fold: `n_src` ≤ 1500) → role **`sbsm`, primary**: the same
  33 problems as UGAIN (checked identical to `ug_suite.json`);
- 1,001–5,000 rows → role **`mid`, secondary**: 17 problems.

| set | stratum (outer pool) | binary | multiclass |
|---|---|---:|---:|
| sbsm | ≤ 500 | 15 | 9 |
| sbsm | 501–1,000 | 6 | 3 |
| mid | 1,001–5,000 | 11 | 6 |

- sbsm problems as in UGAIN's prereg §4 (pools under 150 rows are reported in "≤ 500").
- mid: physionet_sepsis, PhiUSIIL, road-safety, BitcoinHeist (3000 each), kdd_ipums_la_97-small, twonorm,
  Internet-Advertisements, pc2, Higgs (1334), Skin_Cancer_PAD-UFES-20, compas-two-years; kr-vs-k, ldpa, Dry Bean
  (3000), ann_thyroid, fabert (1334), Mobile_Price.
- **Rows below CatBoost's 100-row floor:** inner children of pools ≤ 500 train on 4/5 of the pool. darwin (116),
  mc2 (107) and planning-relax (121) have children under 100 rows, so `LVL08`, `LVL08_MVS` and their twins keep
  every row there (they differ from BASE only by histogram subtraction being off). They stay in the rule scope
  (conservative: they pull the median toward 0) and are reported.

**Near-zero cut-off:** a problem whose BASE error is < 0.01 is excluded from rules 1–2 and reported. From the pool
run: binary PhiUSIIL ×2, CKD, regime_alimentaire, breast-w (sbsm); PhiUSIIL, kdd_ipums, twonorm, Skin_Cancer (mid).
**Rule scope:** about 16 binary and 12 multiclass sbsm problems; mid about 7 binary and 6 multiclass.

**Protocol** (the miter-dev v1 runner, unchanged; `run_lvl.py` is a copy of exp/ugain `run_ug.py`):
- outer: 3 splits/draws; inner: 5×5 repeated k-fold for pools ≤ 500, else 8-fold; each child early-stops
  ("adaptive") on its held-out fold; prediction = mean of the children; lr 0.05, cap 10,000 trees, 1 thread;
- error: 1 − AUC (binary), log loss (multiclass);
- one problem per process (all its fits), killed above 3.5 GB RSS; records mean tree depth and depth-0 share.

## 5. Power check

1. **Problems that change:** all sbsm problems for `BAYES_LVL`; for `LVL08` / `LVL08_MVS` all but the 3 binary
   problems with children under 100 rows (§4). Rule scope ≈ 16 binary (13 sampled) + 12 multiclass.
2. **Smallest achievable p:** the one-sided bootstrap p has a floor of 1/10,001; 4 primary tests under Holm, first
   threshold 0.0125. Reachable (e.g. 12/16 binary problems better by more than their noise).
3. **Effect vs noise** (A/A from existing raws, §6):

   | | sbsm binary (16) | sbsm multiclass (12) | mid binary (7) | mid multiclass (6) |
   |---|---|---|---|---|
   | A/A band (95th pct of \|rel\|) | 2.33% | 0.81% | 2.33% | 0.33% |
   | A/A SD | 1.05% | 0.41% | 1.17% | 0.18% |
   | AAharm | 1 | 1 | 0 | 1 |

   - Expected effect 0 to −1% (§2). A −1% median should be detectable on multiclass; on binary it is borderline
     (p ≈ 0.01–0.05 for a true −1% with SD 1–1.5%). The binary test is likely to fail at effects under about −1.5%.
     Accepted: it is a dev screen, and binary is where H3 already acts.
4. **Worst-problem bound:** the change acts everywhere, so harm is counted against A/A (rule 2), not a fixed worst
   case. The worst problem is reported.
5. **Near-zero:** 5 binary sbsm problems, 4 binary mid problems (§4).

## 6. A/A band (existing raws)

- Source: `notes/miter_dev/raw/suite/{BASE,BASE_AA}`, the miter-dev v1 pool run; BASE_AA = BASE with seed offset 7,
  an older build (feat/vector-leaves, before H3 and CTRMC4). Same source and numbers as UGAIN's §6 for sbsm.
- Per set and type, over the problems with pool-run BASE error ≥ 0.01: band = 95th percentile of
  |BASE_AA/BASE − 1|; AAharm = number of problems with A/A rel > band (table in §5).
- No new BASE_AA is run (compute). The REPORT will flag it if BASE moved a lot from the pool run.

## 7. Decision rule (`summarize_lvl.py`, printed per rule)

- **Primary tests (4):** (`LVL08`, binary), (`LVL08_MVS`, binary), (`LVL08`, multiclass), (`BAYES_LVL`, multiclass),
  on sbsm.
- **rel** = err_C / err_BASE − 1 per problem; err = mean over the 3 outer splits; a problem counts only when both
  arms have all 3. **Scope:** problems of type T with BASE err ≥ 0.01.

1. **Effect:** median rel < 0, and the one-sided bootstrap p ≤ its Holm threshold.
   - Bootstrap: 10,000 resamples of problems, seed 0; p = (#{resampled median ≥ 0} + 1) / 10,001.
   - Holm over the 4 primary tests at α = 0.05.
2. **Harm:** #problems with rel > band_T ≤ AAharm_T + 2 (binary ≤ 3, multiclass ≤ 3).
3. **Time:** total fit CPU seconds (`process_time`) of C over all sbsm problems of type T ≤ 1.35 × BASE's.
4. **(C, T) passes** iff 1–3 hold. If both binary candidates pass, the one with the lower median is taken.
5. **Secondary (mid), not part of the pass:** for each passing (C, T): median rel ≤ +0.25% and #rel > band ≤
   AAharm + 2 on mid. It decides the scope of the confirmatory prereg: ≤ 5,000 rows if it holds, else ≤ 1,000 rows
   only.

Reported whatever the outcome:
- median, 90% bootstrap CI, better/worse counts, worst problem; per stratum; per problem with mean tree depth;
- the reference arms vs BASE (`LVL08_MVS` multiclass, `BAYES_LVL` binary, the three per-tree arms);
- **per level vs per tree**: each candidate vs its per-tree twin (median, p, counts). "Per level matters" is
  *suggested* (not decided) when the candidate beats its twin with median < 0 and one-sided p ≤ 0.05 (no
  correction);
- H3: NOH3 vs BASE, LVL08_MVS_NOH3 vs BASE / NOH3 / LVL08_MVS. "Per-level sampling can replace H3" is suggested when
  LVL08_MVS_NOH3 vs BASE has median ≤ 0, passes rules 2–3, and is not worse than LVL08_MVS;
- CPU per arm and per tree; children near the 10,000-round cap.

## 8. Gates after a pass

1. A confirmatory prereg on fresh data before any default discussion: the ≤ 1k (or ≤ 5k, rule 5) binary/multiclass
   problems of C_dev (miter-dev inventory minus v1) plus the BeyondArena SB/SM tasks; only the passing (C, T); its
   per-tree twin as a reference.
2. LIB gate: the switch replaced by a parameter (e.g. `bootstrap_type`, `sampling_frequency`), 62/62 with it off,
   bit-for-bit equal to the switch on the set.
3. Speed above 5k rows: per-level redraws turn subtraction off; a library version must either keep the ≤ 5k scope
   or rebuild only the small child per parent and subtract within the level's sample.

## 9. Outcomes

- **Pass (any (C, T)):** the confirmatory prereg (§8.1).
- **Fail:** the failed-prereg analysis (memory "failed-prereg-analysis"): did the per-tree twins do better or worse
  (sampling at all vs per level)? Is the binary miss H3 overlap (NOH3 arms: half A × 0.8 may leave too few rows)?
  Do the 100-row-floor problems drag the median? Depth and tree counts (does sampling lengthen fits?). No quiet
  re-run. A follow-up could test rate 0.5–0.66 or per level without H3 as the binary default.
- **Partial** (one type passes): per type, as above.

## 10. Compute (after timing block T2)

Launch: `S=<scratchpad> zsh $S/wt_lvl/benchmarks/lvl/launch_lvl.sh run 4`. It refuses to start before
`T2 end` is in `$S/q/evening_T.out`; each worker waits for 1-min load ≤ 12 and ≥ 25% free memory before each arm.
Summary: `launch_lvl.sh summary`.

Estimate (from the pool run's BASE: sbsm 4,877 s = 1.35 process-h, of which binary 2,740 s, darwin 2,101 s,
movement_libras 1,519 s; mid 1,753 s = 0.49 h), with f = CPU of an LVL arm / BASE ≈ 1.0–1.3 (subtraction off; more
or fewer trees):

| part | process-h (f = 1.15) |
|---|---:|
| sbsm BASE | 1.35 |
| sbsm LVL08, LVL08_MVS, BAYES_LVL, LVL_TREE08, MVS_TREE08, BAYES_TREE | 6 × 1.35 × f = 9.3 |
| sbsm NOH3 + LVL08_MVS_NOH3 (binary, 0.76 h each) | 0.76 + 0.87 = 1.6 |
| mid BASE + 3 candidates | 0.49 + 3 × 0.49 × f = 2.2 |
| **total (LVL)** | **≈ 14.5 (range 13–17)** |
| + LOO_F arm (separate prereg `PREREG_LOO_F.md`, same launch, sbsm + mid) | ≈ 2.1 |
| **total (launch)** | **≈ 16.5 (range 15–19)** |

- The launch also runs `LOO_F` (owner-approved, own prereg); it does not enter this prereg's rules.
- Wall: about **5.5–6.5 h on 4 workers**. darwin (≈ 2,100 s per arm, 9 arms) sits in one shard and sets the tail.
- Memory: one problem per process, 3.5 GB cap (BASE peaks ≤ 0.4 GB on these sizes).
- BASE and NOH3 are bit-identical to UGAIN's arms of the same names (same runner, same build behaviour with the
  switch unset); they are rerun anyway, so CPU ratios come from one run.
