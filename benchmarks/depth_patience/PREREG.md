# Task DP prereg: depth by data size, fixed patience, and when oblique splits pay

STATUS: DRAFT FOR OWNER REVIEW (written 2026-12-04 by agent DP before any run of these arms; no benchmark,
no fit and no code change has been run for this task). It becomes FROZEN when the owner approves it and the
approved text is committed on `exp/depth-patience` as `benchmarks/depth_patience/PREREG.md`. Runner and
summary scripts do not exist yet: they are written after the freeze and their sha256 are added in a
dated amendment (§11) **before the first run**; an amendment may add hashes and fix typos, never change
an arm, a set or a rule. Template: K's `notes/mc_one_system/PREREG.md`; rules: METHODOLOGY_v2 §4.

Owner additions included: B4 OBL_CONT and the continuous-feature descriptors (2026-12-04);
"combination signal" descriptor and arm B5 OBL_RIDGEGATE (2026-12-04, correction: feature-feature
correlation is the wrong predictor; it stays only as a comparison descriptor).

## 0. Facts checked in the code (main 2c7e6b9)

- Depth: symmetric `max_depth` -1 = 6 (`booster.cpp:144`), allowed [1, 8] (`kMaxSymLeaves = 256`,
  `booster.cpp:26/147`). Leaf ids of symmetric trees are `uint8_t` (`symmetric_tree.hpp:41`,
  `find_sym_oblique_split(... const std::uint8_t* leaf_ids ...)`): depth > 8 needs a wider leaf-id type
  through the learner (Block C, feasibility first).
- Patience: `early_stopping_rounds="adaptive"` = (rounds, rate, offset) = (300 if n_fit <= 10,000 else
  max(20, round(3e6 / n_fit)), 0.3, 20); patience(best_iter) = max(rounds, round(0.3 (best_iter - 1) + 20))
  (`booster.py adaptive_early_stopping`, `booster.cpp:54`). Improvement = `vloss < best - 1e-12`; stop when
  `since_best >= patience(best_iter)`. Fixed 300 = `early_stopping_rounds=300` (rate 0).
  Consequence: for n_fit <= 10,000 the two rules are **identical** for every fit whose best iteration
  stays <= 933; they can differ only when best > 933 or n_fit > 10,000.
- Oblique candidates: per level m = `m_mult` x ceil(sqrt(p_elig)) (symmetric default m_mult 4,
  `oblique.cpp:601-605`), each on k in {2, 3} random eligible features with N(0,1) weights quantized to
  int16, projection of the int16 codes binned into 64 equal-width bins (`symmetric_oblique.cpp:733+`).
  Axis-only = `m_mult=0` (existing parameter).
- **Eligibility for oblique (owner question): only "numeric and not constant"** (`oblique.cpp:586`,
  `!ds.quantizer(j).is_constant`). Low-cardinality / discrete numeric features (hour of day, station
  codes, 0/1 one-hot columns) **are not excluded** today. Categorical features never enter projections.
- histree's guided selectors (§5.4) use axis-gain leaders (GP) and a ridge fit of the **gradient** (GL);
  no feature-feature correlation selector exists in `histree/gb/oblique*.py` (checked: no corrcoef /
  correlation of features). So the owner's "wrong signal" concern does not apply to histree's GP/GL;
  their problems are different (bug list §5.4). This prereg adds no feature-feature selector.

## 1. Builds, environment

- Block A: branch `exp/depth-patience` = main 2c7e6b9, **no library change** (parameters and a runner
  only). Worktree `$S/wt_dp`, venv `$S/venv_dp` (copy of `venv_vec` + this worktree).
- Block B/C: the same branch plus switches (`MITER_EXP_OBL_GUARD`, `MITER_EXP_OBL_GATE`,
  `MITER_EXP_OBL_GUIDED`, `MITER_EXP_OBL_CONT`, `MITER_EXP_OBL_RIDGEGATE`, `MITER_EXP_MAX_DEPTH`).
  Gates before any Block-B run: switches unset -> `benchmarks/ci/model_hashes.py` 62/62 identical to a
  main-2c7e6b9 reference made in stage A0; each switch set -> 1 thread == 4 threads bitwise, save -> load
  reproduces predictions; C++ and Python suites; CI green on push. **Block A's BASE / BASE_AA / D7 / D8
  results are reused in Block B only if the 62/62 hash gate holds**; else BASE and BASE_AA are rerun.
- Every fit / problem in its own process, RSS cap 3.5 GB (`guard.py` or the runner's own cap), FAIL_MEM
  marker. Load gate before each process (1-min load <= 12, memory_pressure free >= 25%). Big runs only
  through the coordinator's queue.

## 2. Sets

### 2.1 Derivation set D = miter-dev v1 suite + speed set S (4 datasets x 3 sizes)

- **miter-dev v1 suite**, 100 problems (frozen, `miter_dev_v1.json` sha256 d66a8478...; exp/miter-dev
  dcad548), protocol unchanged (METHODOLOGY_v2 §3.3: 3 outer splits; inner 5x5 repeated CV when the
  pool <= 500 rows else 8-fold; each child early-stops on its held-out fold; prediction = mean of
  children; 1 thread per fit; lr 0.05; cap 10,000 rounds).
- **Speed set S** (frozen data, `notes/speed_set/manifest.json`, seed 20261204): L's four datasets
  higgs (bin), airlines (bin, 4 cat), pm10 (reg, 3 cat), covtype (mc K = 7), each at n = 10k / 50k /
  200k (the nested first n pool rows; validation = pos % 10 == 9, so n_fit = 0.9 n; test 50k). One fit
  per seed, no bagging, 4 threads, lr 0.05, cap 10,000 rounds; seeds 0, 1, 2 (BASE_AA: 7, 8, 9).
  An S "problem" = dataset x size, error = mean test error over its 3 seeds. 12 problems.
- n_fit = rows passed to `fit`: miter-dev child = 4/5 of the pool (pool <= 500) else 7/8; S = 0.9 n.

**Size buckets (by n_fit) and problem counts in D** (counted from the frozen suite and the S manifest):

| bucket (n_fit) | binary | multiclass | regression | miter-dev total | S problems | D total |
|---|---:|---:|---:|---:|---:|---:|
| < 1k | 21 | 12 | 15 | 48 (26 natural, 22 subsampled) | 0 | 48 |
| 1k-5k | 11 | 6 | 8 | 25 (14 natural, 11 subsampled) | 0 | 25 |
| 5k-20k | 12 | 4 | 11 | 27 (natural) | 4 (10k) | 31 |
| 20k-100k | 0 | 0 | 0 | 0 | 4 (50k) | 4 |
| >= 100k | 0 | 0 | 0 | 0 | 4 (200k) | 4 |
| all | 44 | 22 | 34 | 100 | 12 | 112 |

(S by type: binary higgs + airlines = 6 problems, multiclass covtype 3, regression pm10 3.)
miter-dev caps sources at 25k rows, so its largest child fits ~14.6k rows: **above 20k rows only S
speaks (4 problems per bucket).** Stated as a limit, not hidden.

### 2.2 Confirmation set C (chosen by rule, not by hand)

- **C_dev** = every dataset of the miter-dev inventory (`exp/miter-dev benchmarks/miter_dev/
  inventory.csv`, 241 rows) that loaded without error, is not a BeyondArena duplicate, and is **not
  used in miter-dev v1 (suite or pilot)**: 155 datasets, natural form, the same protocol (3-fold outer,
  seed = 1000 + row index i of the inventory; ids recorded in the suite file built by a script).
  Counts by bucket (n_fit = 7/8 or 4/5 of 2/3 of min(n, 25k)): < 1k 115 (40 bin / 21 mc / 54 reg),
  1k-5k 32 (13 / 3 / 16), 5k-20k 8 (1 / 4 / 3), >= 20k 0.
  Note: 10 of them are K's xk3 K = 3 problems (used in task K for shared vs per-class, not for depth or
  oblique); many were in E22-E28 pools with older builds; data were never used for a depth, patience or
  oblique decision.
- **C_S** = taxi, the speed-set dataset not among L's four (reg, 17 features, 9 cat; `total_amount`
  dropped), at 10k / 50k / 200k, seeds 0-2 (BASE_AA not run on C).
- A confirmation run is restricted to the **scope of the rule being confirmed** (the buckets where the
  derived rule differs from BASE). No BeyondArena / TabArena data (level T is never used to choose).

### 2.3 Pilot P (kill-only; METHODOLOGY §2.1)

pids 0 (BAF_base sub 1k, bin), 13 (tamilnadu-electricity sub 1k, mc), 23 (CERN sub 1k, reg),
36 (sylva_prior natural, bin). Used for the replay gate (A0), B-arm smoke and kill rule (§6.2).

## 3. Metrics and common definitions

- err: 1 - AUC (binary), log loss (multiclass), RMSE / std(y_test) (regression). Per problem: mean over
  outer splits (dev) or seeds (S). rel = 100 (err_arm / err_BASE - 1), BASE = D6 with adaptive patience.
  A problem counts only when both arms finished it (FAIL_MEM: §7).
- **A/A**: BASE_AA = BASE with seeds + 7, same build. Band per task type (binary / multiclass /
  regression) = 95th percentile of |A/A rel| over the dev problems of that type; for S problems
  band_S = max |A/A rel| over the 12 S problems. (Informational, old build: dev multiclass 1.17%,
  regression 3.58%.)
- **harm(scope)** = # problems in the scope with rel > their band; **AAharm(scope)** = # problems in the
  same scope with A/A rel > band. For C (no A/A run): AAharm = ceil(0.05 N).
- Bootstrap: 10,000 resamples of problems, seed 0; 90% percentile interval of the median rel.
- **CPU**: process CPU seconds of the fit (`time.process_time`, new column) and wall; both noisy on the
  shared machine, so every CPU rule also gets the **exact proxy "rounds trained"** (rounds until the stop,
  incl. patience) x per-tree cost measured once per arm on the quiet profile fits. Exact timing: task T.
- Extra columns recorded per split: child best iterations (all, not only the median), rounds trained,
  peak RSS (ru_maxrss of the problem process at the end of the split = peak over its fits so far; S: one
  process per fit = exact per-fit peak), `at_cap` count (best >= 99% of the cap), n_fit, cpu_secs.

## 4. Block A: depth x patience (no library change)

### 4.1 Arms

| arm | params (on top of the runner defaults n_jobs, random_state, n_estimators 10,000, lr 0.05) | env |
|---|---|---|
| BASE = D6 | `early_stopping_rounds="adaptive"` (max_depth -1 = 6) | none |
| BASE_AA | as BASE, seed offset + 7 | none |
| D7 | `max_depth=7`, adaptive | none |
| D8 | `max_depth=8`, adaptive | none |
| D6_P300 | `early_stopping_rounds=300` (rate 0) | none |
| D7_P300 | `max_depth=7`, `early_stopping_rounds=300` | none |
| D8_P300 | `max_depth=8`, `early_stopping_rounds=300` | none |

**One fit serves both patience rules (exact replay).** Each depth is fitted once with the union patience
`early_stopping_rounds=300, early_stopping_rate=0.3, early_stopping_offset=20` (= max(300, 0.3 (best-1)
+ 20) >= both rules' patience at every round). Training is deterministic and stopping only truncates, so
the trees of a shorter-patience fit are the first trees of the union fit. From the recorded `val_loss_`
the runner replays each rule with the library's exact logic (§0) to get its best iteration and stop
round, then predicts the test rows with `num_iteration = best`. For n_fit <= 10,000 the union rule is the
adaptive rule itself. Runs: BASE_U, BASE_AA_U, D7_U, D8_U (4 runs instead of 7; P300 arms cost nothing).
- **Gate A0 (before any run):** on the pilot P, for D6 and D8, direct fits with each rule vs the replay:
  identical best_iteration_ for every child and bitwise-identical test predictions. If it fails, the 7
  arms are run separately (cost x ~1.75).
- Also replayed, **descriptive only** (no decision): fixed 100, 200, and max(100, 0.1 best) (L's alternative).

### 4.2 Depth rule: derived on D by this frozen procedure

Buckets b in order: [0,1k), [1k,5k), [5k,20k), [20k,100k), [100k, inf). Lower edges t in
T = {0, 1k, 5k, 20k, 100k}.
For depth d in {7, 8} and bucket b, **d qualifies in b** when:
1. median rel(Dd vs BASE) over b's problems <= 0, and
2. harm_b <= AAharm_b + 1 if b has >= 10 problems; harm_b = 0 (no problem above its band) if b has
   < 10 problems (the S-only buckets), and
3. no FAIL_MEM of Dd in b where BASE finished.
**t_d** = the smallest t in T such that d qualifies in every bucket with lower edge >= t, **and** over the
pooled scope n_fit >= t: median rel < 0 and harm <= AAharm + 2. If none: t_d = inf.
**Derived rule:** depth(n_fit) = 8 if n_fit >= t_8; else 7 if n_fit >= t_7 (only when t_7 < t_8); else 6.
Allowed outcomes include "depth 8 everywhere" (t_8 = 0), "7 / 8 by size", and **"no change"**
(t_7 = t_8 = inf). Patience is held at the adaptive rule for this derivation. The rule's arm RULE is
composed per problem from the D6 / D7 / D8 runs (no extra fit on D).

### 4.3 Depth rule: confirmation on C (only when the rule changes something)

Scope = C problems (C_dev + C_S) with n_fit >= min(t_7, t_8). Arms on C: BASE_U and RULE_U (the rule's
depth, union patience). The rule is **confirmed** when, in the scope:
1. median rel < 0, and the upper end of the 90% bootstrap interval < 0 if the scope has >= 20 problems,
   else <= +0.5% (non-inferiority; few problems);
2. harm <= ceil(0.05 N) + 2 (dev bands; C_S uses band_S);
3. CPU: sum of cpu_secs RULE / BASE <= 1.35 (and rounds-trained x per-tree proxy reported);
4. no FAIL_MEM where BASE finished.
If the scope has < 5 C problems (e.g. t = 100k: only taxi 200k) the outcome is "not confirmable on
C" and reported as such, with the S evidence only; no default change is proposed from it.
Not confirmed -> no change. Confirmed -> recommendation for a default-change prereg (not done here).

### 4.4 Patience: non-inferiority (as K's SH_ALL)

Primary comparison D6_P300 vs BASE; at a confirmed depth rule also RULE_P300 vs RULE (composed).
- **Affected set** (determined from the BASE curve alone, before looking at P300's test error): a problem
  is affected when, for at least one child / seed, the replayed P300 best iteration differs from the
  adaptive one. Unaffected problems have rel = 0 exactly (checked: bitwise-equal predictions; a mismatch
  is a runner bug and stops the analysis).
- P300 **passes** when, on the affected set of D: (1) the upper end of the 90% bootstrap interval of the
  median rel <= +0.5%; (2) harm <= AAharm + 2 (same problems); (3) on the S problems with n_fit >= 20k
  no problem above band_S. Reported: CPU ratio = sum of rounds trained P300 / adaptive (exact) and
  cpu_secs ratio (noisy), overall, by bucket and by task type; also on C (free replay) when C is run.
- If the affected set has < 10 problems, the verdict is limited to "non-inferior where it differs" and
  that is stated.

## 5. Block B: when oblique splits pay (code behind switches, depth 6 first)

### 5.1 Arms (all at depth 6, adaptive patience, union-patience runner)

| arm | switch / params | what |
|---|---|---|
| B0 NO_OBLIQUE | `m_mult=0` | axis + categorical + CTR only |
| B1 OBL_DEB | `MITER_EXP_OBL_GUARD=deb` | oblique gains debiased (5.2) |
| B2 OBL_VALGATE | `MITER_EXP_OBL_GATE=200` | first 200 rounds both ways, keep the better mode (5.3) |
| B3b OBL_GUIDED_MIX | `MITER_EXP_OBL_GUIDED=mix` | half of the m candidates guided (5.4), half random; m = 4 m0 |
| B3c OBL_GUIDED_MIX_LOW | `MITER_EXP_OBL_GUIDED=mix`, `m_mult=2` | the same at half the candidates |
| B3a OBL_GUIDED_ONLY | `MITER_EXP_OBL_GUIDED=only` | pilot P only, descriptive |
| B4 OBL_CONT | `MITER_EXP_OBL_CONT=100` | oblique only from continuous numeric features (5.5) |
| B5 OBL_RIDGEGATE | `MITER_EXP_OBL_RIDGEGATE=<tau*>` | oblique on only if the combination signal > tau* (5.6) |

Problems with < 2 non-constant numeric features (B0-B3) or < 2 continuous features (B4) have oblique off
already; they are bit-identical by construction (checked) and are excluded from that arm's scope.

### 5.2 B1 OBL_DEB (gain-variance guard)

For an oblique candidate at a level, with parent leaves l and children c (left/right) of each:
gain_deb = sum_l [ sum_{c in l} (G_c^2 - n_c s_l^2) / (H_c + lambda) - (G_l^2 - n_l s_l^2) / (H_l + lambda) ],
s_l^2 = within-leaf variance of the gradients in parent leaf l (from per-leaf sum g, sum g^2, n; one extra
per-leaf accumulator, no per-bin channel). This is M2's `deb=1` (sum over parent leaves of Var(G)/(H+lambda))
under within-leaf homogeneous variance. Applied to oblique candidates only (axis, categorical, CTR gains
unchanged), so an oblique direction wins only when it beats the others after removing its expected noise
gain. On the sampled path the variance comes from the sample, the winner's exact rebuild uses all rows.
Multiclass shared: sum over classes of the per-class terms on the sketch gradients as the split score uses.

### 5.3 B2 OBL_VALGATE

The booster grows the first R = 200 rounds twice from the same start (mode O: today's oblique; mode A:
m_mult = 0), each with its own validation scores; at round R (or at each mode's early stop if earlier)
it keeps the mode with the lower best validation loss (tie -> O) and continues that model only.
Bitwise: the kept model equals a plain fit of that mode. Reported: which mode was kept per child,
extra cost = the losing mode's R rounds (rounds trained, cpu_secs). Caveat stated: the gate reuses the
early-stopping fold (mild optimism).

### 5.4 B3 OBL_GUIDED (re-implemented with care)

**Suspected problems in histree's guided selectors** (`histree/src/histree/gb/oblique.py`; B3 suite =
16 OpenML regression sets x 5 folds, node-wise best-first trees, 31 leaves, ES 50). Recomputed from
`research/results/b3/*.json`, rel vs R at m = m0 over 80 dataset-folds: G median -0.06% / mean +2.22%,
GL +0.06% / +1.57%, GP +0.31% / +3.38%, MIX3 -0.06% / +2.26%, ADA +0.02% / +2.66% (heavy right tail,
median ~ 0). Likely causes, to avoid in miter:
1. **ADA null is wrong:** its permutation threshold calls `cand_GP` / `cand_GL` with `pf = np.zeros(p)`,
   so the "leaders" are always features 0-3 (GP) and 0-5 (GL), not the node's; and when the gate rejects,
   it also switches the axis split to AX_ET (random threshold) -> ADA confounded with extra-trees.
2. **GP weights fixed at (1, +-1)** in global min-max space: only 45-degree directions; a + 2b is never
   found; min-max scaling is distorted by outliers (histree's own robustness notes).
3. **GL ignores the hessian** (ridge of g, unweighted; fine for L2 only) and uses dense 6-feature
   directions (vs 2-3 for R), plus a large random perturbation (0.5 ||w||) for the other candidates.
4. **Leaders by marginal axis gain:** both GP and GL only consider the features with the best single axis
   split, so a pure interaction (a + b with weak marginals, the case oblique should win) is missed, and
   the guided direction often nearly coincides with the best axis split (redundant).
5. **In-sample selection bias:** GL is fitted to the node's gradients and scored on the same rows; GP
   evaluates all 12 pairs and keeps the top by "excess gain". Guided gains are optimistic relative to
   axis gains -> oblique chosen too often -> overfit (consistent with median ~ 0 but heavy right tail).
6. **Budget not equal:** G = all 12 GP pairs + max(1, m - 12) GL, i.e. >= 13 evaluations against R's m0
   (<= 12 for p <= 144); `cand_GP` always evaluates 12 pairs whatever m (MIX3 / GP cost understated).
7. GP's top-m filter by excess then max raw gain can drop the best pair when m < 12.
8. One global `np.random` stream: guided arms shift the random candidates of R/MIX parts (confound in
   paired comparisons, not a bug).
9. Not transferable as is: node-wise trees, regression only, 16 sets. In a symmetric tree one direction
   serves all leaves of a level: statistics must be **within-leaf** (centred per leaf), otherwise the
   pooled correlation re-finds the between-leaf structure the earlier levels already used.
10. Feature-feature correlation (owner's concern): not used by histree's GP/GL (checked); not used here
    either (correlated a ~ b makes a + b redundant with an axis).

**miter design (per level, in int16 code space, the space projections are evaluated in):**
- Working response z = -g / h, weights h; per parent leaf, centre z and each candidate feature (weighted
  means); feature pool = the oblique-eligible features (B3 runs with today's eligibility; B4 x B3 only in
  the interaction stage).
- Score each eligible feature by |weighted within-leaf corr(x_f, z)|; leaders = top L = min(8, p_elig).
- Guided candidates: pairs (a, b) of leaders, direction = the weighted within-leaf **ridge** solution of z
  on (x_a, x_b) (lambda = 1e-3 x trace / 2), quantized to int16 like random weights; pairs whose direction
  is within 10 degrees of an axis are dropped (an axis does it); then triples of the top 3 leaders the
  same way; take candidates in order of the pair's ridge R^2 until the guided quota is filled; fill the
  rest with random R_uni candidates (same RNG stream position as BASE for the random part: the random
  candidates of B3b are the first m/2 of BASE's).
- Statistics on the level's rows, or on the oblique sample when n > `oblique_sample_rows` (as today).
- Threshold / gain: unchanged 64-bin search, so guided and random candidates compete on equal terms.
- **Unit tests before any benchmark (B3 does not run if any fails):** (a) y = x1 + x2 + noise, 20 noise
  features, n = 10k, regression and binary: the top guided direction uses {x1, x2} and has cosine >= 0.95
  to the true direction (in standardized units) in >= 19 of 20 seeds; (b) y = x1 - 2 x3: weight ratio
  within 10%; (c) after a forced first split on x5 with the signal x1 + x2 only in one leaf, the level's
  direction still finds {x1, x2} (within-leaf centring); (d) pure-noise y: over 200 seeds the selected
  leader features are uniform (chi-square p > 0.01); (e) constant, categorical and (with B4) discrete
  features are never selected; (f) 1 == 4 threads bitwise and save/load; (g) weak marginals: y =
  sign(x1 + x2) with x1, x2 each with near-zero axis gain at depth 0 is still found.
- B3a (guided only) runs on P only; B3b / B3c run on D; if B1 passes, B3b is rerun with the guard
  (B3b+B1) in the interaction stage.

### 5.5 B4 OBL_CONT (owner)

A numeric feature is **continuous** when it has > 100 distinct non-missing values in the fit's training
rows (counted on the int16 codes at `ObliqueScratch::prepare`; threshold 100 frozen, not tuned).
Oblique candidates are drawn only from continuous features; with < 2 continuous features oblique is off
for the fit (= B0 for that fit). Axis, categorical, CTR unchanged. Motivation (owner): pm10 has 1
continuous feature (Hour 24 values, Altitude 41 ~ station id, 3 categoricals) and oblique hurts there;
higgs 24 continuous, oblique helps; airlines 3, covtype 9 (+ 45 one-hot), small help.

### 5.6 Combination signal (descriptor) and B5 OBL_RIDGEGATE (owner)

**Combination signal CS** (per problem; descriptor script, no library change; on the outer training pool
of split 0 for dev / the n_fit rows for S, at most 20,000 rows sampled with seed 0):
- Features: the continuous features (5.5), NaN -> median, standardized.
- Target r: the negative gradient at round 0 (regression y - mean; binary y - p_bar; multiclass one
  r_k = 1[y = k] - p_bar_k per class) and after 50 rounds of an **axis-only** miter fit (m_mult = 0,
  depth 6, lr 0.05, no early stopping) on the same rows (r50 = y - pred, y - p, 1[y = k] - p_k).
- R2_ridge = 5-fold out-of-fold R^2 of RidgeCV (alphas logspace(-3, 3, 13)) of r on all continuous
  features. R2_axis = max over continuous features of the 5-fold out-of-fold R^2 of a 32-quantile-bin
  step function of that feature (bin means), fair to non-linear axis splits. R2_lin1 = best single
  linear feature (reported).
- **CS0 / CS50 = R2_ridge - R2_axis** at round 0 / 50 (multiclass: class-share-weighted mean over k).
  CS50 is the primary; CS = NaN (oblique off) with < 2 continuous features.
- Comparison descriptor: mean |Pearson corr| among continuous features (owner: expected not to predict).

**B5 OBL_RIDGEGATE:** at `fit`, CS50 is computed on the fit's training rows as above (in Python behind
the switch; its cost counted); oblique on (today's search) iff CS50 > tau*, else m_mult = 0.
**tau* derived on D by a frozen rule, then B5 tested on C:**
- Emulation on D: rel_B5(tau) per problem = 0 if CS50 > tau (oblique kept = BASE), else rel_B0 (axis-only)
  [CS50 from the descriptor run on the outer pool approximates the per-child value; stated].
- tau* = the grid value in {-inf (never gate), 0, 0.005, 0.01, 0.02, 0.05, 0.10} minimizing the mean of
  rel_B5(tau) clipped to [-10, +10]% over D; ties -> the smaller tau. If tau* = -inf, B5 is not run.
- B5 is then run for real on C (C_dev + C_S) against BASE (the C BASE run is shared with 4.3 when that runs).

### 5.7 Decision rules for Block B (per arm vs BASE, on D; B5 on C)

Scope = the arm's problems where oblique can act (5.1). An arm is
- **better**: median rel < 0, upper end of the 90% bootstrap interval < 0, harm <= AAharm + 2, cpu ratio
  <= 1.35 (rounds-trained x per-tree proxy also reported) -> candidate for a default-change prereg;
- **cheaper and non-inferior**: upper end <= +0.5%, harm <= AAharm + 2, per-tree CPU <= 0.90 x BASE ->
  candidate as a speed change;
- else **fail** (today's default stays).
B0 specifically answers the owner's worst case: **"oblique useless"** iff B0 is cheaper and
non-inferior over the whole D scope; "oblique pays" in a bucket / descriptor tertile iff B0's median rel
there > 0 with the interval's lower end > 0 (descriptive). Whether the 2026-11-28 result ("NO_OBLIQUE
worse in every size and n/p bucket") survives the categorical fix = sign of B0's median per bucket.
**Pilot kill (before D):** each B arm runs on P first; an arm is dropped (not run on D) if its median rel
on P > +2% and it is worse on >= 3 of 4 pilot problems.

### 5.8 "When" table (descriptive, every arm, even if none passes)

Per problem: task type, K, n_fit, p, p_num, p_cat, n/p, missing share, **#continuous features, share
of continuous among all features, mean |corr| among continuous, CS0, CS50, R2_ridge, R2_axis**.
Reported: rel of B0 (and of each arm) by tertiles of each descriptor, by bucket and by type; Spearman
correlation of rel_B0 with each descriptor (bootstrap 90% interval); the S datasets listed one by one.

### 5.9 Interaction with Block A

If the confirmed depth rule changes depth, the best Block-B arm (by median rel among "better" or
"cheaper" arms; if none, B4) is rerun at the new depth on the rule's scope of D (BASE = RULE).

## 6. Block C: covtype-like underfitting (descriptive, one seed)

Covtype S at 200k (seed 0), 4 threads, cap 30,000 rounds, union patience:
- C1 shared (auto, K = 7) depth 8; C2 per-class depth 8 with `time_limit` 4 h (truncation reported);
- C3 shared depth 10 behind `MITER_EXP_MAX_DEPTH` **only if feasible**: leaf ids are uint8 today; the
  change needs a wider leaf-id type in the symmetric learner, the compact format-3 leaf index and
  lignum's oblivious path. Feasibility check first (read-only + a memory estimate: 1,024 leaves x 7
  classes x 8 B = 57 KB per tree, ~1.7 GB at 30k trees). If it is not a contained change, C3 is dropped
  and the reason reported.
Goal: does the gap to LightGBM (0.1481) close (depth 8 at 10k cap: 0.1495)? Reported against L's numbers.

## 7. Multiclass and memory

- Peak RSS recorded per split (dev) and per fit (S). Cap 3.5 GB per problem process (S fits: 3.5 GB;
  covtype 200k depth 8 / 30k rounds: probed first with 40 rounds, cap raised only by the coordinator).
- Expected model size, depth 8 shared vector leaves: 256 leaves x K x 8 B per tree: K = 7 -> 14 KB, K = 15
  (movement_libras) -> 31 KB per tree, <= 0.3 GB at 10k trees; per-class K = 3: 3 trees per round.
- **FAIL_MEM of an arm where BASE finished = a harmed problem** with rel = +inf (it counts in medians
  and harm) and is listed; a depth cannot qualify in a bucket with such a failure (4.2 rule 3). Reruns
  with a higher cap only alone and on the coordinator's decision; their results are reported separately.

## 8. Staged order

- **A0** (light): runner `benchmarks/depth_patience/run_dp.py` (copy of run_dev + suite/arms from env,
  params merged over defaults, union patience + replay, new columns), S runner, C suite builder,
  descriptor script; replay gate on P; main-2c7e6b9 hash reference; sha256 amendment (§11).
- **A1** (queue): D: BASE_U, BASE_AA_U, D7_U, D8_U; S: the same 4 x 3 seeds.
- **A2**: derive the depth rule (script, no fits); patience verdict.
- **A3** (queue, only if the rule changes something): C restricted to the scope: BASE_U, RULE_U.
- **B0-prep**: switches + gates + CI; B3 unit tests; CS descriptor run (light, < 1 h); B0 can start as
  soon as A1 is done (no code: `m_mult=0`).
- **B1** (queue): P kill check, then D + S for B0, B1, B2, B3b, B3c, B4; tau* from B0 + CS; B5 on C.
- **B2**: interaction (5.9; B3b+B1 if B1 passes).
- **C**: covtype runs.

## 9. Compute estimate (process-hours; one heavy process at a time per agent)

Basis: miter-dev BASE on 100 problems took 5.0 process-hours (1 thread per fit, under 2-3 concurrent
processes) and BASE_AA 8.6 h (under ~9 concurrent processes); S from L's runs (4 threads, CPU s per fit at
200k: higgs 243, airlines 129, pm10 221, covtype 841; 50k ~0.3x, 10k ~0.08x) -> ~0.6 CPU-h per S arm
per seed. Depth cost per tree +15-30% (d7) / +30-60% (d8), partly offset by fewer trees (L: same or lower
total CPU at 200k; unknown at small n).

| stage | runs | process-hours (wall of one process) |
|---|---|---:|
| A0 gate + profiles | P, 2 depths x 2 rules direct + replay | ~0.5 |
| A1 dev | BASE_U, AA_U, D7_U, D8_U | 22-35 |
| A1 S | 4 runs x 3 seeds (4 threads) | 7-10 CPU-h, ~3 wall-h |
| A3 C (if needed) | BASE_U + RULE_U on the scope | 2 (scope >= 5k) to 12 (all of C) |
| B prep | CS descriptors, B3 unit tests, P smoke (6 arms) | ~1.5 |
| B dev | B0, B1, B2, B3b, B3c, B4 (~0.8-1.3x BASE each) | 28-40 |
| B S | 6 arms x 3 seeds | 10-13 CPU-h, ~4 wall-h |
| B5 on C | B5 (+ BASE if A3 did not run) | 6-12 |
| interaction | 1-2 arms on the rule's scope | 3-8 |
| C covtype | C1, C2 (time-limited), C3 if feasible | 6-10 CPU-h, ~3-5 wall-h |
| **total** | | **~90-130 process-hours** (Block A alone ~30-50) |

With one process at a time Block A alone is ~1.5-2 days of wall; through the coordinator's queue with 4
single-thread workers (load <= 12) A1 dev is ~6-9 h and the S part ~3 h (one 4-thread process).

## 10. Known limits

- Above 20k fitting rows only S (4 problems per bucket, 3 seeds each) and taxi in C: the large-n
  threshold rests on few datasets; stated in every table.
- C_dev has only 8 problems at 5k-20k and none above: a rule with t >= 5k is weakly confirmable.
- The CS descriptor is computed on the outer pool, B5 on each child's rows (emulation approximate).
- CPU numbers under load are noisy; exact timing belongs to the exclusive block (task T).
- Patience at small n is mostly identical by construction (best <= 933): the verdict is about where the
  rules differ.

## 11. Amendments (hashes of the scripts, added before the first run)

(empty)
