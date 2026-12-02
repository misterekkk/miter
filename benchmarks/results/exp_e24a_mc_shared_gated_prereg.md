# E24a pre-registration: shared multiclass structure, gated by the number of classes

Written and frozen on 2026-12-02, before any E24a run on either stage's arms; the owner approved
it. The only runs so far are smoke tests on seen datasets: fold 0 of vehicle (OpenML),
wine_recognition (PMLB) and Iris (UCI) through the stage-1 runner, and a compile and task-name
check of the stage-2 script.

**Code (branch `exp/e24a`):**
- the implementation is 9fb5776 (switch `MITER_EXP_E24`);
- stage 1: `benchmarks/bench_exp_e24a.py`, `benchmarks/e24a_sources.py`,
  `benchmarks/select_e24a_set.py`, `benchmarks/e24a_set.json`;
- stage 2: `benchmarks/tabarena/run_e24a_stage2.py`.

## 1. The change

**Arm `G4`:** multiclass models with K ≥ 4 classes use E24's `SH_RP` (one shared symmetric structure
per round, splits chosen on E12's one-dimensional random sketch of the K gradients). Models with
K = 3 keep today's per-class trees.

- **Switch:** `MITER_EXP_E24=SH_RP`, with the K gate applied in the runner. No new library code.
  `LIB` puts the gate in the library.
- **Scope:**
  - only multiclass symmetric models with K ≥ 4 change;
  - K = 3, binary, regression and leaf-wise models are bit-identical to `BASE`.
- **Correctness checks:** E24's apply unchanged.
  - Switch unset: 62/62 reference hashes are equal to `main`.
  - Switch set: results are identical at 1 and 4 threads.

## 2. Development evidence (does not count)

**Choice of k₀ on 41 seen datasets with existing `SH_RP` results** (`scratchpad/e24c/k0_pick.txt`):
- E12's 24 datasets: E24 dev, 1 seed.
- E24 conf's 17: 3 seeds.
- Near zero: both log-losses below 0.05. That leaves 8 datasets out and 33 in.

**`SH_RP` vs `BASE` by K:**

| K | datasets | median | better | worst |
|---|---:|---:|---:|---:|
| 3 | 7 | −0.21% | 4/7 | +6.50% (penguins) |
| 4–5 | 10 | −0.53% | 8/10 | +1.95% |
| 6–7 | 6 | −0.76% | 6/6 | −0.04% |
| 8–9 | 2 | −22.3% | 2/2 | −21.9% |
| ≥ 10 | 8 | −9.10% | 7/8 | +4.96% (letter) |

**Pick rule:** for k₀ in {4, 6, 8, 10}, k₀ is eligible if three conditions hold on the datasets with
K ≥ k₀: median < −0.5%, at least 70% better, worst ≤ +5%. The smallest eligible k₀ is picked.

| k₀ | datasets | median | better | worst | one-sided p | time |
|---|---:|---:|---:|---:|---:|---:|
| **4 (picked)** | 26 | −1.18% | 23/26 | +4.96% | < 0.0001 | 0.37× |
| 6 | 16 | −2.97% | 15/16 | +4.96% | 0.0005 | 0.36× |
| 8 | 10 | −16.6% | 9/10 | +4.96% | 0.0068 | 0.33× |
| 10 | 8 | −9.10% | 7/8 | +4.96% | 0.027 | 0.31× |

**Honest limits of this evidence:**
- The rule and the candidate grid were written after the per-dataset results of both E24 runs
  had been seen. The pick is not blind. That is why stage 2 below is a fresh confirmation.
- 17 of the 41 datasets come from E24 conf, a test that failed. They are reused here as
  development data only.
- The E12 rows have 1 seed, the E24 conf rows 3.
- All four k₀ were eligible. The choice of 4 comes from "smallest eligible", which covers the most
  datasets.

**Why E24 failed and E24a might not:** K = 3 holds the worst result (penguins) and has the weakest
median. E24 also lost power to near-zero datasets and had too few high-K datasets.

## 3. Arms

- `BASE`;
- `G4` (the only candidate);
- **reference, not decided on (this is E24b):** `SH_RP` on the K = 3 datasets of the set. It is
  reported to show whether K = 3 should stay on per-class trees.

## 4. Sets

### Stage 1: fresh datasets

**Selection:** `benchmarks/select_e24a_set.py` (branch `exp/e24a`; rules in its docstring), output
`e24a_set.json`.
- **Sources:** OpenML, PMLB and UCI.
- **Seen exclusions:** by name, family and **data fingerprint**. A dataset counts as seen if it
  matches a seen one on classes within 1, rows within max(2, 2%) and features within 2.
  - The fingerprint caught aliases that names miss: glass under three names, iris copies,
    pendigits, and HCV_data, which is BeyondArena's hepatitis_c_prediction with one class merged.
- **Pool:** 99 candidates, 79 rejected. Reasons: binary 20, UCI without a target column 13, fewer
  than 2 numeric features 10, a class with 1-2 rows 13, fingerprint 8.
- **The pool is exhausted.** Fresh OpenML has one multiclass K >= 4 family without a task beyond
  this.

| dataset | source | rows (after cap) | K | stratum |
|---|---|---:|---:|---|
| movement_libras | PMLB | 360 | 15 | very small |
| robot-failures-lp5 | OpenML | 164 | 5 | very small |
| Smartphone-Based_Recognition_of_Human_Activities | OpenML | 180 | 6 | very small |
| grub-damage | OpenML | 155 | 4 | very small |
| Land Mines | UCI | 338 | 5 | very small |
| Hepatitis C Virus (HCV) for Egyptian patients | UCI | 1385 | 4 | mid |
| RT-IoT2022 | UCI | 25,000 | 12 | large |
| nursery | PMLB | 12,958 | 4 | large |
| Room Occupancy Estimation | UCI | 10,129 | 4 | large |
| Wikipedia_Talk_Labels | OpenML | 25,000 | 15 | large |
| Dry Bean | UCI | 13,611 | 7 | large |

**Shortfall against the quotas** (reported, not filled by hand):

| quota | filled |
|---|---|
| K 4-5 | 6/8 |
| K 6-9 | 2/8 |
| K >= 10 | 3/6 |
| very small | 5/6 |
| small | 0/6 |
| mid | 1/6 |
| large | 5/6 |

**K = 3 reference (E24b), 6 datasets:** MyIris, Waveform (Version 1), Wholesale customers,
ann_thyroid, new_thyroid, hayes-roth.

**Owner's decision (2026-12-02):** run with the 11 datasets, and add stage 2 to cover what is
thin here (K 6-9, small and mid sizes).

### Stage 2: BeyondArena and TabArena multiclass tasks with K >= 4

**BeyondArena Lite (13 tasks; split 0, the same pipeline as the cached miter default):**
- hepatitis_c_prediction (K 4)
- lung_cancer (4)
- ghanas_indigenous_intel (4)
- ecoli_proteins (5)
- eryhemato_squamous_disease (6)
- forensic_glass_identification (6)
- mic (8)
- mice_protein_trisomy_discriminant (8)
- otto_group_product_classification_challenge (9)
- biogeographical_ancestry_prediction (10)
- ljubljana_primary_tumor (11)
- asp_potassco_classification (11)
- micro_mass (20)

**TabArena lite (2 tasks):** anneal (K 5) and MIC (K 8). MIC is also in BeyondArena; it counts in
both because the protocols differ.

**Stage 2 protocol:**
- `run_e24a_stage2.py` runs **both arms fresh, on the same build**: `BASE` (switch unset, `main`
  bit for bit) and `G4` (`MITER_EXP_E24=SH_RP`).
  - The cached miter rows were computed on an older build. Comparing against them would mix code
    changes into the result.
- Only K ≥ 4 tasks run, so the K gate holds by task choice.
- Benchmark protocols are unchanged: TabArena preprocessing, 8-fold bagging, split 0 (BeyondArena
  Lite), TabArena lite fold 0.
- Errors are each benchmark's own metric_error.
- **Elo (rule 5):** BeyondArena's all-methods leaderboard, computed twice. Each time it uses the
  cached miter default on the other 102 tasks and the arm's rows on these 13.

**Status of stage 2:**
- Seen data: these tasks motivated E24.
- They did not take part in choosing k0, which used E12 and E24's 41 datasets.
- Stage 2 is a second confirmation on large, well-run benchmarks. It is not fresh.

## 5. Power check

1. **Datasets that change:** stage 1, all 11; stage 2, 13 BeyondArena tasks plus 2 TabArena tasks.
2. **Smallest achievable p:** stage 1, 1/2^11 ≈ 0.0005. This is a single test, threshold 0.05.
3. **Expected effect vs noise:**
   - Development median −1.18% (K ≥ 4), with 23/26 better.
   - The per-dataset standard error was about 2% with 5 folds and 1 seed; 3 seeds lower it.
   - With 11 datasets and a true win rate near 85% (development 23/26), p < 0.05 is likely. With
     a win rate near 65% it would fail.
   - Stage 2 adds 13 to 15 large-benchmark tasks.
4. **Worst-dataset bound:** worst ≤ +5%, and at most 2 datasets above +3%. Development worst was
   +4.96% (letter, K = 26).
5. **Near zero:** both log-losses below 0.05.
   - This cut-off removed 8 of 41 development datasets, including large gains (texture,
     pendigits) and the worst loss (authorship).
   - Likely near zero: RT-IoT2022, Room Occupancy, Dry Bean and nursery are easy; 2-4 expected.
   - If fewer than 8 stage-1 datasets remain, stage 1 is reported but does not decide. Stage 2
     then decides alone, and the summary says so.

## 6. Protocol

- As E24 conf: 5 folds, early stopping 50 on the validation split, 1 thread, at most 25,000 rows,
  **3 seeds** per fold, each fit in its own process with the switch checked on entry.
- Time is measured on a quiet machine.

## 7. Decision rule

`G4` passes if both stages pass.

**Stage 1 (fresh, K ≥ 4, not near zero):**
0. every dataset is complete in both arms;
1. at least 8 datasets; median relative log-loss < 0; one-sided Wilcoxon p < 0.05;
2. worst ≤ +5%, and at most 2 datasets above +3%;
3. total time ≤ 1.10× `BASE`.

**Stage 2 (benchmark pipelines; `G4` vs `BASE`, both run fresh; each benchmark's metric_error):**
4. BeyondArena's 13 tasks: median relative error < 0, and at least 8 of 13 better;
5. BeyondArena all-methods Elo of miter with `G4` rows not below that with `BASE` rows (other
   tasks: the cached default in both);
6. TabArena's anneal and MIC: neither worse by more than +3%.
   - The other TabArena tasks cannot change under the K gate. That is checked in `LIB`, which
     puts the gate in the library and must leave binary, regression and K = 3 bit-identical.

Medians are reported per K band (4–5, 6–9, ≥ 10) and per size stratum. They are not part of the
rule. E24b (K = 3, `SH_RP`) is reported separately.

## 8. Gate after a pass

**`LIB`:** the gate is in the library (shared `SH_RP` for multiclass symmetric with K ≥ 4) and
reproduces `G4` bit for bit on stage 1. Stage 2 is already the benchmark gate.

## 9. Outcomes

- **Pass:** gates, then a library PR.
- **Fail:** the analysis per K band decides whether a higher k₀ is worth a separate test. The
  switch is not merged.
- E25's multiclass part waits for this decision.

## 10. Estimated time

**Stage 1:** 11 + 6 datasets × 5 folds × 2 arms × 3 seeds. About 1 h on 4 shards; the five large
datasets dominate.

**Stage 2:**
- BeyondArena: 13 tasks × 2 arms. lung_cancer (12,600 features) and micro_mass take hours, as
  they did in the full BeyondArena run. Plan for a night, after stage 1.
- TabArena: 2 tasks × 2 arms, about 1 h.
- Stage 2 needs a venv like `venv_ba` with the exp/e24a build of miter. It is built before the
  run; no protected venv is touched.
