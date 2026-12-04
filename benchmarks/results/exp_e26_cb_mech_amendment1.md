# E26 amendment 1 (2026-12-02, owner): multiclass stage 2 against E24a's verdict

Made before any stage-2 fit of E26. The frozen prereg (`exp_e26_cb_mech_prereg.md`) is unchanged otherwise.

**Why:** the stacking rule rebased E26 only if E24a "enters `main`" before stage 2. E24a's verdict
comes first, but entering `main` needs the LIB gate and a merge, which would take longer. The owner
wants multiclass confirmed against what will be accepted.

**Change:**
- **Binary and regression:** stage 2 runs as frozen (`--kinds clf,reg`). E24a changes only
  multiclass with K ≥ 4, so these types' `BASE` is the same under either verdict.
- **Multiclass:** stage 2 waits for E24a's stage-2 verdict (rules 4-6).
  - **E24a fails:** it runs as frozen.
  - **E24a passes:** it runs on this branch rebased onto `exp/e24a`, with `MITER_EXP_E24=SH_RP`
    set in **both** arms. `BASE` is then `main` + E24a and `C` adds E26's candidate.
- **Summary:** `summarize --stage conf` (Holm over every type tested) runs once, after the
  multiclass part. If stage 1 kept no multiclass candidate, it runs after binary and regression.
- **Time (rule 5):** both arms run on one build per type, so the ratio is unaffected.
