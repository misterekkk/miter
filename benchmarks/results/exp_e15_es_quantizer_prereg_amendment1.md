# E15 pre-registration, amendment 1: the tail condition

Written 2026-11-29 10:54 CET, after the run started (10:40) and before any result was looked at:
17 result files existed and none was read or summarised.

**Change.** In rules 1 and 3, "worst dataset ≤ +5%" is replaced by:

- at most one decided dataset worse than +5%, and
- no decided dataset worse than +10%.

A dataset above +5% is reported with its per-fold errors, so noise and harm can be told apart.

**Why.** With 40 datasets and fold-to-fold noise of several percent on the small ones (credit-g:
about 4% between splits), a single noisy dataset could stop a change that helps nearly everywhere;
the earlier `exp_quantizer_auto` failed on a +0.75% worst-case rule. The new condition still stops a
change that clearly harms one dataset (> +10%) or harms more than one (> +5%).

Everything else in `exp_e15_es_quantizer_prereg.md` is unchanged.
