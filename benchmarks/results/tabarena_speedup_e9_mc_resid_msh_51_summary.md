# TabArena lite, 51 tasks: E9_MC_RESID_MSH {'multiclass_residual_hessian': True, 'enforce_min_hessian': True} vs MITER_SPEEDUP_E9_DEF

- tasks: 8; wins 2, ties 0, losses 6
- relative error: median +0.162%, mean -0.489%, worst +0.81%
- one-sided Wilcoxon (variant worse): p = 0.3711
- train time (8-fold bag, this machine): total 0.83x, median per task 0.90x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| splice | 0.091402 | 0.092141 | +0.81% | 0.64x |
| website_phishing | 0.22582 | 0.22755 | +0.77% | 1.22x |
| SDSS17 | 0.077849 | 0.07803 | +0.23% | 0.85x |
| MIC | 0.4987 | 0.49968 | +0.20% | 0.95x |
| students_dropout_and_academic_success | 0.55455 | 0.55525 | +0.13% | 0.77x |
| hiva_agnostic | 0.17392 | 0.17394 | +0.01% | 1.00x |
| maternal_health_risk | 0.43515 | 0.42984 | -1.22% | 1.03x |
| anneal | 0.058522 | 0.055692 | -4.83% | 0.68x |
