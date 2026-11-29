# TabArena lite, 51 tasks: E9_MC_RESID {'multiclass_residual_hessian': True} vs MITER_SPEEDUP_E9_DEF

- tasks: 8; wins 2, ties 0, losses 6
- relative error: median +0.108%, mean -0.017%, worst +1.89%
- one-sided Wilcoxon (variant worse): p = 0.3203
- train time (8-fold bag, this machine): total 0.88x, median per task 0.94x

| task | default err | variant err | rel | time ratio |
|---|---:|---:|---:|---:|
| splice | 0.091402 | 0.093129 | +1.89% | 0.66x |
| website_phishing | 0.22582 | 0.22749 | +0.74% | 1.27x |
| MIC | 0.4987 | 0.49965 | +0.19% | 0.69x |
| students_dropout_and_academic_success | 0.55455 | 0.55525 | +0.13% | 0.69x |
| SDSS17 | 0.077849 | 0.077918 | +0.09% | 0.91x |
| hiva_agnostic | 0.17392 | 0.17394 | +0.01% | 0.96x |
| maternal_health_risk | 0.43515 | 0.43087 | -0.98% | 1.16x |
| anneal | 0.058522 | 0.057229 | -2.21% | 1.10x |
