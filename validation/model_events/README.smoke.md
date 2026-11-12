# Model-triggered events: recovery through decisions read from the trajectory

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just model-events-decision-recovery`; a smoke run never writes it.

<!-- model-events-decision-recovery:start -->
| scenario | seed | parameter | truth | estimate | SE | z | converged | smallest transversality | smallest decisive margin |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| threshold | 326 | K | 0.3 | 0.3004 | 0.01 | +0.04 | yes | 4.31 | - |
| threshold | 326 | LEV | 20 | 18.84 | 0.74 | -1.57 | yes | 4.31 | - |
| threshold | 326 | SIGMA_PROP | 0.1 | 0.09801 | 0.0033 | -0.60 | yes | 4.31 | - |
| guard | 326 | K | 0.05 | 0.04902 | 0.00091 | -1.07 | yes | - | 0.261 |
| guard | 326 | SIGMA_PROP | 0.1 | 0.1023 | 0.0035 | +0.65 | yes | - | 0.261 |

40 subjects per replicate, 1 replicate(s) per scenario. Each estimate lies within 3 standard errors of the truth and every decision at the estimates and modes stays out of its refusal band (1e-06).
<!-- model-events-decision-recovery:end -->

<!-- evidence-tier: smoke -->
