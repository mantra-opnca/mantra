# Covariate screening by a score test at a fitted null (issue #85)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just covariate-score-screening`; a smoke run never writes it.

<!-- denominators:start -->
| scenario | subjects | samples | effect on CL (log scale) | null fits converged | evaluated | unqualified | refused | evaluation failed | confirm fits not converged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `null` | 60 | 7 | none | 3/3 | 27 | 0 | 6 | 0 | 0 |
| `power_050` | 60 | 7 | wt_power 0.5 | 3/3 | 27 | 0 | 6 | 0 | 0 |
| `step` | 60 | 7 | wt_step 0.4 | 3/3 | 27 | 0 | 6 | 0 | 0 |
<!-- denominators:end -->

<!-- rejection:start -->
| scenario | candidates | score, observed | score, robust | score, Laplace expected | score, FO full | score, FO block-diagonal | LRT (fitted) |
|---|---|---:|---:|---:|---:|---:|---:|
| `null` | unassociated | 0.074 ± 0.050 (n=27) | 0.074 ± 0.050 (n=27) | 0.111 ± 0.060 (n=27) | 0.000 ± 0.000 (n=27) | 0.037 ± 0.036 (n=27) | 0.074 ± 0.050 (n=27) |
| `power_050` | true effect | 1.000 ± 0.000 (n=9) | 1.000 ± 0.000 (n=9) | 1.000 ± 0.000 (n=9) | 0.000 ± 0.000 (n=9) | 1.000 ± 0.000 (n=9) | 1.000 ± 0.000 (n=9) |
| `power_050` | correlated decoy | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) |
| `power_050` | unassociated | 0.133 ± 0.088 (n=15) | 0.067 ± 0.064 (n=15) | 0.067 ± 0.064 (n=15) | 0.000 ± 0.000 (n=15) | 0.067 ± 0.064 (n=15) | 0.067 ± 0.064 (n=15) |
| `step` | true effect | 0.778 ± 0.139 (n=9) | 0.778 ± 0.139 (n=9) | 0.778 ± 0.139 (n=9) | 0.222 ± 0.139 (n=9) | 0.778 ± 0.139 (n=9) | 0.778 ± 0.139 (n=9) |
| `step` | correlated decoy | 0.667 ± 0.272 (n=3) | 0.667 ± 0.272 (n=3) | 0.667 ± 0.272 (n=3) | 0.000 ± 0.000 (n=3) | 0.667 ± 0.272 (n=3) | 0.667 ± 0.272 (n=3) |
| `step` | unassociated | 0.333 ± 0.122 (n=15) | 0.267 ± 0.114 (n=15) | 0.133 ± 0.088 (n=15) | 0.067 ± 0.064 (n=15) | 0.133 ± 0.088 (n=15) | 0.133 ± 0.088 (n=15) |
<!-- rejection:end -->

<!-- agreement:start -->
| scenario | score statistic | both reject | score only | LRT only | neither |
|---|---|---:|---:|---:|---:|
| `null` | score, observed | 2 | 0 | 0 | 25 |
| `null` | score, robust | 1 | 1 | 1 | 24 |
| `null` | score, Laplace expected | 1 | 2 | 1 | 23 |
| `null` | score, FO full | 0 | 0 | 2 | 25 |
| `null` | score, FO block-diagonal | 1 | 0 | 1 | 25 |
| `power_050` | score, observed | 13 | 1 | 0 | 13 |
| `power_050` | score, robust | 13 | 0 | 0 | 14 |
| `power_050` | score, Laplace expected | 13 | 0 | 0 | 14 |
| `power_050` | score, FO full | 0 | 0 | 13 | 14 |
| `power_050` | score, FO block-diagonal | 13 | 0 | 0 | 14 |
| `step` | score, observed | 11 | 3 | 0 | 13 |
| `step` | score, robust | 11 | 2 | 0 | 14 |
| `step` | score, Laplace expected | 11 | 0 | 0 | 16 |
| `step` | score, FO full | 3 | 0 | 8 | 16 |
| `step` | score, FO block-diagonal | 11 | 0 | 0 | 16 |
<!-- agreement:end -->

<!-- ratio:start -->
| scenario | score, observed | score, robust | score, Laplace expected | score, FO full | score, FO block-diagonal |
|---|---:|---:|---:|---:|---:|
| `power_050` | 1.24 (n=9) | 0.93 (n=9) | 1.02 (n=9) | 0.20 (n=9) | 0.92 (n=9) |
| `step` | 1.43 (n=9) | 0.97 (n=9) | 0.96 (n=9) | 0.20 (n=9) | 0.82 (n=9) |
<!-- ratio:end -->

<!-- attribution:start -->
| scenario | spline residual rejects linear-log | AIC picks the spline | lowest AIC |
|---|---:|---:|---:|
| `null` | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | `CL_i~WT:fp(0.5)` 3 |
| `power_050` | 0.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | `CL_i~WT:linear-log` 3 |
| `step` | 0.667 ± 0.272 (n=3) | 0.333 ± 0.272 (n=3) | `CL_i~WT:fp(0.5)` 1, `CL_i~WT:linear-log` 1, `CL_i~WT:rcs3-log` 1 |
<!-- attribution:end -->

<!-- figures:start -->
![Rejection rates](assets/rejection-smoke.png)

![Score statistic against 2 dNLL](assets/score_vs_lrt-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
