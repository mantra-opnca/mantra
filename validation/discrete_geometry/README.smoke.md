# Information for discrete, count and event-time data

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just on-demand discrete-geometry`; a smoke run never writes it.

<!-- stamp:start -->
Computed at `c88d69301f`. Each cell: 2 data sets of 200 subjects, half in each arm.
<!-- stamp:end -->

<!-- cells:start -->
| cell | a subject has | in the reference arm | variance of the effect |
|---|---|---|---:|
| `binary_even` | 8 binary records | 50.0% are 1 | 0.5 |
| `count_rare` | 4 count records | mean 0.11 | 0.5 |
| `event_common` | one event time, 24 h of follow-up | 88.8% have the event | 0.5 |
<!-- cells:end -->

<!-- expected:start -->
| cell | conditional, effect at zero | conditional, at the modes | Laplace score outer product | Laplace Hessian |
|---|---:|---:|---:|---:|
| `binary_even` | 2.12 | 2.01 | **1.00** | **1.05** |
| `count_rare` | **1.09** | 1.22 | **1.00** | 1.19 |
| `event_common` | 1.76 | unavailable | **1.00** | **1.03** |
<!-- expected:end -->

<!-- fits:start -->
| cell | Laplace Hessian: qualified | factor | 15-node quadrature Hessian: qualified | factor | expected blocks: qualified | factor |
|---|---:|---:|---:|---:|---:|---:|
| `binary_even` | 2/2 | 1.15 | 2/2 | **1.00** | 2/2 | 1.49 |
| `count_rare` | 1/2 | 1.13 | 2/2 | **1.00** | 1/2 | 2.83 |
| `event_common` | 0/2 | (1.09) | 2/2 | **1.00** | 0/2 | refused |

| fits under | diagnostic that unqualifies the report | data sets |
|---|---|---:|
| Laplace | the trust region found no step the objective could resolve, with the current point evaluat | 3 |
<!-- fits:end -->

<!-- coverage:start -->
| cell | coordinate | Laplace Hessian | quadrature Hessian | expected blocks |
|---|---|---:|---:|---:|
| `binary_even` | arm effect | 100% of 2 | 100% of 2 | 100% of 2 |
|  | log SD of the effect | 50% of 2 | 50% of 2 | 50% of 2 |
| `count_rare` | arm effect | 100% of 1 | 100% of 2 | 100% of 1 |
|  | log SD of the effect | 100% of 1 | 50% of 2 | 100% of 1 |
| `event_common` | arm effect | - | 100% of 2 | - |
|  | log SD of the effect | - | 100% of 2 | - |
<!-- coverage:end -->

<!-- curvature:start -->
| cell | largest standard error | smallest eigenvalue at unit diagonal | scalar curvature of the exact metric (one subject) | of the conditional metric | worst Wald limit, factor off the likelihood |
|---|---:|---:|---:|---:|---:|
| `binary_even` | 0.15 | 0.30 | -1.75 | 5e-13 | 1.21 |
| `count_rare` | 0.23 | 0.20 | -6.10 | 4e-04 | 1.53 |
| `event_common` | 0.19 | 0.28 | -3.40 | 2e-05 | 1.50 |
<!-- curvature:end -->

<!-- controls:start -->
| control | found | limit |
|---|---:|---:|
| conditional information against the reference's law with the effect at zero, relative | 9e-14 | 1e-06 |
| Monte Carlo score information against its exact expectation, standard errors | 2.4 | 5 |
| quadrature Hessian against the exact one, median factor less one | 1e-06 | 2e-02 |
<!-- controls:end -->

<!-- evidence-tier: smoke -->
