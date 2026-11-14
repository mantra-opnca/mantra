# Model-triggered events: every objective and optimizer

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just model-events-objectives`; a smoke run never writes it.

<!-- model-events-objectives:start -->
| seed | optimizer or objective | judged against | converged | K | TRES |  |
|---:|---|---|---|---:|---:|---|
| 194 | rtr | the reference | yes | 0.3023 | 6.063 | - |
| 194 | bfgs | rtr's optimum | yes | 0.3023 | 6.063 | objective +1.18e-05 from rtr's |
| 194 | lbfgs | rtr's optimum | yes | 0.3023 | 6.063 | objective +1.18e-05 from rtr's |
| 194 | rbfgs | rtr's optimum | yes | 0.3023 | 6.063 | objective +1.48e-05 from rtr's |
| 194 | joint-simultaneous | rtr's optimum | yes | 0.3023 | 6.063 | objective +2.23e-04 from rtr's |
| 194 | joint-simultaneous (non-centered) | rtr's optimum | yes | 0.3023 | 6.063 | objective +2.23e-04 from rtr's |
| 194 | saddle audit | rtr's optimum | yes | 0.3023 | 6.063 | objective +0.00e+00 from rtr's |
| 194 | saddle escape | rtr's optimum | yes | 0.3023 | 6.063 | objective +0.00e+00 from rtr's |
| 194 | multistart | rtr's optimum | yes | 0.3023 | 6.063 | objective -2.57e-09 from rtr's |
| 194 | natural-gradient | its budget (known) | no | 0.2609 | 6.067 | objective +3.98e+00 from rtr's |
| 194 | fisher | its budget (known) | no | 0.2608 | 6.067 | objective +3.99e+00 from rtr's |
| 194 | euclidean | its budget (known) | no | 0.3023 | 6.063 | objective +1.71e-04 from rtr's |
| 194 | AGQ, 3 nodes | the truth | yes | 0.3023 | 6.063 | z K +0.15, z TRES +0.73 |
| 194 | expected curvature | the truth | yes | 0.3026 | 6.073 | z K +0.17, z TRES +0.84 |
| 194 | MAP under a prior on K | the truth | yes | 0.3022 | 6.063 | z K +0.15, z TRES +0.73 |
| 194 | iterative two-stage | the truth | no | 0.3027 | 6.074 | z K +0.18, z TRES +0.85 |
| 194 | gage | the start | no | 0.2975 | 5.916 | objective 44.35 below the start's |
| 194 | cma-es | the start | no | 0.3016 | 6.021 | objective 44.67 below the start's |
| 194 | first-order | its own law | yes | 0.2246 | 4.244 | - |
| 194 | conditional first-order | its own law | yes | 0.2308 | 6.018 | - |
| 194 | prior-moment, 3 nodes (additive twin) | its own law | yes | 0.3076 | 6.045 | - |
| 194 | fit-pipeline (first-order, then Laplace) | rtr's optimum | yes | 0.3023 | 6.063 | objective -4.44e-09 from rtr's |

Truth `K` 0.3, `TRES` 6. The first-order law's value at the start agrees with the NumPy computation to 4.8e-09 relative (bound 1e-06): its estimates are that law's. Decision gate 6 on the grazing population: the conditional first-order fit names 9 subject(s) whose decisions differ between the mode and eta = 0; the first-order result states "made at eta = 0 for every subject: the first-order law's own".
<!-- model-events-objectives:end -->

<!-- evidence-tier: smoke -->
