# Population mixture / N-cohort models (issue #175)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just validation-population-mixture-full`; a smoke run never writes it.

<!-- evidence:start -->
| Fit | Lower class-typical CL | Higher class-typical CL | Separation |
|---|---|---|---|
| Truth | 2.00 | 8.00 | 6.00 |
| Rtr (from exact shared midpoint) | 2.007 | 8.051 | 6.044 |
| Lbfgs (from a slightly perturbed start) | 2.026 | 8.001 | 5.975 |
| Naive single-class control | 4.466 (shared) | — | stays near the population average, not either class |

`MixtureWeights::Fit` recovers `w_slow = 0.300` from a misspecified 0.5 starting guess, against a true split of 0.3/0.7.

![Two-class recovery](assets/population-mixture-recovery-smoke.png)
<!-- evidence:end -->

<!-- study1-evidence:start -->
Truth: `CL = 0.3`, `V = 3.0`, `omega_CL = 0.2`, `omega_V = 0.3`, `CV = 0.1`. `smoke` mode, 2 replicate seed(s): `[1, 2]`.

| Config | Design | CL %diff | V %diff | omega_CL %diff | omega_V %diff | CV %diff | Converged |
|---|---|---|---|---|---|---|---|
| 1-cohort (naive pooled) | dense | +4.3% | -1.0% | -100.0% | -100.0% | +247.9% | 2/2 |
| 2x2-cohort | dense | +73.7% | -3.3% | +216.1% | +115.9% | +188.5% | 2/2 |
| 3x3-cohort | dense | +56.8% | -22.1% | +86.3% | +39.1% | +140.8% | 2/2 |
| Continuous-Omega (Rtr) | dense | +3.8% | -5.1% | +71.1% | +29.3% | +10.0% | 2/2 |
| 1-cohort (naive pooled) | mixed | -1.2% | +1.1% | -100.0% | -100.0% | +216.7% | 2/2 |
| 2x2-cohort | mixed | +72.8% | -2.2% | +223.9% | -42.4% | +119.4% | 2/2 |
| 3x3-cohort | mixed | +60.5% | -7.3% | +130.9% | -25.8% | +98.5% | 2/2 |
| Continuous-Omega (Rtr) | mixed | +48.0% | -3.6% | +127.0% | +1.2% | +19.9% | 1/2 |

On the mixed design, the qualitative finding the paper reports — continuous-Omega estimation struggling under sparser data while cohort discretization stays robust — reproduces here: the continuous-Omega reference converges only 1/2 replicates, against every cohort configuration converging on all replicates on the same data.

![Study I recovery](assets/population-mixture-study1-smoke.png)
<!-- study1-evidence:end -->

<!-- evidence-tier: smoke -->
