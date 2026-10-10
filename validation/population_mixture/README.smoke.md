# Population mixture / N-cohort models (issue #175)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just validation-population-mixture-full`; a smoke run never writes it.

<!-- evidence:start -->
| Fit | Lower class-typical CL | Higher class-typical CL | Separation |
|---|---|---|---|
| Truth | 2.00 | 8.00 | 6.00 |
| Rtr (from exact shared midpoint) | 2.007 | 8.051 | 6.044 |
| Lbfgs (from a slightly perturbed start) | 2.026 | 8.001 | 5.975 |
| Naive single-class control | 4.015 (shared) | — | none: one clearance, at the classes' geometric mean (4.00) |

`MixtureWeights::Fit` recovers `w_slow = 0.300` from a misspecified 0.5 starting guess, against a true split of 0.3/0.7.

![Two-class recovery](assets/population-mixture-recovery-smoke.png)

| Fit | Converged | Ended on | Iterations | Rejected steps | Objective | Final gradient norm | Smallest Omega eigenvalue |
|---|---|---|---:|---:|---:|---:|---:|
| Rtr, two-class | no | trust region collapsed | 60 of 60 | 36 | -53.410 | 3.6e+00 | 2.3e-13 |
| Lbfgs, two-class | no | iteration budget | 60 of 60 | 0 | -60.721 | 7.9e+00 | 1.8e-04 |
| Rtr, fitted weights | no | iteration budget | 60 of 60 | 37 | -73.286 | 3.3e+00 | 5.6e-13 |
| Rtr, naive single-class control | yes | objective plateau | 36 of 60 | 13 | -44.538 | 5.7e-04 | 8.1e-11 |

Declared in the script before the run, for the control: it converges on the default `Rtr`; its `CL` is within `0.1` of the classes' geometric mean `4.00` (its start, `5.0`, is not); its `ETA_CL` variance is within `10%` of `(ln 2)^2 = 0.480`; the two-class `Rtr` fit's objective is more than `1` below the control's; and the control's result reports its nearly singular Omega.

Result: **passed** (control `CL = 4.015`, `ETA_CL` variance `0.479`, objective `-44.538` against the two-class fit's `-53.410`).

| Commit | Date | Commits after the first | Control CL | Converged | Iterations | Objective |
|---|---|---:|---:|---|---:|---:|
| `8b1c5b56` | 2026-09-27 | 0 | 4.0149 | yes | 36 | -44.5380 |
| `721ab3c0` | 2026-09-28 | 30 | 4.0149 | yes | 36 | -44.5380 |
| `047f5f33` | 2026-09-28 | 31 | 4.0149 | yes | 36 | -44.5380 |
| `c9347b6d` | 2026-09-28 | 32 | 4.8726 | no | 60 | -44.1581 |
| `3e1dfba6` | 2026-09-30 | 92 | 4.8726 | no | 60 | -44.1581 |
| `d9cbc059` | 2026-10-02 | 151 | 4.8726 | no | 60 | -44.1581 |
| `0c2b2889` | 2026-10-04 | 211 | 4.8726 | no | 60 | -44.1581 |
| `fa41d90a` | 2026-10-06 | 270 | 4.8726 | no | 60 | -44.1581 |
| `a38277e3` | 2026-10-09 | 329 | 4.8726 | no | 60 | -44.1581 |
| `8efc5e5f` | 2026-10-09 | 331 | 4.8726 | no | 60 | -44.1581 |
| `3ac4ed67` | 2026-10-10 | 332 | 4.4660 | no | 60 | -44.4210 |
| `a6e91b6c` | 2026-10-10 | 337 | 4.4660 | no | 60 | -44.4210 |
| working tree | | | 4.0149 | yes | 36 | -44.5380 |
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
