# The posterior and the Pareto archive of a calibration (issue #450)

<!-- Rendered by validation/scripts/qsp_posterior.py from its report. Do not edit by hand. -->

`mantra qsp posterior` and `mantra qsp pareto` on the binding reaction `L + R <-> C`, KON and KOFF calibrated. The references use the complex's closed form and no MANTRA code; MANTRA solves the reaction as an ODE.

![Ranks, a posterior against its grid, and the front](assets/posterior_and_front.png)

## Checks

| check | holds |
|---|---|
| ranks are uniform under the right prior | yes |
| every replicate is scored (prior width 1) | yes |
| ranks are not uniform under the control | yes |
| every replicate is scored (prior width 0.5) | yes |
| the forward sample is qualified and within 4 Monte Carlo errors of the grid | yes |
| the checkpointed_adjoint sample is qualified and within 4 Monte Carlo errors of the grid | yes |
| the archive is within 0.2% of the front's range of the reference | yes |
| each member's costs are the closed form's to 1e-4 | yes |

## Simulation-based calibration

Each replicate draws its truth from the prior and its records from the truth. The truth's rank among 99 thinned draws is uniform where the posterior is right. The p-value is a chi-square test over 20 bins, and the check is at 0.001 over the three quantities. The control samples under a prior half as wide as the one the truths came from.

| prior width | replicates | scored | qualified | p, ln KON | p, ln KOFF | p, negative log-likelihood |
|---|---|---|---|---|---|---|
| 1 | 1000 | 1000 | 924 | 0.66 | 0.61 | 0.88 |
| 0.5 | 1000 | 1000 | 974 | 3.1e-36 | 2.9e-120 | 3.1e-37 |

Unqualified samples (mostly an R-hat just above 1.01) stay in the ranks: leaving them out would select on the sampler's own verdict.

## One data set against a grid quadrature

| gradient | coordinate | mean | grid | error / MCSE | SD | grid | error / MCSE | R-hat |
|---|---|---|---|---|---|---|---|---|
| `forward` | `log_KON` | -0.4043 | -0.4061 | +0.8 | 0.1337 | 0.1300 | +1.8 | 1.0010 |
| `forward` | `log_KOFF` | -1.5743 | -1.5744 | +0.0 | 0.4048 | 0.3979 | +1.3 | 1.0015 |
| `checkpointed_adjoint` | `log_KON` | -0.4073 | -0.4061 | -0.6 | 0.1303 | 0.1300 | +0.2 | 1.0005 |
| `checkpointed_adjoint` | `log_KOFF` | -1.5776 | -1.5744 | -0.5 | 0.3990 | 0.3979 | +0.2 | 1.0011 |

## Two experiments that disagree

The records of `early` and `late` are the closed form's at different constants, so no point fits both. The reference front minimizes weighted sums of the two costs with scipy over 400 weights.

- 17 members from 42 solves (42 converged, 0 out of budget, 0 infeasible, 0 failed); 0 of 18 subproblems unsolved.
- Largest distance from a member to the reference front: 1.1e-04 of its range.
- The summed cost's optimum is at (18.20, 18.19): `not_dominated`.

The archive is an approximation of the front. It is not a posterior and says nothing of probability.

Run it with `just on-demand qsp-posterior`.

<!-- evidence-tier: full -->
