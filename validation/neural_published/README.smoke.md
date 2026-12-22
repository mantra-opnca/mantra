<!-- evidence-tier: smoke -->
# Published neural ODE benchmark: smoke slice (issue #448)

> **Smoke slice.** Equation checks, short fits and a rehearsal of the scoring. It holds no result of the study: split 0's held-out subjects were neither fitted nor scored, and the fits are short. The plan is [`predeclared.json`](predeclared.json), a draft until it is reviewed; see [`README.md`](README.md).

Computed at `7ca2e08641` in 14.5 minutes.

## The equations

Largest difference in concentration (mg/L) over eight times and five starts.

| Check | Passed | Largest difference | Tolerance |
|---|---:|---:|---:|
| reference: adaptive solve against the exact ReLU solution | 5 of 5 | 1.53e-10 | 1e-09 |
| MANTRA, scalar relu, against the exact ReLU solution | 5 of 5 | 5.02e-07 | 1e-05 |
| MANTRA, scalar softplus, against the reference at the same scale | 5 of 5 | 3.11e-06 | 1e-05 |
| MANTRA, scalar form with effects at zero, against the same without | 5 of 5 | 0 | 1e-05 |
| MANTRA, four declared networks, against the scalar form | 4 of 5 | 6.31e-12 | 1e-05 |
| nlmixr2 (rxode2), ReLU, against the exact ReLU solution | 5 of 5 | 3.48e-08 | 1e-06 |
| MANTRA, two-compartment model, against a matrix exponential | 1 of 1 | 1.42e-14 | 1e-08 |

Failed solves, kept in the counts above:

- start 2, MANTRA, four declared networks, against the scalar form: `Error: ode solver failure (MinimumStepSizeReached): generic_ode solve failed: ODE solver error: Step size is too small at time = 1.1752006704132678`

Each wrong equation below must be told apart from the right one.

| Deliberate error | Detected | Smallest difference (mg/L) |
|---|---:|---:|
| elimination network's sign reversed | 5 of 5 | 2.5 |
| dose factor missing from the central balance (the R script's comment) | 5 of 5 | 0.044 |
| absorption network reads the central state (the NONMEM file) | 5 of 5 | 1.51 |
| dose counted twice | 5 of 5 | 0.77 |

![Smoothing error and active units](assets/smoothing_and_start-smoke.png)

## Short fits

Training subjects of split 0: 1, 3, 5, 6, 7, 8, 9, 10.

| Fit | Outcome | Iterations | Seconds |
|---|---:|---:|---:|
| Two-compartment model (MANTRA) | converged | 50 | 1 |
| Neural, no random effects (MANTRA) | not converged | 300 | 217 |
| Neural, 8 random effects (MANTRA) | not converged | 5 | 147 |
| Neural, 62 random effects (MANTRA) | not converged | 61 | 256 |
| Neural, 62 random effects (nlmixr2) | completed schedule |  | 29 |

![Typical curves](assets/typical_curves-smoke.png)

The objectives are not shown side by side: a pooled likelihood, a Laplace approximation and a SAEM run are different quantities. nlmixr2 stands in for Monolix and is a different tool.

## Cost of random effects

| Random effects | Outcome | Seconds |
|---|---:|---:|
| 2 | evaluated | 0.3 |
| 8 | evaluated | 0.5 |
| 16 | evaluated | 1.1 |
| 31 | evaluated | 20.7 |
| 62 | evaluated | 49.9 |

![Cost](assets/variability_cost-smoke.png)

## Scoring rehearsal

Two simulated subjects, so the numbers say only that the scoring runs.

| Fit | Mode searches | Not converged | Forecast blind to later records |
|---|---:|---:|---:|
| Neural, 8 random effects (MANTRA) | 8 | 0 | yes |
| Neural, 62 random effects (MANTRA) | 8 | 0 | yes |
| Two-compartment model (MANTRA) | 8 | 0 | yes |
| Neural, 62 random effects (nlmixr2) | 8 | 0 | yes |

## The EB-VAE's own code: pilot

The authors' program at `b4cad610bc`, unmodified, 2 of 100 splits, 0 failed. Two splits say nothing about the article's result.

| Metric | Authors' program | Recomputed here |
|---|---:|---:|
| Median absolute error (mg/L) | 0.8669 | 0.8669 |
| Mean squared error | 1.0058 | 1.0058 |
| R squared | 0.7214 | 0.7214 |
| Mean squared error, trimmed 5% | 0.8528 | 0.8528 |
| R squared, trimmed 5% | 0.7622 | 0.7622 |

Median seconds per epoch: 1.37, 1.38. The paper tag's clinical script (`b960138458`), its training loops capped at 2 epochs, ends in `ValueError: not enough values to unpack (expected 14, got 13)` (lib/utils/utils_post_processing.py, line 69, in compute_test_metrics) before it writes a metric.
