# Parameter relations (issue #98)

<!-- evidence-tier: smoke -->

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just parameter-relations`; a smoke run never writes it.


## Question

Does a declared parameter relation (`same`, `factor`, `lt`/`le`/`gt`/`ge`; `docs/model-ir.md` "Parameter relations") fit what it declares, and report its dependents honestly? Each scenario fits the same simulated replicates under the relation and under the untied model that is its naive control, every fit `mantra fit` with the default `Rtr` and its default uncertainty. The data are simulated by NumPy from the closed-form one-compartment oral model (`validation/scripts/parameter_relations_evidence.py`); no MANTRA code computes a datum. The exactness of the lowering and the folds (objective, gradient and Hessian against the model written by hand or against differences of the objective) is held by `crates/mantra-information/tests/parameter_relations.rs`; this page is what the relations do to a fit.

Replicates per arm: **2**. Revision: `e29d75ffa1416e55a09bb340bd7c750e38028165` (working tree dirty).

![Ka estimates, likelihood ratios and coverage](assets/parameter_relations-smoke.png)

## Thetas: an ordering (`flipflop`)

`Ka gt KEL` with `CL = KEL V`, 60 subjects sampled at 1, 3, 6, 12 and 24 h (truth `KEL = 0.15`, `Ka = 0.5`). The ratio form writes `Ka = KEL (1 + D)`, the difference form `Ka = KEL + D`; both start inside the relation. Minute arms report rates per hour here (times 60).

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gt`, difference, hours | `Ka` | 0.5 | 2/2 | 23.5 | 0.5006 | +0.1% | 0.0274 | 2/2 |
| `gt`, difference, hours | `KEL` | 0.15 | 2/2 | 23.5 | 0.144 | -4.0% | 0.00611 | 2/2 |
| `gt`, difference, minutes | `Ka` | 0.5 | 2/2 | 23.5 | 0.5006 | +0.1% | 0.0274 | 2/2 |
| `gt`, difference, minutes | `KEL` | 0.15 | 2/2 | 23.5 | 0.144 | -4.0% | 0.00611 | 2/2 |
| `gt`, ratio, hours | `Ka` | 0.5 | 2/2 | 23.5 | 0.5006 | +0.1% | 0.0274 | 2/2 |
| `gt`, ratio, hours | `KEL` | 0.15 | 2/2 | 23.5 | 0.144 | -4.0% | 0.00611 | 2/2 |
| `gt`, ratio, minutes | `Ka` | 0.5 | 2/2 | 23.5 | 0.5006 | +0.1% | 0.0274 | 2/2 |
| `gt`, ratio, minutes | `KEL` | 0.15 | 2/2 | 23.5 | 0.144 | -4.0% | 0.00611 | 2/2 |
| untied, hours | `Ka` | 0.5 | 2/2 | 19 | 0.5006 | +0.1% | 0.0274 | 2/2 |
| untied, hours | `KEL` | 0.15 | 2/2 | 19 | 0.144 | -4.0% | 0.00611 | 2/2 |
| untied, minutes | `Ka` | 0.5 | 2/2 | 19 | 0.5006 | +0.1% | 0.0274 | 2/2 |
| untied, minutes | `KEL` | 0.15 | 2/2 | 19 | 0.144 | -4.0% | 0.00611 | 2/2 |

How often a converged fit lands on the flip-flop side (`Ka < KEL`):

| Arm | `Ka < KEL` |
|---|---:|
| `gt`, difference, hours | 0/2 |
| `gt`, difference, minutes | 0/2 |
| `gt`, ratio, hours | 0/2 |
| `gt`, ratio, minutes | 0/2 |
| untied, hours | 0/2 |
| untied, minutes | 0/2 |

The ratio-or-difference gate: the same replicates in hours and in minutes (every rate divided by 60). A form whose fit depended on the unit would take a different path in the two:

| Form | Same iteration count in h and min | Largest relative change of Ka |
|---|---:|---:|
| ratio | 2/2 | 7.04e-16 |
| difference | 2/2 | 4.21e-16 |
| untied | 2/2 | 4.69e-16 |

## Sigmas at the boundary (`sigma_equal`)

Two endpoints on one prediction, each a proportional error of `0.12` in truth, fitted `S2 same S1`, `S2 ge S1`, `S2 gt S1` and untied: the truth is the boundary. `ge` writes the gap `D` on the square chart (`nonnegative`), which reaches `D = 0` at a finite coordinate; `gt` writes it on the log chart (`positive`), whose coordinate runs off where the data put the boundary. Where the boundary is the optimum, the metric has no rank along the gap there, and the uncertainty report is unqualified, by name, rather than given a ridge's covariance.

| Arm | Converged | Mean iterations | Mean `S2` | Uncertainty qualified |
|---|---:|---:|---:|---:|
| `ge` (square-chart gap) | 2/2 | 57 | 0.119 | 1/2 |
| `gt` (log-chart gap) | 2/2 | 37 | 0.119 | 1/2 |
| `same` | 2/2 | 10.5 | 0.1186 | 2/2 |
| untied (control) | 2/2 | 10.5 | 0.1186 | 2/2 |

Where the gap lands (`D < 1e-4`), and how often `S2` equals `S1` to the bit:

| Arm | Gap below 1e-4 | `S2 == S1` exactly | Smallest gap |
|---|---:|---:|---:|
| `ge` (square-chart gap) | 1/2 | 1/2 | 1.19e-23 |
| `gt` (log-chart gap) | 1/2 | 0/2 | 5.7e-11 |

The likelihood ratio `2 (NLL_relation - NLL_untied)` over the replicates both fits converged on:

| Test | Reference law | Replicates | Share at 0 | Share above the 0.95 quantile |
|---|---|---:|---:|---:|
| `same` vs untied | chi²(1), 0.95 quantile 3.841 | 2 | 0/2 | 0/2 |
| `ge` vs untied | 50:50 mixture of 0 and chi²(1), 0.95 quantile 2.706 | 2 | 1/2 | 0/2 |

## Sigmas: a factor (`sigma_factor`)

The second endpoint's scale is `1.6` times the first's (`0.1`, `0.16`).

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untied (control) | `S2` | 0.16 | 2/2 | 11.5 | 0.1649 | +3.1% | 0.008 | 2/2 |
| untied (control) | `S1` | 0.1 | 2/2 | 11.5 | 0.09429 | -5.7% | 0.00677 | 2/2 |
| `factor` | `S2` | 0.16 | 2/2 | 11.5 | 0.1649 | +3.1% | 0.008 | 2/2 |
| `factor` | `S1` | 0.1 | 2/2 | 11.5 | 0.09429 | -5.7% | 0.00677 | 2/2 |

## Thetas: a vector factor (`theta_factor`)

Two groups of 30 subjects, `[CL_B, V_B] = F [CL_A, V_A]` with `F = 1.5` (`CL_A = 4`, `V_A = 20`): one fitted scalar for two parameters, so the relation saves one, and its likelihood ratio against the untied fit is chi²(1) in law.

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untied (control) | `CL_B` | 6 | 2/2 | 11.5 | 6.34 | +5.7% | 0.418 | 2/2 |
| untied (control) | `V_B` | 30 | 2/2 | 11.5 | 32.61 | +8.7% | 2.9 | 2/2 |
| untied (control) | `CL_A` | 4 | 2/2 | 11.5 | 4.071 | +1.8% | 0.0726 | 2/2 |
| `factor` | `CL_B` | 6 | 2/2 | 10 | 6.5 | +8.3% | 0.54 | 1/2 |
| `factor` | `V_B` | 30 | 2/2 | 10 | 31.67 | +5.6% | 2.09 | 2/2 |
| `factor` | `CL_A` | 4 | 2/2 | 10 | 3.97 | -0.8% | 0.0329 | 2/2 |

| Test | Reference law | Replicates | Share above 3.841 |
|---|---|---:|---:|
| `factor` vs untied | chi²(1) | 2 | 0/2 |

## Omega: a factor (`omega_factor`)

`Omega_KA = F Omega_CL` on the variance form, `F = 2` (`omega²_CL = 0.09`), 80 subjects; the untied control fits the full Omega. The relation is lowered to a scaled replica (a latent copy of `ETA_CL` read as `sqrt(F) eta'`), and the auxiliary, a covariance scale, takes the random-effect information on the fixed-effect metric.

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untied (control) | `omega_variance[ETA_KA]` | 0.18 | 2/2 | 10 | 0.1958 | +8.8% | 0.0188 | 2/2 |
| untied (control) | `omega_variance[ETA_CL]` | 0.09 | 2/2 | 10 | 0.1116 | +24.0% | 0.0235 | 2/2 |
| `factor` | `omega_variance[ETA_KA]` | 0.18 | 2/2 | 10 | 0.2068 | +14.9% | 0.0301 | 2/2 |
| `factor` | `omega_variance[ETA_CL]` | 0.09 | 2/2 | 10 | 0.1114 | +23.7% | 0.0231 | 2/2 |

## Tolerances

Declared in the driver before the first full run; `verify_parameter_relations.py` holds the full report to them:

```json
{
 "coverage_band": [
  0.88,
  1.0
 ],
 "ge_boundary_share_band": [
  0.3,
  0.75
 ],
 "lr_exceedance_band": [
  0.01,
  0.12
 ],
 "relation_convergence_min": 0.95,
 "relative_bias_max": 0.1
}
```

## Regenerating

`just parameter-relations-smoke` (every commit, through `just validation`) writes the smoke slice; `just parameter-relations` writes the full study (on demand: run it on a clean committed tree with `just on-demand parameter-relations`, then commit the report and this page).
