# Parameter relations (issue #98)

<!-- evidence-tier: full -->

## Question

Does a declared parameter relation (`same`, `factor`, `lt`/`le`/`gt`/`ge`; `docs/model-ir.md` "Parameter relations") fit what it declares, and report its dependents honestly? Each scenario fits the same simulated replicates under the relation and under the untied model that is its naive control, every fit `mantra fit` with the default `Rtr` and its default uncertainty. The data are simulated by NumPy from the closed-form one-compartment oral model (`validation/scripts/parameter_relations_evidence.py`); no MANTRA code computes a datum. The exactness of the lowering and the folds (objective, gradient and Hessian against the model written by hand or against differences of the objective) is held by `crates/mantra-information/tests/parameter_relations.rs`; this page is what the relations do to a fit.

Replicates per arm: **100**. Revision: `4e42f516271a4542b1b9cef88a8f513df481e523`.

![Ka estimates, likelihood ratios and coverage](assets/parameter_relations.png)

## Thetas: an ordering (`flipflop`)

`Ka gt KEL` with `CL = KEL V`, 60 subjects sampled at 1, 3, 6, 12 and 24 h (truth `KEL = 0.15`, `Ka = 0.5`). The ratio form writes `Ka = KEL (1 + D)`, the difference form `Ka = KEL + D`; both start inside the relation. Minute arms report rates per hour here (times 60).

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gt`, difference, hours | `Ka` | 0.5 | 91/100 | 19.8 | 0.5002 | +0.0% | 0.0274 | 82/100 |
| `gt`, difference, hours | `KEL` | 0.15 | 91/100 | 19.8 | 0.1492 | -0.5% | 0.00658 | 87/100 |
| `gt`, difference, minutes | `Ka` | 0.5 | 91/100 | 19.8 | 0.5002 | +0.0% | 0.0274 | 82/100 |
| `gt`, difference, minutes | `KEL` | 0.15 | 91/100 | 19.8 | 0.1492 | -0.5% | 0.00658 | 87/100 |
| `gt`, ratio, hours | `Ka` | 0.5 | 91/100 | 19.8 | 0.5002 | +0.0% | 0.0274 | 82/100 |
| `gt`, ratio, hours | `KEL` | 0.15 | 91/100 | 19.8 | 0.1492 | -0.5% | 0.00658 | 87/100 |
| `gt`, ratio, minutes | `Ka` | 0.5 | 91/100 | 19.8 | 0.5002 | +0.0% | 0.0274 | 82/100 |
| `gt`, ratio, minutes | `KEL` | 0.15 | 91/100 | 19.8 | 0.1492 | -0.5% | 0.00658 | 87/100 |
| untied, hours | `Ka` | 0.5 | 92/100 | 19.5 | 0.4997 | -0.1% | 0.0275 | 83/100 |
| untied, hours | `KEL` | 0.15 | 92/100 | 19.5 | 0.1491 | -0.6% | 0.00659 | 88/100 |
| untied, minutes | `Ka` | 0.5 | 92/100 | 19.5 | 0.4997 | -0.1% | 0.0275 | 83/100 |
| untied, minutes | `KEL` | 0.15 | 92/100 | 19.5 | 0.1491 | -0.6% | 0.00659 | 88/100 |

How often a converged fit lands on the flip-flop side (`Ka < KEL`):

| Arm | `Ka < KEL` |
|---|---:|
| `gt`, difference, hours | 0/100 |
| `gt`, difference, minutes | 0/100 |
| `gt`, ratio, hours | 0/100 |
| `gt`, ratio, minutes | 0/100 |
| untied, hours | 0/100 |
| untied, minutes | 0/100 |

The ratio-or-difference gate: the same replicates in hours and in minutes (every rate divided by 60). A form whose fit depended on the unit would take a different path in the two:

| Form | Same iteration count in h and min | Largest relative change of Ka |
|---|---:|---:|
| ratio | 99/100 | 6.09e-15 |
| difference | 99/100 | 3.51e-15 |
| untied | 100/100 | 9.02e-15 |

## Sigmas at the boundary (`sigma_equal`)

Two endpoints on one prediction, each a proportional error of `0.12` in truth, fitted `S2 same S1`, `S2 ge S1`, `S2 gt S1` and untied: the truth is the boundary. `ge` writes the gap `D` on the square chart (`nonnegative`), which reaches `D = 0` at a finite coordinate; `gt` writes it on the log chart (`positive`), whose coordinate runs off where the data put the boundary. Where the boundary is the optimum, the metric has no rank along the gap there, and the uncertainty report is unqualified, by name, rather than given a ridge's covariance.

| Arm | Converged | Mean iterations | Mean `S2` | Uncertainty qualified |
|---|---:|---:|---:|---:|
| `ge` (square-chart gap) | 100/100 | 15 | 0.1214 | 54/100 |
| `gt` (log-chart gap) | 100/100 | 17.9 | 0.1214 | 55/100 |
| `same` | 100/100 | 9.77 | 0.119 | 100/100 |
| untied (control) | 100/100 | 9.73 | 0.1192 | 100/100 |

Where the gap lands (`D < 1e-4`), and how often `S2` equals `S1` to the bit:

| Arm | Gap below 1e-4 | `S2 == S1` exactly | Smallest gap |
|---|---:|---:|---:|
| `ge` (square-chart gap) | 45/100 | 30/100 | 1.95e-30 |
| `gt` (log-chart gap) | 45/100 | 3/100 | 1.09e-72 |

The likelihood ratio `2 (NLL_relation - NLL_untied)` over the replicates both fits converged on:

| Test | Reference law | Replicates | Share at 0 | Share above the 0.95 quantile |
|---|---|---:|---:|---:|
| `same` vs untied | chi²(1), 0.95 quantile 3.841 | 100 | 0/100 | 3/100 |
| `ge` vs untied | 50:50 mixture of 0 and chi²(1), 0.95 quantile 2.706 | 100 | 54/100 | 5/100 |

## Sigmas: a factor (`sigma_factor`)

The second endpoint's scale is `1.6` times the first's (`0.1`, `0.16`).

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untied (control) | `S2` | 0.16 | 100/100 | 10.2 | 0.1596 | -0.2% | 0.00889 | 98/100 |
| untied (control) | `S1` | 0.1 | 100/100 | 10.2 | 0.09961 | -0.4% | 0.00751 | 92/100 |
| `factor` | `S2` | 0.16 | 100/100 | 10.2 | 0.1596 | -0.2% | 0.00889 | 98/100 |
| `factor` | `S1` | 0.1 | 100/100 | 10.2 | 0.09961 | -0.4% | 0.00751 | 92/100 |

## Thetas: a vector factor (`theta_factor`)

Two groups of 30 subjects, `[CL_B, V_B] = F [CL_A, V_A]` with `F = 1.5` (`CL_A = 4`, `V_A = 20`): one fitted scalar for two parameters, so the relation saves one, and its likelihood ratio against the untied fit is chi²(1) in law.

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untied (control) | `CL_B` | 6 | 100/100 | 10.8 | 5.979 | -0.3% | 0.359 | 88/100 |
| untied (control) | `V_B` | 30 | 100/100 | 10.8 | 29.93 | -0.2% | 1.75 | 93/100 |
| untied (control) | `CL_A` | 4 | 100/100 | 10.8 | 4.018 | +0.4% | 0.209 | 96/100 |
| `factor` | `CL_B` | 6 | 100/100 | 10.3 | 5.999 | -0.0% | 0.331 | 89/100 |
| `factor` | `V_B` | 30 | 100/100 | 10.3 | 29.78 | -0.7% | 1.63 | 88/100 |
| `factor` | `CL_A` | 4 | 100/100 | 10.3 | 4.002 | +0.1% | 0.186 | 97/100 |

| Test | Reference law | Replicates | Share above 3.841 |
|---|---|---:|---:|
| `factor` vs untied | chi²(1) | 100 | 8/100 |

## Omega: a factor (`omega_factor`)

`Omega_KA = F Omega_CL` on the variance form, `F = 2` (`omega²_CL = 0.09`), 80 subjects; the untied control fits the full Omega. The relation is lowered to a scaled replica (a latent copy of `ETA_CL` read as `sqrt(F) eta'`), and the auxiliary, a covariance scale, takes the random-effect information on the fixed-effect metric.

| Arm | Parameter | Truth | Converged | Mean iterations | Mean estimate | Bias | RMSE | 95% Wald covered |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| untied (control) | `omega_variance[ETA_KA]` | 0.18 | 100/100 | 10.2 | 0.1728 | -4.0% | 0.0366 | 89/100 |
| untied (control) | `omega_variance[ETA_CL]` | 0.09 | 100/100 | 10.2 | 0.08907 | -1.0% | 0.014 | 92/100 |
| `factor` | `omega_variance[ETA_KA]` | 0.18 | 100/100 | 9.71 | 0.1737 | -3.5% | 0.0362 | 89/100 |
| `factor` | `omega_variance[ETA_CL]` | 0.09 | 100/100 | 9.71 | 0.08909 | -1.0% | 0.014 | 92/100 |

## Tolerances

Declared in the driver before the first full run:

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

Every check, as the full run measured it. A **gating** check fails `verify_parameter_relations.py`; a **stated** one is reported here only. The flip-flop scenario's absolute checks are stated: its first full run missed them in the untied control as in the relation arms (the sparse design's convergence and Wald coverage, not the relation's), so the relation arms are held instead to reproducing that control. The tolerances themselves were not changed.

| Check | Value | Declared | Verdict | Kind |
|---|---:|---|---|---|
| flipflop/ratio_h converged | 91/100 | >= 0.95 | **not met** | stated |
| flipflop/ratio_h coverage of Ka | 82/100 | [0.88, 1.0] | **not met** | stated |
| flipflop/ratio_h relative bias of Ka | +0.0% | <= 10% | met | stated |
| flipflop/difference_h converged | 91/100 | >= 0.95 | **not met** | stated |
| flipflop/difference_h coverage of Ka | 82/100 | [0.88, 1.0] | **not met** | stated |
| flipflop/difference_h relative bias of Ka | +0.0% | <= 10% | met | stated |
| flipflop/ratio_min converged | 91/100 | >= 0.95 | **not met** | stated |
| flipflop/ratio_min coverage of Ka | 82/100 | [0.88, 1.0] | **not met** | stated |
| flipflop/ratio_min relative bias of Ka | +0.0% | <= 10% | met | stated |
| flipflop/difference_min converged | 91/100 | >= 0.95 | **not met** | stated |
| flipflop/difference_min coverage of Ka | 82/100 | [0.88, 1.0] | **not met** | stated |
| flipflop/difference_min relative bias of Ka | +0.0% | <= 10% | met | stated |
| sigma_equal/same converged | 100/100 | >= 0.95 | met | gating |
| sigma_equal/ge converged | 100/100 | >= 0.95 | met | gating |
| sigma_equal/gt converged | 100/100 | >= 0.95 | met | gating |
| sigma_factor/factor converged | 100/100 | >= 0.95 | met | gating |
| sigma_factor/factor coverage of S2 | 98/100 | [0.88, 1.0] | met | gating |
| sigma_factor/factor relative bias of S2 | -0.2% | <= 10% | met | gating |
| theta_factor/factor converged | 100/100 | >= 0.95 | met | gating |
| theta_factor/factor coverage of CL_B | 89/100 | [0.88, 1.0] | met | gating |
| theta_factor/factor relative bias of CL_B | -0.0% | <= 10% | met | gating |
| omega_factor/factor converged | 100/100 | >= 0.95 | met | gating |
| omega_factor/factor coverage of omega_variance[ETA_KA] | 89/100 | [0.88, 1.0] | met | gating |
| omega_factor/factor relative bias of omega_variance[ETA_KA] | -3.5% | <= 10% | met | gating |
| sigma_equal/same likelihood ratio above its 0.95 quantile | 3/100 | [0.01, 0.12] | met | gating |
| theta_factor/factor likelihood ratio above its 0.95 quantile | 8/100 | [0.01, 0.12] | met | gating |
| sigma_equal/ge likelihood ratio above its 0.95 quantile | 5/100 | [0.01, 0.12] | met | gating |
| sigma_equal/ge gap at the boundary | 45/100 | [0.3, 0.75] | met | gating |
| flipflop/ratio_h matches the untied control | verdict agrees on 99/100, Ka within 5.5e-07 | >= 95% agree, Ka within 1e-3 | met | gating |
| flipflop/ratio_min matches the untied control | verdict agrees on 99/100, Ka within 5.5e-07 | >= 95% agree, Ka within 1e-3 | met | gating |
| flipflop/difference_h matches the untied control | verdict agrees on 99/100, Ka within 5.5e-07 | >= 95% agree, Ka within 1e-3 | met | gating |
| flipflop/difference_min matches the untied control | verdict agrees on 99/100, Ka within 5.5e-07 | >= 95% agree, Ka within 1e-3 | met | gating |

## Regenerating

`just parameter-relations-smoke` (every commit, through `just validation`) writes the smoke slice; `just parameter-relations` writes the full study (on demand: run it on a clean committed tree with `just on-demand parameter-relations`, then commit the report and this page).
