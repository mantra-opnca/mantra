<!-- evidence-tier: smoke -->

# Neural inference comparison: smoke run (issues #55 and #177)

Fits of a few steps each, to show that every arm and figure works. The numbers are no result.

Computed at `857d54cf5d`.

### A known elimination, learned by a network

A network of 33 weights, 1 data sets:

| Arm | Failed | Held-out -ln L above the truth's | Training -ln L above the truth's | Elimination rate, log RMSE | Inside the 90% interval (%) | New regimen, log RMSE | Variance, elimination | Variance, volume | CPU seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint Laplace, BFGS | 0/1 | 77.3 | 51.6 | 0.322 | 88.3 | 0.294 | 0.194 | 0.203 | 0 | 64 |
| Joint Laplace, BFGS, contracted adjoint | 0/1 | 77.3 | 51.6 | 0.322 | 88.3 | 0.294 | 0.194 | 0.203 | 0 | 59 |
| Joint Laplace, R-BFGS | 0/1 | 82.5 | 49.3 | 0.721 | 84.4 | 0.242 | 0.241 | 0.5 | 1 | 64 |
| Alternating Laplace, L-BFGS | 0/1 | 82.3 | 63.6 | 0.271 | 83.6 | 0.324 | 0.2 | 0.2 | 0 | 63 |
| Importance EM | 0/1 | 42.2 | 13.9 | 0.569 | 83.6 | 0.213 | 0.263 | 0.0321 | 25 | 59 |
| Variational EM, mean field | 0/1 | 78.2 | 56.3 | 0.301 | 88.3 | 0.315 | 0.209 | 0.204 | 2 | 59 |
| Variational EM, low rank | 0/1 | 73.6 | 49.2 | 0.299 | 89.1 | 0.282 | 0.183 | 0.201 | 2 | 58 |
| Variational EM, structured | 0/1 | 53.6 | 31.9 | 0.226 | 96.9 | 0.186 | 0.17 | 0.207 | 2 | 59 |
| Variational, joint natural gradient | 0/1 | 120.0 | 90.5 | 0.55 | 74.2 | 0.376 | 0.199 | 0.199 | 0 | 58 |
| Amortized (EB-VAE) | 0/1 | 111.0 | 83.4 | 0.493 | 80.5 | 0.359 | 0.203 | 0.204 | 1 | 62 |
| Conventional model, linear elimination | 0/1 | 147.8 | 84.0 | 0.703 | 65.6 | 0.185 | 0.0262 | 0.00833 | 0 | 35 |
| *The true model* |  | 0.0 | 0.0 | 0 | 85.9 | 0.165 | 0.09 | 0.04 |  |  |

A network of 337 weights, 1 data sets:

| Arm | Failed | Held-out -ln L above the truth's | Training -ln L above the truth's | Elimination rate, log RMSE | Inside the 90% interval (%) | New regimen, log RMSE | Variance, elimination | Variance, volume | CPU seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint Laplace, BFGS | 0/1 | 86.6 | 56.4 | 0.377 | 86.7 | 0.296 | 0.192 | 0.202 | 6 | 686 |
| Joint Laplace, BFGS, contracted adjoint | 0/1 | 86.6 | 56.4 | 0.377 | 86.7 | 0.296 | 0.192 | 0.202 | 4 | 223 |
| Alternating Laplace, L-BFGS | 0/1 | 81.6 | 62.7 | 0.268 | 85.9 | 0.312 | 0.2 | 0.2 | 6 | 688 |
| Variational EM, structured | 0/1 | 73.5 | 37.5 | 0.26 | 94.5 | 0.167 | 0.161 | 0.208 | 25 | 226 |
| Amortized (EB-VAE) | 0/1 | 87.6 | 65.2 | 0.335 | 83.6 | 0.318 | 0.203 | 0.204 | 11 | 194 |
| *The true model* |  | 0.0 | 0.0 | 0 | 85.9 | 0.165 | 0.09 | 0.04 |  |  |

### Theophylline, by a latent neural ODE

| Arm | Failed | Training -ln L | Held-out -ln L | Held-out scores not qualified | Forecast RMSE (mg/L), conditional mode | Forecast RMSE (mg/L), encoder | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| EB-VAE (prior learned) | 0/1 | 569.5 | 149.1 | 0/1 | 6.06 | 7.01 | 12 |
| VAE (prior fixed) | 0/1 | none | 149.7 | 0/1 | 6.06 | 7 | 11 |
| Variational, no encoder | 0/1 | 507.7 | 142.2 | 0/1 | 4.26 | none | 1 |
| EB-VAE (prior learned), trained longer | 0/1 | none | none | 1/1 | 7.12 | 8.54 | 13 |
| VAE (prior fixed), trained longer | 0/1 | none | none | 1/1 | 7.11 | 8.51 | 11 |
| Variational, no encoder, trained longer | 0/1 | none | none | 1/1 | 4.28 | none | 2 |
| Two-compartment model | 0/1 | 130.9 | 39.5 | 0/1 | 0.304 | none | 2 |
| EB-VAE, no pretraining | 0/1 | none | none | 1/1 | 4.08 | 5.51 | 12 |
| EB-VAE, no warm-up | 0/1 | none | 145.5 | 0/1 | 6.05 | 7 | 10 |
| EB-VAE, inputs not normalized | 0/1 | 569.3 | 149.0 | 0/1 | 6.07 | 7.01 | 12 |
| *The EB-VAE's authors' own program, same splits* |  |  |  |  |  | 0.722 |  |

### Figures

![Held-out score and error of the learned elimination rate against CPU time](assets/accuracy_against_cost-smoke.png)

Down and to the left is better.

![The learned elimination rate against the truth, one panel for each arm](assets/learned_elimination-smoke.png)

![Observed against predicted: the last three observations of each held-out subject](assets/forecasts-smoke.png)

![The fitted population of the first split against the data](assets/fitted_populations-smoke.png)

The bands are at the median dose; the subjects' doses differ.

### Arms that failed

No arm failed.

## Frozen modes (issue #177, track A)

Computed at a working tree based at `3c46774bff` with uncommitted changes to the code.

The definition, checked:

| Check | Limit | Found | Inside |
|---|---:|---:|---|
| linear model: exact gradient against the closed form | 1e-07 | 1.4e-14 | yes |
| linear model: omitted term against the closed form | 1e-07 | 2.8e-17 | yes |
| linear model: objective against the closed form | 1e-07 | 7.1e-15 | yes |
| linear model: the omitted term itself | 1e-08 | 9.1e-16 | yes |
| exponential model: exact gradient against the closed form | 1e-07 | 8.6e-11 | yes |
| exponential model: omitted term against the closed form | 1e-07 | 3.3e-13 | yes |
| exponential model: objective against the closed form | 1e-07 | 9.1e-12 | yes |
| network and conventional models: frozen + omitted against the production gradient | 1e-07 | 1.1e-08 | yes |
| the same: the objective read at the modes against the production objective | 1e-07 | 2.8e-14 | yes |
| the same: the gradient and omission a fit steps on against these | 1e-07 | 2.5e-11 | yes |
| the same: production gradient against differences of the objective, modes solved again | 0.0001 | 1.6e-08 | yes |
| the same: frozen gradient against differences of the objective, modes held | 0.0001 | 4.6e-09 | yes |

The gradient, by block. Limits: relative error 0.05, cosine 0.998, omitted term over the score's standard deviation 0.1. The exact gradient goes to zero at an optimum, so at the fitted point only the last is read.

| Case | Point | Block | Size of exact gradient | Size of omitted term | Relative error | Cosine | Omitted / score SD | The same, whitened mode held | Inside the limits |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Covariate network | Package values | Network weights | 25.3 | 56.8 | 2.25 | 0.8964 | 2.4 |  | no |
| Covariate network | Package values | Structural fixed effects | 31.8 | 80.7 | 2.54 | -0.4685 | 2.8 |  | no |
| Covariate network | Package values | Residual scales | 10.9 | 2.49 | 0.23 | 0.9763 | 0.22 |  | no |
| Covariate network | Package values | Omega | 31.4 | 4.59 | 0.146 | 0.994 | 0.15 | 0.58 | no |
| Covariate network | Start | Network weights | 47.2 | 40.5 | 0.858 | 0.9305 | 1.9 |  | no |
| Covariate network | Start | Structural fixed effects | 36.6 | 78.8 | 2.15 | 0.7457 | 3.5 |  | no |
| Covariate network | Start | Residual scales | 33.9 | 4.65 | 0.137 | 0.9979 | 0.46 |  | no |
| Covariate network | Start | Omega | 27.9 | 2.69 | 0.0964 | 0.9954 | 0.1 | 1.1 | no |
| Covariate network | Fitted | Network weights | 1.56 | 66.2 |  |  | 2.7 |  | no |
| Covariate network | Fitted | Structural fixed effects | 1.91 | 83.4 |  |  | 3.4 |  | no |
| Covariate network | Fitted | Residual scales | 0.819 | 3.11 |  |  | 0.25 |  | no |
| Covariate network | Fitted | Omega | 1.17 | 1.83 |  |  | 0.084 | 0.66 | yes |
| Network in the ODE | Package values | Network weights | 114 | 3.25 | 0.0284 | 0.9999 | 0.054 |  | yes |
| Network in the ODE | Package values | Structural fixed effects | 451 | 19.7 | 0.0436 | 0.9993 | 0.097 |  | yes |
| Network in the ODE | Package values | Residual scales | 5.52 | 0.0779 | 0.0141 | 1 | 0.0053 |  | yes |
| Network in the ODE | Package values | Omega | 10.3 | 0.0843 | 0.00818 | 1 | 0.0043 | 0.62 | yes |
| Network in the ODE | Start | Network weights | 90.4 | 2.43 | 0.0269 | 0.9999 | 0.072 |  | yes |
| Network in the ODE | Start | Structural fixed effects | 418 | 19.5 | 0.0466 | 0.9992 | 0.13 |  | no |
| Network in the ODE | Start | Residual scales | 20.8 | 0.0392 | 0.00189 | 1 | 0.0035 |  | yes |
| Network in the ODE | Start | Omega | 15.5 | 0.048 | 0.00309 | 1 | 0.0039 | 0.62 | yes |
| Network in the ODE | Fitted | Network weights | 23.3 | 2.22 |  |  | 0.09 |  | yes |
| Network in the ODE | Fitted | Structural fixed effects | 33.3 | 18.5 |  |  | 0.13 |  | no |
| Network in the ODE | Fitted | Residual scales | 12.8 | 0.0355 |  |  | 0.0026 |  | yes |
| Network in the ODE | Fitted | Omega | 12.7 | 0.0349 |  |  | 0.0038 | 0.34 | yes |
| Network in the ODE, 4 of 8 samples | Package values | Network weights | 51.6 | 3.28 | 0.0636 | 0.9997 | 0.094 |  | no |
| Network in the ODE, 4 of 8 samples | Package values | Structural fixed effects | 213 | 27.2 | 0.128 | 0.9926 | 0.18 |  | no |
| Network in the ODE, 4 of 8 samples | Package values | Residual scales | 1.89 | 0.0945 | 0.0501 | 1 | 0.012 |  | no |
| Network in the ODE, 4 of 8 samples | Package values | Omega | 9.01 | 0.12 | 0.0133 | 0.9999 | 0.0063 | 0.8 | yes |
| Network in the ODE, 4 of 8 samples | Start | Network weights | 28.5 | 2.32 | 0.0812 | 0.9997 | 0.16 |  | no |
| Network in the ODE, 4 of 8 samples | Start | Structural fixed effects | 176 | 27.4 | 0.156 | 0.9898 | 0.29 |  | no |
| Network in the ODE, 4 of 8 samples | Start | Residual scales | 6.94 | 0.0314 | 0.00452 | 1 | 0.0052 |  | yes |
| Network in the ODE, 4 of 8 samples | Start | Omega | 15 | 0.0756 | 0.00504 | 1 | 0.0063 | 0.79 | yes |
| Network in the ODE, 4 of 8 samples | Fitted | Network weights | 17 | 2.34 |  |  | 0.15 |  | no |
| Network in the ODE, 4 of 8 samples | Fitted | Structural fixed effects | 114 | 27.6 |  |  | 0.25 |  | no |
| Network in the ODE, 4 of 8 samples | Fitted | Residual scales | 5.3 | 0.0898 |  |  | 0.013 |  | yes |
| Network in the ODE, 4 of 8 samples | Fitted | Omega | 12.1 | 0.0887 |  |  | 0.011 | 0.7 | yes |
| Conventional model | Package values | Structural fixed effects | 63 | 78.8 | 1.25 | 0.6153 | 1.8 |  | no |
| Conventional model | Package values | Residual scales | 11.8 | 3.41 | 0.29 | 0.9746 | 0.3 |  | no |
| Conventional model | Package values | Omega | 115 | 7.14 | 0.0622 | 0.9986 | 0.11 | 0.51 | no |
| Conventional model | Start | Structural fixed effects | 75.8 | 77.8 | 1.03 | 0.875 | 2.7 |  | no |
| Conventional model | Start | Residual scales | 31.2 | 5.45 | 0.175 | 0.9965 | 0.57 |  | no |
| Conventional model | Start | Omega | 80.1 | 4.59 | 0.0572 | 0.9984 | 0.11 | 1.7 | no |
| Conventional model | Fitted | Structural fixed effects | 0.000485 | 86.6 |  |  | 4.8 |  | no |
| Conventional model | Fitted | Residual scales | 0.000154 | 3.3 |  |  | 0.27 |  | no |
| Conventional model | Fitted | Omega | 0.000783 | 2.78 |  |  | 0.12 | 1.2 | no |

The fits. Limits: 0.1 units of J (-ln L) and 5% of any standard deviation. The exact rows give J itself.

| Case | Gradient | Line search: J above exact's | Exact gradient there | Largest SD ratio | Fixed schedule: J above exact's | Exact gradient there | Largest SD ratio | Line search's stop and iterations | Inside the limits |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Covariate network | Exact | 36.63 | 2.85 |  | 36.56 | 2.74 |  | MaxIterations, 15 |  |
| Covariate network | Weights frozen | +22.1 | 52.5 | 2.01 | +4.59 | 70.3 | 1.09 | NoStep, 4 | no |
| Covariate network | Omega frozen | +0.0595 | 3.65 | 0.973 | +0.027 | 3.36 | 0.976 | MaxIterations, 15 | yes |
| Covariate network | All frozen | +31.2 | 79.7 | 1.8 | +9.03 | 91.4 | 1.1 | NoStep, 4 | no |
| Network in the ODE | Exact | 194.39 | 44.4 |  | 189.12 | 166 |  | MaxIterations, 15 |  |
| Network in the ODE | Weights frozen | +0.359 | 45.3 | 1.01 | +0.0569 | 163 | 1 | MaxIterations, 15 | no |
| Network in the ODE | Omega frozen | -0.00179 | 44.5 | 1 | +6.09e-06 | 166 | 1 | MaxIterations, 15 | yes |
| Network in the ODE | All frozen | +1.98 | 52.5 | 1.02 | +1.3 | 186 | 1.01 | MaxIterations, 15 | no |
| Network in the ODE, 4 of 8 samples | Exact | 135.17 | 116 |  | 130.23 | 31.9 |  | MaxIterations, 15 |  |
| Network in the ODE, 4 of 8 samples | Weights frozen | -0.0542 | 119 | 0.999 | +0.00857 | 30.6 | 1 | MaxIterations, 15 | yes |
| Network in the ODE, 4 of 8 samples | Omega frozen | -0.00358 | 116 | 0.999 | -0.000526 | 31.9 | 0.999 | MaxIterations, 15 | yes |
| Network in the ODE, 4 of 8 samples | All frozen | +2.82 | 141 | 1.01 | +1.26 | 58.8 | 1.01 | MaxIterations, 15 | no |
| Conventional model | Exact | 58.02 | 0.000934 |  | 58.02 | 0.16 |  | MaxIterations, 15 |  |
| Conventional model | Omega frozen | +0.0492 | 2.81 | 0.969 | +0.041 | 2.54 | 0.969 | NoStep, 11 | yes |
| Conventional model | All frozen | +25 | 53.4 | 1.58 | +2.06 | 22.5 | 1.03 | NoStep, 3 | no |

No arm failed.

![The omitted term by block and case, and what each frozen fit loses](assets/frozen_mode-smoke.png)

## What an encoder reads (issue #488)

Computed at `1aad652b00`.

The plan's rules, for new subjects of the training design. Errors are in standard deviations of the exact posterior.

| Cell | Input | Against the typical difference | Median error, difference (90%) | Calibrated | Checks qualified | Checks overconfident | Trusted |
|---|---|---|---:|---|---:|---:|---|
| One compartment, 8 samples | Typical difference | reference |  | no | 0% | 0 | no |
| One compartment, 8 samples | Typical, standardized | no clear difference | -0.00 (-0.00 to +0.02) | no | 0% | 0 | no |
| One compartment, 8 samples | Population-whitened | no clear difference | +0.00 (+0.00 to +0.01) | no | 0% | 0 | no |
| One compartment, 8 samples | Typical ratio | no clear difference | -0.00 (-0.00 to +0.00) | no | 0% | 0 | no |
| One compartment, 8 samples | Raw | no clear difference | -0.00 (-0.00 to +0.00) | no | 0% | 0 | no |
| One compartment, 8 samples | Standardized, no dose tokens | no clear difference | -0.00 (-0.00 to +0.01) | no | 0% | 0 | no |
| One compartment, 8 samples | Standardized, no warm-up | no clear difference | -0.02 (-0.02 to +0.01) | no | 0% | 0 | no |
| One compartment, 3 samples | Typical difference | reference |  | no | 17% | 5 | no |
| One compartment, 3 samples | Typical, standardized | no clear difference | +0.00 (+0.00 to +0.00) | no | 17% | 5 | no |
| One compartment, 3 samples | Population-whitened | no clear difference | +0.00 (-0.00 to +0.00) | no | 17% | 5 | no |
| One compartment, 3 samples | Typical ratio | no clear difference | +0.00 (-0.00 to +0.01) | no | 17% | 5 | no |
| One compartment, 3 samples | Raw | no clear difference | +0.00 (+0.00 to +0.00) | no | 17% | 5 | no |
| Two compartments, 8 samples | Typical difference | reference |  | no | 0% | 2 | no |
| Two compartments, 8 samples | Typical, standardized | no clear difference | -0.01 (-0.05 to +0.01) | no | 0% | 2 | no |
| Two compartments, 8 samples | Population-whitened | no clear difference | -0.00 (-0.00 to +0.01) | no | 0% | 2 | no |
| Two compartments, 8 samples | Typical ratio | no clear difference | +0.00 (-0.00 to +0.00) | no | 0% | 2 | no |
| Two compartments, 8 samples | Raw | no clear difference | -0.00 (-0.00 to +0.00) | no | 0% | 2 | no |

**Recommended for a frozen read by the plan's rule: none; `typical_difference` stays the documented choice.**

The reads against the exact posteriors. RMSE is of the log individual parameters, in prior standard deviations; the forecast loss is the median log predictive density of a subject's later records, exact less read.

| Cell | New subjects | Input | Read and usable | Error of the mean | SD ratio | 90% interval holds | The exact one's | RMSE read | RMSE exact | RMSE mode | Forecast loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One compartment, 8 samples | training design | Typical difference | 6 of 6 | 1.2 | 0.24 | 17% | 89% | 1.6 | 0.68 | 0.67 | 11 |
| One compartment, 8 samples | training design | Typical, standardized | 6 of 6 | 1.2 | 0.23 | 17% | 89% | 1.6 | 0.68 | 0.67 | 11 |
| One compartment, 8 samples | training design | Population-whitened | 6 of 6 | 1.2 | 0.24 | 17% | 89% | 1.6 | 0.68 | 0.67 | 11 |
| One compartment, 8 samples | training design | Typical ratio | 6 of 6 | 1.2 | 0.24 | 17% | 89% | 1.6 | 0.68 | 0.67 | 11 |
| One compartment, 8 samples | training design | Raw | 6 of 6 | 1.2 | 0.24 | 17% | 89% | 1.6 | 0.68 | 0.67 | 11 |
| One compartment, 8 samples | training design | Standardized, no dose tokens | 6 of 6 | 1.2 | 0.23 | 17% | 89% | 1.6 | 0.68 | 0.67 | 11 |
| One compartment, 8 samples | training design | Standardized, no warm-up | 6 of 6 | 1.2 | 0.23 | 17% | 89% | 1.6 | 0.68 | 0.67 | 12 |
| One compartment, 8 samples | simulated shift | Typical difference | 6 of 6 | 1.3 | 0.23 | 17% | 100% | 1.2 | 0.5 | 0.52 | 16 |
| One compartment, 8 samples | simulated shift | Typical, standardized | 6 of 6 | 1.3 | 0.23 | 17% | 100% | 1.2 | 0.5 | 0.52 | 17 |
| One compartment, 8 samples | simulated shift | Population-whitened | 6 of 6 | 1.3 | 0.23 | 17% | 100% | 1.2 | 0.5 | 0.52 | 16 |
| One compartment, 8 samples | simulated shift | Typical ratio | 6 of 6 | 1.3 | 0.23 | 17% | 100% | 1.2 | 0.5 | 0.52 | 16 |
| One compartment, 8 samples | simulated shift | Raw | 6 of 6 | 1.3 | 0.23 | 17% | 100% | 1.2 | 0.5 | 0.52 | 16 |
| One compartment, 8 samples | simulated shift | Standardized, no dose tokens | 6 of 6 | 1.3 | 0.23 | 17% | 100% | 1.2 | 0.5 | 0.52 | 17 |
| One compartment, 8 samples | simulated shift | Standardized, no warm-up | 6 of 6 | 1.3 | 0.22 | 17% | 100% | 1.2 | 0.49 | 0.51 | 18 |
| One compartment, 3 samples | training design | Typical difference | 6 of 6 | 0.8 | 0.17 | 6% | 100% | 1.4 | 0.73 | 0.7 | -0.31 |
| One compartment, 3 samples | training design | Typical, standardized | 6 of 6 | 0.81 | 0.17 | 6% | 100% | 1.4 | 0.73 | 0.7 | -0.31 |
| One compartment, 3 samples | training design | Population-whitened | 6 of 6 | 0.8 | 0.17 | 6% | 100% | 1.4 | 0.73 | 0.7 | -0.31 |
| One compartment, 3 samples | training design | Typical ratio | 6 of 6 | 0.81 | 0.17 | 6% | 100% | 1.4 | 0.73 | 0.7 | -0.3 |
| One compartment, 3 samples | training design | Raw | 6 of 6 | 0.81 | 0.17 | 6% | 100% | 1.4 | 0.73 | 0.7 | -0.3 |
| One compartment, 3 samples | simulated shift | Typical difference | 6 of 6 | 0.48 | 0.2 | 17% | 94% | 1.1 | 0.7 | 0.67 | 1.1 |
| One compartment, 3 samples | simulated shift | Typical, standardized | 6 of 6 | 0.48 | 0.2 | 17% | 94% | 1.1 | 0.7 | 0.67 | 1.1 |
| One compartment, 3 samples | simulated shift | Population-whitened | 6 of 6 | 0.48 | 0.2 | 17% | 94% | 1.1 | 0.7 | 0.67 | 1.1 |
| One compartment, 3 samples | simulated shift | Typical ratio | 6 of 6 | 0.48 | 0.2 | 17% | 94% | 1.1 | 0.7 | 0.67 | 1.1 |
| One compartment, 3 samples | simulated shift | Raw | 6 of 6 | 0.48 | 0.2 | 17% | 94% | 1.1 | 0.7 | 0.67 | 1.1 |
| Two compartments, 8 samples | training design | Typical difference | 6 of 6 | 2.5 | 0.34 | 17% | 94% | 1.7 | 0.59 | 0.56 | 1.9 |
| Two compartments, 8 samples | training design | Typical, standardized | 6 of 6 | 2.5 | 0.34 | 17% | 94% | 1.7 | 0.59 | 0.56 | 1.8 |
| Two compartments, 8 samples | training design | Population-whitened | 6 of 6 | 2.5 | 0.34 | 17% | 94% | 1.7 | 0.59 | 0.56 | 1.9 |
| Two compartments, 8 samples | training design | Typical ratio | 6 of 6 | 2.5 | 0.34 | 17% | 94% | 1.7 | 0.59 | 0.56 | 1.9 |
| Two compartments, 8 samples | training design | Raw | 6 of 6 | 2.5 | 0.34 | 17% | 94% | 1.7 | 0.59 | 0.56 | 1.9 |
| Two compartments, 8 samples | simulated shift | Typical difference | 6 of 6 | 2.5 | 0.33 | 11% | 72% | 1.3 | 0.59 | 0.57 | 5.2 |
| Two compartments, 8 samples | simulated shift | Typical, standardized | 6 of 6 | 2.5 | 0.32 | 11% | 72% | 1.3 | 0.59 | 0.57 | 5.1 |
| Two compartments, 8 samples | simulated shift | Population-whitened | 6 of 6 | 2.5 | 0.33 | 11% | 72% | 1.3 | 0.59 | 0.57 | 5.2 |
| Two compartments, 8 samples | simulated shift | Typical ratio | 6 of 6 | 2.5 | 0.33 | 11% | 72% | 1.3 | 0.59 | 0.57 | 5.2 |
| Two compartments, 8 samples | simulated shift | Raw | 6 of 6 | 2.5 | 0.32 | 11% | 72% | 1.3 | 0.59 | 0.57 | 5.2 |

What the checks caught:

| Cell | New subjects | Input | Bad reads | Escalated | Bad and escalated | Bad forecasts |
|---|---|---|---:|---:|---:|---:|
| One compartment, 8 samples | training design | Typical difference | 6 of 6 | 6 | 6 | 6 of 6 |
| One compartment, 8 samples | training design | Typical, standardized | 6 of 6 | 6 | 6 | 6 of 6 |
| One compartment, 8 samples | training design | Population-whitened | 6 of 6 | 6 | 6 | 6 of 6 |
| One compartment, 8 samples | simulated shift | Typical difference | 6 of 6 | 6 | 6 | 4 of 6 |
| One compartment, 8 samples | simulated shift | Typical, standardized | 6 of 6 | 6 | 6 | 4 of 6 |
| One compartment, 8 samples | simulated shift | Population-whitened | 6 of 6 | 6 | 6 | 4 of 6 |
| One compartment, 3 samples | training design | Typical difference | 6 of 6 | 6 | 6 | 1 of 6 |
| One compartment, 3 samples | training design | Typical, standardized | 6 of 6 | 6 | 6 | 1 of 6 |
| One compartment, 3 samples | training design | Population-whitened | 6 of 6 | 6 | 6 | 1 of 6 |
| One compartment, 3 samples | simulated shift | Typical difference | 6 of 6 | 6 | 6 | 3 of 6 |
| One compartment, 3 samples | simulated shift | Typical, standardized | 6 of 6 | 6 | 6 | 3 of 6 |
| One compartment, 3 samples | simulated shift | Population-whitened | 6 of 6 | 6 | 6 | 3 of 6 |
| Two compartments, 8 samples | training design | Typical difference | 6 of 6 | 6 | 6 | 3 of 6 |
| Two compartments, 8 samples | training design | Typical, standardized | 6 of 6 | 6 | 6 | 3 of 6 |
| Two compartments, 8 samples | training design | Population-whitened | 6 of 6 | 6 | 6 | 3 of 6 |
| Two compartments, 8 samples | simulated shift | Typical difference | 6 of 6 | 6 | 6 | 4 of 6 |
| Two compartments, 8 samples | simulated shift | Typical, standardized | 6 of 6 | 6 | 6 | 4 of 6 |
| Two compartments, 8 samples | simulated shift | Population-whitened | 6 of 6 | 6 | 6 | 4 of 6 |

The fitted populations:

| Cell | Arm | Fitted | Median error of a fixed effect | Median variance over truth | New subjects' -ln L | CPU s |
|---|---|---:|---:|---:|---:|---:|
| One compartment, 8 samples | Laplace (no encoder) | 1 of 1 | 7% | 1.4 | 16.0 | 0.02 |
| One compartment, 8 samples | Typical difference | 1 of 1 | 40% | 1.7 | 29.6 | 0.02 |
| One compartment, 8 samples | Typical, standardized | 1 of 1 | 40% | 1.7 | 29.6 | 0.02 |
| One compartment, 8 samples | Population-whitened | 1 of 1 | 40% | 1.7 | 29.6 | 0.02 |
| One compartment, 8 samples | Typical ratio | 1 of 1 | 40% | 1.7 | 29.6 | 0.02 |
| One compartment, 8 samples | Raw | 1 of 1 | 40% | 1.7 | 29.6 | 0.02 |
| One compartment, 8 samples | Standardized, no dose tokens | 1 of 1 | 40% | 1.7 | 29.6 | 0.02 |
| One compartment, 8 samples | Standardized, no warm-up | 1 of 1 | 40% | 1.6 | 30.1 | 0.02 |
| One compartment, 3 samples | Laplace (no encoder) | 1 of 1 | 9% | 1.4 | 18.6 | 0.05 |
| One compartment, 3 samples | Typical difference | 1 of 1 | 45% | 1.7 | 18.0 | 0.01 |
| One compartment, 3 samples | Typical, standardized | 1 of 1 | 45% | 1.7 | 18.0 | 0.01 |
| One compartment, 3 samples | Population-whitened | 1 of 1 | 45% | 1.7 | 18.0 | 0.01 |
| One compartment, 3 samples | Typical ratio | 1 of 1 | 45% | 1.7 | 18.0 | 0.01 |
| One compartment, 3 samples | Raw | 1 of 1 | 45% | 1.7 | 18.0 | 0.01 |
| Two compartments, 8 samples | Laplace (no encoder) | 1 of 1 | 4% | 1.4 | 39.5 | 0.07 |
| Two compartments, 8 samples | Typical difference | 1 of 1 | 44% | 1.7 | 59.3 | 0.03 |
| Two compartments, 8 samples | Typical, standardized | 1 of 1 | 44% | 1.7 | 59.3 | 0.03 |
| Two compartments, 8 samples | Population-whitened | 1 of 1 | 44% | 1.7 | 59.3 | 0.03 |
| Two compartments, 8 samples | Typical ratio | 1 of 1 | 44% | 1.7 | 59.3 | 0.03 |
| Two compartments, 8 samples | Raw | 1 of 1 | 44% | 1.7 | 59.3 | 0.03 |

The cost of a read:

| Cell | Input | Subjects | Modes, CPU s | Read, CPU s | Verified read, CPU s | Training, CPU s | Subjects before training pays |
|---|---|---:|---:|---:|---:|---:|---:|
| One compartment, 8 samples | Typical difference | 50 | 0.01 | 0 | 0.07 | 0.02 | 100 |
| One compartment, 8 samples | Typical, standardized | 50 | 0.01 | 0 | 0.06 | 0.02 | 100 |
| One compartment, 8 samples | Population-whitened | 50 | 0.01 | 0 | 0.06 | 0.02 | 100 |
| One compartment, 8 samples | Typical ratio | 50 | 0.01 | 0 | 0.07 | 0.02 | 100 |
| One compartment, 8 samples | Raw | 50 | 0.01 | 0 | 0.07 | 0.02 | 100 |
| One compartment, 3 samples | Typical difference | 50 | 0 | 0 | 0.05 | 0.01 | never |
| One compartment, 3 samples | Typical, standardized | 50 | 0 | 0 | 0.05 | 0.01 | never |
| One compartment, 3 samples | Population-whitened | 50 | 0 | 0 | 0.05 | 0.01 | never |
| One compartment, 3 samples | Typical ratio | 50 | 0 | 0 | 0.05 | 0.01 | never |
| One compartment, 3 samples | Raw | 50 | 0 | 0 | 0.05 | 0.01 | never |
| Two compartments, 8 samples | Typical difference | 50 | 0.01 | 0 | 0.15 | 0.03 | 150 |
| Two compartments, 8 samples | Typical, standardized | 50 | 0.01 | 0 | 0.16 | 0.03 | 150 |
| Two compartments, 8 samples | Population-whitened | 50 | 0.01 | 0.01 | 0.16 | 0.03 | never |
| Two compartments, 8 samples | Typical ratio | 50 | 0.01 | 0 | 0.16 | 0.03 | 150 |
| Two compartments, 8 samples | Raw | 50 | 0.01 | 0 | 0.16 | 0.03 | 150 |

Theophylline, a split within one study's twelve subjects, never an external validation:

| Fit | Individual forecast by | Splits | Hidden observations | RMSE, mg/L | Bias, mg/L | 90% band holds |
|---|---|---:|---:|---:|---:|---:|
| Laplace | mode | 1 of 1 | 9 | 0.252 | +0.00 | none |
| Typical difference | mode | 1 of 1 | 9 | 0.468 | +0.22 | none |
| Typical difference | frozen read | 1 of 1 | 9 | 0.453 | -0.05 | 89% |
| Typical, standardized | mode | 1 of 1 | 9 | 0.468 | +0.22 | none |
| Typical, standardized | frozen read | 1 of 1 | 9 | 0.457 | -0.06 | 89% |
| Population-whitened | mode | 1 of 1 | 9 | 0.468 | +0.22 | none |
| Population-whitened | frozen read | 1 of 1 | 9 | 0.453 | -0.05 | 89% |

A feature normalized over the supplied batch is no function of one subject: the same eight residuals move by up to 2.6 as the rest of the batch changes, and one observation read alone is 0 whatever it was.

No arm failed.

![Error of the posterior mean and width against the exact posterior, coverage, and the forecast loss, by input](assets/parallax-smoke.png)
