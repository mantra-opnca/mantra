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
