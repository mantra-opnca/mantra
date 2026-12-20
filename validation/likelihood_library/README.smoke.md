# Built-in distribution library

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just likelihood-library-evidence-full`; a smoke run never writes it.

<!-- evidence:start -->
### Family coverage matrix

One row per family, Stan names and parametrisation (`weibull_ph`, `gompertz` and `log_logistic` are MANTRA additions for time-to-event data). *Censoring* = a closed-form CDF, so left (BLQ), right and interval-censored records are all scored; families without one reject a censored record of any direction explicitly. *Fisher weight* lists the prediction-bound parameters with a closed-form weight (any other parameter is declared `Unsupported`, never given a default).

| family | parameters | support | censoring (L/R/I) | mean | Fisher weight for | sampler |
|---|---|---|:-:|:-:|---|---|
| `normal` | mu, sigma | real line | all three | yes | mu, sigma | Box-Muller normal |
| `student_t` | nu, mu, sigma | real line | all three | yes | mu | normal / sqrt(chi-square / nu) |
| `cauchy` | mu, sigma | real line | all three | none | mu | inverse CDF |
| `double_exponential` | mu, sigma | real line | all three | yes | mu | inverse CDF |
| `logistic` | mu, sigma | real line | all three | yes | mu | inverse CDF |
| `gumbel` | mu, beta | real line | all three | yes | mu | inverse CDF |
| `skew_normal` | xi, omega, alpha | real line | all three | yes | none | Azzalini construction |
| `lognormal` | mu, sigma | y > 0 | all three | yes | mu, sigma | Box-Muller normal |
| `gamma` | alpha, beta | y > 0 | all three | yes | beta | Marsaglia-Tsang gamma |
| `gamma_mean` | mu, alpha | y > 0 | all three | yes | mu | Marsaglia-Tsang gamma |
| `inv_gamma` | alpha, beta | y > 0 | all three | none | beta | Marsaglia-Tsang gamma |
| `chi_square` | nu | y > 0 | all three | yes | nu | Marsaglia-Tsang gamma |
| `exponential` | beta | y >= 0 | all three | yes | beta | inverse CDF |
| `weibull` | alpha, sigma | y > 0 | all three | yes | sigma | inverse CDF |
| `weibull_ph` | lambda, k | y > 0 | all three | yes | lambda | inverse CDF |
| `gompertz` | lambda, gamma | y > 0 | all three | none | lambda | inverse CDF |
| `log_logistic` | alpha, beta | y > 0 | all three | none | alpha | inverse CDF |
| `frechet` | alpha, sigma | y > 0 | all three | none | sigma | inverse CDF |
| `rayleigh` | sigma | y > 0 | all three | yes | sigma | inverse CDF |
| `pareto` | y_min, alpha | y >= y_min | all three | none | alpha | inverse CDF |
| `beta` | alpha, beta | 0 < y < 1 | all three | yes | alpha, beta | gamma ratio |
| `beta_proportion` | mu, kappa | 0 < y < 1 | all three | yes | mu | gamma ratio |
| `poisson` | lambda | integer y >= 0 | all three | yes | lambda | Knuth / Ahrens-Dieter gamma splitting |
| `neg_binomial_2` | mu, phi | integer y >= 0 | all three | yes | mu | gamma-Poisson mixture |
| `binomial` | n, theta | integer 0 <= y <= n | all three | yes | theta | Knuth beta splitting |
| `bernoulli` | theta | y in {0, 1} | all three | yes | theta | uniform inversion |
| `beta_binomial` | n, alpha, beta | integer 0 <= y <= n | all three | yes | none | beta-binomial mixture |
| `geometric` | p | integer y >= 0 | all three | yes | p | inverse CDF |
| `shifted_binomial` | n, theta | integer 1 <= y <= n + 1 | all three | yes | theta | 1 + Knuth beta splitting |
| `discrete_uniform` | lower, upper | integer lower <= y <= upper | all three | yes | none | uniform inversion |
| `ordered_logistic` | eta, c1, d2, d3 | integer 1 <= y <= K | all three | yes | none | latent logistic + cutpoints |

### Accuracy against scipy, the independent oracle and quadrature

Largest error over each family's scipy cases (44 cases in all). *nll* is the negative log-density/mass; *left*, *right* and *interval* the censored contributions `-ln P(Y < lloq)`, `-ln P(Y > uloq)` and `-ln P(lloq < Y < uloq)`; *AD dk* the exact AD derivative of order k with respect to the prediction against Richardson-extrapolated stencils of the oracle; *norm.* is `|integral - 1|`; *Fisher* the closed-form weight against `E[score^2]` by quadrature; *sampler* the goodness-of-fit statistic divided by its pass limit (25,000 draws; below 1 passes).

| family | nll vs scipy | nll vs oracle | left vs scipy | right vs scipy | interval vs scipy | mean vs scipy | AD d1 | AD d2 | AD d3 | AD d4 | norm. | Fisher | sampler |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| `normal` | 1.4e-16 | 1.4e-16 | 4.9e-16 | 4.5e-16 | 6.8e-16 | 0 | 1.2e-14 | 1.6e-11 | 1.9e-11 | 5.9e-07 | 1.8e-15 | 2.4e-08 | 0.24 |
| `student_t` | 7.1e-15 | 6.9e-15 | 1.6e-14 | 1.6e-14 | 2.0e-14 | 0 | 1.4e-10 | 1.1e-10 | 3.0e-09 | 1.2e-06 | 3.9e-12 | 1.5e-09 | 0.38 |
| `cauchy` | 1.8e-16 | 1.9e-16 | 1.3e-16 | 4.7e-16 | 6.2e-16 | n/a | 1.0e-10 | 5.3e-11 | 7.7e-10 | 6.2e-07 | 5.1e-04 | 2.5e-10 | 0.27 |
| `double_exponential` | 2.0e-16 | 1.8e-16 | 1.2e-16 | 0 | 4.4e-16 | 0 | 7.0e-14 | 1.2e-11 | 2.4e-09 | 2.4e-07 | 5.4e-07 | 5.4e-07 | 0.52 |
| `logistic` | 1.2e-16 | 1.7e-16 | 8.7e-17 | 8.7e-17 | 1.8e-16 | 0 | 3.0e-11 | 8.5e-12 | 1.5e-09 | 1.9e-07 | 7.3e-15 | 1.1e-10 | 0.35 |
| `gumbel` | 1.4e-16 | 1.4e-16 | 1.7e-18 | 2.0e-16 | 1.1e-15 | 0 | 1.0e-10 | 2.4e-11 | 1.4e-09 | 3.6e-07 | 3.8e-15 | 8.7e-10 | 0.46 |
| `skew_normal` | 5.0e-16 | 7.9e-16 | 1.9e-14 | 4.8e-14 | 2.6e-15 | 5.6e-17 | 3.4e-07 | 1.6e-06 | 2.6e-06 | 2.5e-05 | 2.9e-15 | n/a | 0.33 |
| `lognormal` | 3.4e-16 | 1.1e-16 | 5.4e-16 | 2.8e-16 | 1.1e-15 | 0 | 1.7e-14 | 2.4e-12 | 2.1e-09 | 5.3e-07 | 8.9e-16 | 1.1e-07 | 0.38 |
| `gamma` | 1.9e-15 | 2.2e-15 | 1.7e-15 | 2.5e-15 | 3.7e-15 | 1.1e-16 | 2.5e-09 | 1.1e-09 | 4.8e-09 | 1.8e-07 | 7.0e-13 | 3.3e-09 | 0.38 |
| `gamma_mean` | 5.8e-16 | 7.1e-16 | 1.1e-15 | 2.2e-15 | 2.4e-15 | 0 | 1.6e-09 | 1.1e-10 | 1.1e-09 | 3.5e-07 | 9.3e-15 | 3.3e-09 | 0.32 |
| `inv_gamma` | 2.3e-16 | 5.9e-16 | 5.6e-16 | 4.6e-16 | 7.8e-16 | n/a | 2.2e-09 | 1.3e-09 | 6.0e-09 | 1.4e-08 | 5.6e-16 | 3.3e-09 | 0.38 |
| `chi_square` | 5.6e-16 | 9.2e-16 | 1.1e-15 | 2.4e-15 | 4.4e-15 | 0 | 2.6e-09 | 9.0e-10 | 4.5e-09 | 1.8e-07 | 5.1e-14 | 3.3e-09 | 0.58 |
| `exponential` | 1.8e-16 | 0 | 2.2e-16 | 1.9e-16 | 1.2e-15 | 0 | 6.1e-10 | 1.1e-10 | 1.5e-09 | 4.7e-08 | 6.4e-15 | 3.3e-09 | 0.36 |
| `weibull` | 2.1e-16 | 2.2e-16 | 2.2e-16 | 2.0e-16 | 3.3e-16 | 2.3e-16 | 5.5e-08 | 1.9e-08 | 2.7e-07 | 2.1e-07 | 5.1e-15 | 9.6e-09 | 0.22 |
| `weibull_ph` | 4.4e-16 | 2.4e-16 | 3.7e-16 | 2.0e-16 | 3.3e-15 | 9.8e-16 | 6.5e-10 | 1.1e-10 | 1.3e-09 | 2.0e-07 | 6.1e-13 | 3.3e-09 | 0.23 |
| `gompertz` | 5.4e-16 | 2.4e-16 | 1.7e-16 | 6.1e-16 | 5.2e-15 | n/a | 4.7e-10 | 1.1e-10 | 1.4e-09 | 2.5e-07 | 1.0e-14 | 3.3e-09 | 0.35 |
| `log_logistic` | 6.9e-16 | 4.2e-16 | 1.9e-16 | 5.3e-16 | 1.3e-15 | n/a | 2.4e-08 | 2.8e-09 | 5.0e-07 | 4.5e-07 | 1.3e-14 | 6.8e-09 | 0.32 |
| `frechet` | 5.3e-16 | 4.2e-16 | 5.6e-17 | 1.9e-16 | 2.5e-16 | n/a | 2.9e-07 | 1.5e-07 | 2.0e-06 | 1.4e-06 | 0 | 1.9e-08 | 0.22 |
| `rayleigh` | 2.2e-16 | 2.1e-16 | 1.1e-16 | 1.9e-16 | 2.2e-16 | 0 | 1.3e-08 | 1.8e-09 | 1.6e-08 | 5.8e-07 | 3.1e-15 | 2.4e-08 | 0.27 |
| `pareto` | 3.6e-16 | 3.6e-16 | 1.1e-16 | 2.2e-16 | 2.1e-15 | n/a | 6.6e-10 | 1.1e-10 | 1.1e-09 | 5.0e-08 | 5.5e-06 | 1.7e-05 | 0.44 |
| `beta` | 1.7e-15 | 2.2e-15 | 3.0e-15 | 2.4e-15 | 4.5e-15 | 0 | 6.5e-10 | 1.2e-10 | 1.0e-09 | 1.2e-06 | 6.3e-13 | 3.3e-09 | 0.29 |
| `beta_proportion` | 2.7e-15 | 4.2e-15 | 4.1e-15 | 5.6e-15 | 4.6e-15 | 5.6e-17 | 1.0e-09 | 3.5e-10 | 1.5e-08 | 6.9e-07 | 7.5e-15 | 1.2e-09 | 0.29 |
| `poisson` | 1.3e-14 | 1.5e-14 | 3.1e-14 | 2.9e-14 | 4.7e-14 | 0 | 1.4e-08 | 1.2e-10 | 1.6e-09 | 2.5e-07 | 1.0e-14 | 1.7e-10 | 0.67 |
| `neg_binomial_2` | 2.8e-15 | 5.6e-15 | 5.0e-15 | 4.5e-15 | 8.9e-15 | 7.4e-16 | 4.9e-10 | 1.1e-10 | 6.0e-09 | 7.4e-07 | 2.2e-16 | 3.9e-09 | 0.49 |
| `binomial` | 6.7e-15 | 5.4e-15 | 4.1e-15 | 5.6e-15 | 6.2e-15 | 0 | 3.9e-10 | 4.9e-11 | 5.7e-09 | 1.4e-06 | 5.9e-15 | 4.1e-08 | 0.16 |
| `bernoulli` | 0 | 0 | 0 | 0 | n/a | 0 | 4.3e-11 | 1.9e-12 | 6.5e-10 | 6.2e-08 | 1.1e-16 | 5.6e-08 | 0.16 |
| `beta_binomial` | 4.9e-15 | 5.3e-15 | 7.6e-15 | 2.1e-14 | 5.9e-15 | 1.2e-16 | 3.3e-10 | 1.8e-10 | 6.6e-09 | 2.6e-06 | 4.2e-15 | n/a | 0.22 |
| `geometric` | 4.0e-16 | 2.0e-16 | 1.7e-16 | 2.0e-16 | 9.0e-16 | 0 | 2.9e-10 | 2.2e-11 | 4.9e-09 | 7.6e-07 | 0 | 1.3e-08 | 0.35 |
| `shifted_binomial` | 2.3e-15 | 2.1e-15 | 2.1e-15 | 2.6e-15 | 2.8e-15 | 0 | 1.8e-10 | 8.3e-11 | 3.4e-09 | 4.0e-07 | 2.0e-15 | 3.2e-08 | 0.14 |
| `discrete_uniform` | 0 | 0 | 0 | 1.4e-16 | 0 | 0 | n/a | n/a | n/a | n/a | 0 | n/a | 0.16 |
| `ordered_logistic` | 2.1e-16 | 0 | 5.6e-17 | 2.1e-16 | 1.1e-16 | 3.3e-16 | 3.9e-11 | 1.4e-11 | 3.7e-11 | 1.0e-07 | 0 | n/a | 0.00 |

### Parameter recovery through the production optimizers

Each row simulates 2 independent datasets (60 subjects, 360 observations each) from the exact family sampler at the true parameters, then refits from the perturbed start with the named optimizer. *Converged* counts fits meeting the strict `1e-5` gradient certificate; every fit ended below a gradient norm of `6e-04` (the flat Student-t and beta likelihoods do not always meet the strict certificate within the iteration budget; those fits stay in the median).

| scenario | parameter | optimizer | truth | start | median estimate | IQR | converged |
|---|---|---|--:|--:|--:|---|:-:|
| gamma_mean (constant-CV concentrations) | `SHAPE` | Rtr | 25 | 12 | 27.1 (+8.5%) | 25 to 27.1 | 2/2 |
| student_t (heavy-tailed residuals) | `NU` | Rtr | 5 | 12 | 12.2 (+144.8%) | 6.33 to 12.2 | 2/2 |
| student_t (heavy-tailed residuals) | `SCALE` | Rtr | 0.25 | 0.6 | 0.297 (+18.8%) | 0.249 to 0.297 | 2/2 |
| neg_binomial_2 (overdispersed counts) | `PHI` | Rtr | 6 | 2.5 | 7.27 (+21.1%) | 5.88 to 7.27 | 2/2 |
| beta_proportion (bounded responses) | `KAPPA` | Lbfgs | 40 | 15 | 46.2 (+15.5%) | 40.1 to 46.2 | 2/2 |
| skew_normal (skewed continuous responses) | `OMEGA_SN` | Lbfgs | 0.3 | 0.7 | 0.313 (+4.4%) | 0.28 to 0.313 | 2/2 |

### Figures

![Production density against scipy](assets/likelihood-library-densities-smoke.png)

![Error heat map](assets/likelihood-library-errors-smoke.png)

![Sampler histograms](assets/likelihood-library-samplers-smoke.png)

![Parameter recovery](assets/likelihood-library-recovery-smoke.png)
<!-- evidence:end -->

<!-- evidence-tier: smoke -->
