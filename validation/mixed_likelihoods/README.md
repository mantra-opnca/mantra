# Mixed likelihoods: inflation, hurdles and finite mixtures

Issue #82, stage 5. The `mixed_likelihood` endpoint likelihood combines library distributions and point masses
within one observation model. (It is deliberately not called `mixture`: that name is kept free for population
mixture / latent-class models, which are a different capability. Weight parameters are called *logits*, never
`eta`, because `eta` means the individual random-effect estimates throughout this project.)

- **Value inflation** (zero-inflated Poisson or negative binomial, zero/one-inflated beta): a `point_mass`
  component beside a base distribution. For a count base the base keeps its own mass at the value; for a
  continuous base the density is switched off exactly at an atom, so a mass is never added to a density.
- **Hurdle**: a discrete distribution component with `exclude: [values]`, truncated away from those values and
  renormalised by `1 - sum pmf(v)`, beside a point mass at them.
- **CUB and general finite mixtures**: any library distributions, e.g. `shifted_binomial` beside `discrete_uniform`.

```json
{"kind": "mixed_likelihood", "components": [
  {"kind": "distribution", "family": "poisson", "parameters": {"lambda": {"prediction": {}}}},
  {"kind": "point_mass", "value": 0.0, "weight": {"residual": {"id": "LOGIT_ZERO"}}}]}
```

**Weights.** Exactly one component omits `weight` (the reference, `logit = 0`); the others carry a relative logit,
so `w_k = exp(logit_k) / sum_j exp(logit_j)`. Two components reduce to `pi = expit(logit)`, and K components need no
sum-to-one constraint. A weight is `{"residual": {"id": ...}}` (a `real`-domain residual parameter),
`{"constant": {"value": ...}}`, or `{"linear_in_prediction": {"intercept": ..., "slope": ..., "transform":
"identity" | "log"}}`, where `logit = a + b * pred` (or `a + b * ln(pred)`) so the inflation can rise or fall with
the individual prediction.

**Likelihood.** `-logsumexp_k(ln w_k - nll_k(y))`. A component whose support does not contain the record
contributes zero mass rather than an error, so a gamma component beside a point mass at zero is legal at `y = 0`;
the record is a domain error only when no component supports it. Discrete and continuous distribution components
cannot be mixed (a mass and a density are not comparable), and one residual coordinate cannot feed two components.

**Expected information.** There is no closed-form Fisher weight, so the likelihood declares
`ExpectedInformationSupport::Enumerated` and the exact `E[(d nll / d pred)^2]` is evaluated at run time (below).
Every expected-information consumer and the default `Rtr` optimizer therefore work; nothing falls back to `Lbfgs`.
Continuous mixtures are supported when every component lives on `(0, 1)` or on the positive half line and no atom
lies inside the continuous support; other continuous mixtures declare `Unsupported` and are rejected explicitly by
expected-information consumers.

**Censoring.** A censored record on a mixture is an explicit error naming the likelihood and the direction; it is
never treated as observed or dropped. (A mixture's CDF is the weighted sum of component CDFs, which needs the
incomplete gamma/beta functions for several families; not yet implemented.)

## What is checked, and what each check catches

| check | catches |
|---|---|
| production vs scipy mixtures (`scipy.stats` components, `scipy.special.softmax`) | a mistake shared by production and the in-repo oracle |
| production vs the natural-scale oracle | a wrong weight normaliser, swapped component order, a hurdle that forgets to renormalise, a density added to an atom's mass |
| normalisation | mass counted twice or dropped |
| AD to fourth order vs oracle stencils, wrt prediction and a residual | a weight not differentiated through the log-normaliser, a support branch that drops a derivative |
| exact Fisher weight vs the oracle's expected score squared | a truncated support, a weight that ignores the mixing or the atom |
| reductions (a vanishing weight is the base family; a hurdle equals a zero-inflated model with the zero mass reparametrised; the 3-component softmax) | inflation that leaks mass at zero weight, a hurdle without its renormalisation |
| sampler chi-square / atom fractions with a swapped-weight negative control | a sampler that picks components with the wrong weights |
| recovery fits through the default `Rtr` | a likelihood or Fisher weight wrong in a way that only shows through an optimizer |
| CLI (`crates/mantra-cli/tests/mixed_likelihood_cli.rs`), PharmPy adapter | wire-format and rejection contracts |

Regenerate with `just validation` (the generator is `crates/mantra-fit/examples/mixed_likelihood_evidence.rs`, the
committed scipy grid comes from `validation/scripts/generate_mixed_likelihood_grid.py`, the CLI fixtures from
`validation/scripts/generate_mixed_likelihood_fixtures.py`, and `validation/scripts/plot_mixed_likelihoods.py` writes the figures
and the tables below). The tests behind these tables are `crates/mantra-engine/tests/mixed_likelihood_library.rs`,
`crates/mantra-fit/tests/likelihood_library_recovery.rs` and `crates/mantra-cli/tests/mixed_likelihood_cli.rs`.

## Limits

- The residual block of the `Rtr` metric is the variance-component heuristic used for every non-Gaussian
  family (the derivative of `1 / fisher_weight` in the residual log-coordinate); for a weight logit it is not
  the Fisher information of that coordinate. The fits below converge to the same optimum regardless, but
  the reported standard errors of a weight logit should be read with that in mind.
- The continuous quadrature costs a few hundred likelihood evaluations per record per metric assembly, so
  fits of continuous mixtures are markedly slower than count mixtures (the zero-inflated beta recovery takes
  minutes).
- `mean`/`expected_observation` is `sum_k w_k mean_k`; no variance is provided, so the diagnostics'
  weighted residuals use `1 / fisher_weight` as for every other non-Gaussian family.

<!-- evidence:start -->
### Scenarios

Every scenario is a mixture of library distributions and point masses, evaluated at one prediction with the residual parameters shown. *Weights* are the mixing probabilities `w_k = exp(logit_k) / sum_j exp(logit_j)` in component order (the reference component has `logit = 0`).

| scenario | components | weights | observations |
|---|---|---|---|
| `zero_inflated_poisson` | poisson (reference, logit = 0); point mass at 0 (logit = logit_zero) | 0.668, 0.332 | counts |
| `zero_inflated_negative_binomial` | neg_binomial_2 (reference, logit = 0); point mass at 0 (logit = logit_zero) | 0.599, 0.401 | counts |
| `hurdle_poisson` | poisson excluding [0.0] (reference, logit = 0); point mass at 0 (logit = logit_zero) | 0.426, 0.574 | counts |
| `zero_one_inflated_beta` | beta_proportion (reference, logit = 0); point mass at 0 (logit = logit_zero); point mass at 1 (logit = logit_one) | 0.524, 0.158, 0.318 | (0, 1) plus atoms |
| `zero_inflated_beta_singular` | beta_proportion (reference, logit = 0); point mass at 0 (logit = logit_zero) | 0.646, 0.354 | (0, 1) plus atoms |
| `cub` | shifted_binomial (reference, logit = 0); discrete_uniform (logit = logit_uniform) | 0.711, 0.289 | counts |
| `inflation_rising_with_prediction` | poisson (reference, logit = 0); point mass at 0 (logit = a + b * pred) | 0.637, 0.363 | counts |
| `inflation_log_prediction` | poisson (reference, logit = 0); point mass at 0 (logit = a + b * ln pred) | 0.652, 0.348 | counts |
| `zero_inflated_lognormal` | lognormal (reference, logit = 0); point mass at 0 (logit = logit_zero) | 0.690, 0.310 | positive half line plus atoms |

### Accuracy against scipy and the independent oracle

*nll vs scipy* is the largest relative error of the production `observed_nll` against `-ln` of the scipy mixture probability (scipy.stats components, `scipy.special.softmax` weights) over the scenario's grid (9 committed scenarios); *nll vs oracle* is the same against the natural-scale `mantra-reference` oracle, a plain weighted sum that shares no code with the production log-space `logsumexp`. *mean* compares `expected_observation`. *|total - 1|* sums or integrates the production probability (atoms plus the density between them). Limits: nll and mean `1.0e-10`, normalisation `1.0e-04`.

| scenario | nll vs scipy | nll vs oracle | mean vs scipy | mean vs oracle | \|total - 1\| |
|---|--:|--:|--:|--:|--:|
| `zero_inflated_poisson` | 1.0e-15 | 3.0e-16 | 0 | 0 | 5.6e-16 |
| `zero_inflated_negative_binomial` | 2.4e-15 | 3.3e-16 | 4.5e-16 | 0 | 2.2e-16 |
| `hurdle_poisson` | 9.4e-16 | 2.1e-16 | 2.0e-16 | 2.0e-16 | 2.2e-16 |
| `zero_one_inflated_beta` | 2.3e-15 | 1.9e-16 | 1.1e-16 | 0 | 1.8e-15 |
| `zero_inflated_beta_singular` | 1.3e-15 | 6.7e-16 | 0 | 0 | 7.3e-11 |
| `cub` | 2.5e-15 | 2.1e-15 | 0 | 0 | 1.2e-15 |
| `inflation_rising_with_prediction` | 9.7e-16 | 3.9e-16 | 0 | 0 | 2.2e-16 |
| `inflation_log_prediction` | 1.1e-15 | 2.0e-16 | 0 | 0 | 1.1e-16 |
| `zero_inflated_lognormal` | 4.2e-16 | 3.6e-16 | 0 | 0 | 7.8e-16 |

### Derivatives through fourth order

Largest relative error of the AD value and derivatives (orders 0 to 4) against Richardson-extrapolated central stencils of the oracle, differentiating with respect to the prediction and to the named residual coordinate (a weight logit, a dispersion or a scale). Limits by order: 1.0e-09, 1.0e-05, 1.0e-04, 2.0e-03, 1.0e-02.

| scenario | wrt | order 0 | order 1 | order 2 | order 3 | order 4 |
|---|---|--:|--:|--:|--:|--:|
| `zero_inflated_poisson` | prediction | 2.8e-16 | 1.1e-09 | 4.1e-09 | 1.2e-08 | 2.7e-07 |
| | `logit_zero` | 2.8e-16 | 4.1e-11 | 1.6e-11 | 6.7e-10 | 6.2e-07 |
| `zero_inflated_negative_binomial` | prediction | 2.2e-16 | 4.5e-10 | 1.1e-10 | 1.5e-08 | 4.3e-07 |
| | `phi` | 2.2e-16 | 4.5e-12 | 2.0e-10 | 1.9e-08 | 9.0e-06 |
| `hurdle_poisson` | prediction | 2.1e-16 | 8.5e-10 | 1.3e-10 | 4.2e-09 | 7.0e-07 |
| | `logit_zero` | 2.1e-16 | 2.4e-11 | 3.8e-11 | 2.9e-09 | 8.6e-07 |
| `zero_one_inflated_beta` | prediction | 1.9e-16 | 9.6e-10 | 4.0e-10 | 1.5e-08 | 1.2e-06 |
| | `logit_one` | 1.9e-16 | 4.2e-11 | 6.0e-12 | 4.7e-10 | 3.5e-07 |
| `zero_inflated_beta_singular` | prediction | 6.7e-16 | 2.5e-10 | 1.9e-10 | 7.4e-09 | 5.6e-06 |
| | `kappa` | 6.7e-16 | 9.5e-13 | 6.4e-11 | 1.8e-09 | 2.7e-06 |
| `cub` | prediction | 2.1e-15 | 2.3e-09 | 1.9e-09 | 4.8e-08 | 2.7e-07 |
| | `logit_uniform` | 2.1e-15 | 4.2e-11 | 8.9e-12 | 3.6e-10 | 1.8e-07 |
| `inflation_rising_with_prediction` | prediction | 3.9e-16 | 1.8e-09 | 3.6e-09 | 1.1e-07 | 2.8e-07 |
| | `b` | 3.9e-16 | 6.0e-11 | 4.2e-11 | 2.2e-09 | 1.9e-06 |
| `inflation_log_prediction` | prediction | 2.0e-16 | 1.0e-10 | 8.8e-11 | 2.0e-09 | 2.6e-06 |
| | `a` | 2.0e-16 | 4.0e-11 | 1.3e-11 | 8.1e-10 | 1.6e-06 |
| `zero_inflated_lognormal` | prediction | 3.6e-16 | 1.8e-14 | 7.8e-12 | 1.1e-09 | 3.8e-07 |
| | `sigma` | 3.6e-16 | 1.3e-06 | 7.9e-07 | 2.2e-05 | 6.1e-05 |

### Expected information and the Fisher weight

A mixture has no closed-form Fisher weight, so the production likelihood declares `ExpectedInformationSupport::Enumerated`: `E[(d nll / d pred)^2]` is evaluated **exactly at run time**, by summing over the count support until the remaining mass is below `1e-12`, or by adaptive trapezoid quadrature (after a logistic or log change of variable, with an exponential tail correction where the density is singular at an end) plus the atoms' mass times squared score. The quadrature also integrates the probability and refuses a result whose total mass is not one. This is the weight every expected-information consumer and the default `Rtr` metric use. It is checked here against an independent evaluation: the oracle probability's central-difference score, summed or integrated on the natural scale. Limit `1.0e-06`.

| scenario | production weight | oracle weight | relative error |
|---|--:|--:|--:|
| `zero_inflated_poisson` | 1.88045 | 1.88045 | 1.0e-10 |
| `zero_inflated_negative_binomial` | 1.22141 | 1.22141 | 3.7e-10 |
| `hurdle_poisson` | 0.854282 | 0.854282 | 2.3e-10 |
| `zero_one_inflated_beta` | 0.907636 | 0.907636 | 1.4e-11 |
| `zero_inflated_beta_singular` | 0.722893 | 0.722893 | 1.7e-10 |
| `cub` | 0.373479 | 0.373479 | 1.3e-11 |
| `inflation_rising_with_prediction` | 1.60977 | 1.60977 | 6.0e-11 |
| `inflation_log_prediction` | 0.190985 | 0.190985 | 2.0e-11 |
| `zero_inflated_lognormal` | 1.9166 | 1.9166 | 2.1e-12 |

### Sampler

200,000 draws per scenario through the production simulation path (one uniform picks the component by its weight, then the component is drawn; a hurdle redraws until it leaves the excluded values). Counts use a Pearson chi-square against the oracle pmf, normalised to `chi-square / (df + 6 sqrt(2 df))` with limit 1; continuous-plus-atom mixtures use the largest standardised deviation of the atom fractions and the sample mean, limit 5. The *negative control* is the same statistic for draws from the mixture with every weight logit negated, and must exceed the limit, showing the check can see swapped weights.

| scenario | statistic | value | limit | negative control |
|---|---|--:|--:|--:|
| `zero_inflated_poisson` | chi-square / (df + 6 sqrt(2 df)) | 0.263 | 1 | 2197 |
| `zero_inflated_negative_binomial` | chi-square / (df + 6 sqrt(2 df)) | 0.344 | 1 | 428.5 |
| `hurdle_poisson` | chi-square / (df + 6 sqrt(2 df)) | 0.209 | 1 | 485.1 |
| `zero_one_inflated_beta` | max |z| of atom fractions and mean | 1.580 | 5 | 490.1 |
| `zero_inflated_beta_singular` | max |z| of atom fractions and mean | 1.924 | 5 | 272.8 |
| `cub` | chi-square / (df + 6 sqrt(2 df)) | 0.213 | 1 | 1478 |
| `inflation_rising_with_prediction` | chi-square / (df + 6 sqrt(2 df)) | 0.232 | 1 | 1387 |
| `inflation_log_prediction` | chi-square / (df + 6 sqrt(2 df)) | 0.200 | 1 | 1714 |
| `zero_inflated_lognormal` | max |z| of atom fractions and mean | 2.130 | 5 | 367 |

### Parameter recovery through the default `Rtr`

Each row simulates 9 independent datasets (60 subjects, 360 observations each) from the exact sampler at the true parameters, then refits from a perturbed start with the default `Rtr` (structural parameters start 1.3x and 0.8x off). *Converged* counts fits meeting the strict `1e-5` gradient certificate; every fit ended below a gradient norm of `2e-05`. The median must be within 35% of the truth.

| scenario | parameter | truth | start | median estimate | IQR | converged |
|---|---|--:|--:|--:|---|:-:|
| zero_inflated_poisson (structural zeros) | `LOGIT_ZERO` | -0.7 | 0.6 | -0.741 (-5.8%) | -0.786 to -0.674 | 9/9 |
| hurdle_poisson (zero part and positive part) | `LOGIT_ZERO` | 0.8 | -0.5 | 0.769 (-3.9%) | 0.718 to 0.834 | 9/9 |
| cub (shifted binomial + uniform ratings) | `LOGIT_UNIFORM` | -0.9 | 0.5 | -0.873 (+3.0%) | -1.07 to -0.676 | 9/9 |
| zero_inflated_beta (proportions with exact zeros) | `KAPPA` | 40 | 15 | 41.7 (+4.3%) | 40 to 43 | 9/9 |
| zero_inflated_beta (proportions with exact zeros) | `LOGIT_ZERO` | -0.5 | 0.7 | -0.487 (+2.6%) | -0.559 to -0.44 | 9/9 |
| inflation falling with the prediction (a + b * pred) | `A` | 0.5 | -0.5 | 0.529 (+5.9%) | 0.412 to 0.754 | 9/9 |
| inflation falling with the prediction (a + b * pred) | `B` | -0.3 | 0.1 | -0.328 (-9.3%) | -0.337 to -0.282 | 9/9 |

### Figures

![Probabilities](assets/mixed-likelihoods-probabilities.png)

![Accuracy](assets/mixed-likelihoods-errors.png)

![Fisher weight](assets/mixed-likelihoods-fisher.png)

![Parameter recovery](assets/mixed-likelihoods-recovery.png)
<!-- evidence:end -->
