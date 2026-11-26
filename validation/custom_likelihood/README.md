# Custom & Convenience Observation Likelihood Validation

This directory provides validation evidence, independent oracles, step-size error grids, and performance benchmarks for MANTRA's general custom observation likelihood framework (Issue #15) and its convenience models (Poisson, Negative Binomial, Bernoulli Logit, Exponential Time-to-Event).

## Mathematical Formulation

MANTRA's likelihood architecture generalizes beyond Gaussian additive/proportional/combined models to arbitrary user-specified and non-Gaussian distribution families, while preserving exact forward-mode automatic differentiation (AD) end-to-end.

### 1. General Custom Observation Likelihood

A custom observation likelihood is specified by:
- A set of named residual parameters $\boldsymbol{\sigma} = [\sigma_1, \dots, \sigma_r]^T \in \mathbb{R}^r$ (e.g., dispersion, shape, scale), parameterized internally on the log-positive chart $\boldsymbol{\psi} = \ln \boldsymbol{\sigma}$.
- An observed record negative log-likelihood expression $\ell_{\text{obs}}(\text{pred}, \text{obs}, \text{lloq}, \boldsymbol{\sigma})$.
- Optional censored record negative log-likelihood expressions, one per censoring direction (issue #82): left $\ell_{\text{cens}}(\text{pred}, \text{lloq}, \boldsymbol{\sigma})$ (`y < lloq`), right $\ell_{\text{rcens}}(\text{pred}, \text{uloq}, \boldsymbol{\sigma})$ (`y > uloq`) and interval $\ell_{\text{icens}}(\text{pred}, \text{lloq}, \text{uloq}, \boldsymbol{\sigma})$. The Exponential TTE censored record is right-censored at `uloq`, contributing $h \cdot t$.
- An optional closed-form Fisher weight $w(\text{pred}, \boldsymbol{\sigma}) = \mathbb{E}\left[ \left(\frac{\partial \ell}{\partial \text{pred}}\right)^2 \right]$ for expected Fisher Information calculations.

The expression grammar strictly enforces domain constraints: observation, prediction, LLOQ, and ULOQ leaves are legal exclusively inside likelihood expressions and rejected in structural parameter/covariate expressions. Random effect and state leaves are prohibited inside likelihood expressions.

### 2. Built-in Convenience Likelihood Formulations

MANTRA compiles convenience likelihoods down to exact custom expression trees at compile time:

| Likelihood | Type | Parameters | Observed NLL $\ell_{\text{obs}}$ | Expected Observation $\mathbb{E}[Y]$ | Fisher Weight $w$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Poisson** | Count | None ($r=0$) | $\lambda - y \ln \lambda + \ln \Gamma(y + 1)$ | $\lambda = \text{pred}$ (continuous count) | $1 / \lambda$ |
| **Negative Binomial** | Overdispersed Count | $\alpha$ ($r=1$) | $-\ln \Gamma(y + r) + \ln \Gamma(y+1) + \ln \Gamma(r) + (y+r)\ln(1+\alpha\mu) - y\ln(\alpha\mu)$ ($r = 1/\alpha$) | $\mu = \text{pred}$ (continuous count) | $1 / (\mu (1 + \alpha \mu))$ |
| **Bernoulli Logit** | Binary | None ($r=0$) | $\text{softplus}(\eta_{\text{pred}}) - y \eta_{\text{pred}} = \ln(1 + e^{\eta_{\text{pred}}}) - y \eta_{\text{pred}}$ | $\text{expit}(\text{pred}) = \frac{1}{1 + e^{-\text{pred}}}$ (probability $\in (0,1)$) | $p(1 - p)$ |
| **Exponential TTE** | Time-to-Event | None ($r=0$) | $h \cdot t - \ln h$ | $1 / h = 1 / \text{pred}$ (mean survival time) | $1 / h^2$ |

### 3. Expected Observation Diagnostics (`PRED` & `IPRED`)

Most non-linear mixed effects tools lack first-class `PRED` and `IPRED` diagnostics for non-Gaussian likelihoods, or inappropriately force them to be rounded/integer-cast for discrete data or unbounded logits for binary endpoints. In MANTRA:
- **`PRED`** is the population expected observation without random effects: $\mathbb{E}[Y \mid \boldsymbol{\theta}, \boldsymbol{\eta} = \mathbf{0}]$.
- **`IPRED`** is the individual expected observation evaluated at Empirical Bayes estimates / conditional mode: $\mathbb{E}[Y \mid \boldsymbol{\theta}, \boldsymbol{\eta} = \hat{\boldsymbol{\eta}}_i]$.
- Both quantities are continuous real-valued expected values ($\mathbb{E}[Y] \in \mathbb{R}$):
  - **Count endpoints (Poisson, Negative Binomial)**: $\mathbb{E}[Y] = \lambda \in \mathbb{R}_{>0}$ (continuous rate/mean, not coerced to an integer).
  - **Binary endpoints (Bernoulli Logit)**: $\mathbb{E}[Y] = \text{expit}(\text{pred}) \in (0, 1)$ (continuous probability, not an unbounded logit or 0/1).
  - **Time-to-Event (Exponential TTE)**: $\mathbb{E}[T] = 1 / h \in \mathbb{R}_{>0}$ (mean survival time).
- **Residuals & Sensitivities**: Residuals are exact continuous differences:
  $$\text{RES} = y - \text{PRED}, \quad \text{IRES} = y - \text{IPRED}$$
  FOCE residual calculations and Pearson-weighted residuals propagate the sensitivity chain rule via exact forward AD:
  $$J_i = \frac{\partial \mathbb{E}[Y]}{\partial \text{pred}} \cdot \frac{\partial \text{pred}}{\partial \boldsymbol{\eta}}$$
  $$\text{WRES} = \frac{y - \text{PRED}}{\sqrt{\text{Var}(Y \mid \text{PRED})}}, \quad \text{IWRES} = \frac{y - \text{IPRED}}{\sqrt{\text{Var}(Y \mid \text{IPRED})}}$$

---

## Exact Derivative Hierarchy (Zero Finite Differencing)

MANTRA propagates exact derivatives across all orders without numerical finite differencing:

1. **Record-Level Prediction Derivatives**: Evaluated via 1-dimensional `SecondOrderDual`:
   $$\nabla_{\text{pred}} \ell = \left[ \frac{\partial \ell}{\partial \text{pred}}, \frac{\partial^2 \ell}{\partial \text{pred}^2} \right]$$
2. **Joint Record Derivatives**: Evaluated via $(1 + r)$-dimensional `SecondOrderDual`:
   $$\nabla_{[\text{pred}, \boldsymbol{\sigma}]} \ell, \quad \nabla^2_{[\text{pred}, \boldsymbol{\sigma}]} \ell$$
3. **Full Joint Population Derivatives**: Propagated through `HigherOrderDual` over the joint parameter space $[\boldsymbol{\theta}_{\text{fixed}}; \boldsymbol{\psi}_{\text{residual}}; \boldsymbol{\eta}]$, computing exact 1st, 2nd, 3rd, and 4th order derivative tensors through the Laplace approximation log-determinant $\frac{1}{2} \ln |\boldsymbol{H}|$.

---

## Independent Oracle Validation

Validation uses an algorithmically independent clean-room suite in `crates/mantra-reference::likelihood`:
- Independent Lanczos approximation for $\ln \Gamma(z)$ (clean-room 15-coefficient expansion).
- Exact closed-form analytical oracles for Poisson, Negative Binomial, Bernoulli Logit, and Exponential TTE up to order 4.
- 5-point stencil central-difference oracles for numerical verification.

<!-- oracle-agreement:start -->
| Check | Oracle | Max abs error |
|---|---|---:|
| Poisson, derivatives to order 4 | closed form | 4.44e-15 |
| Negative binomial, derivatives | closed form | 6.94e-17 |
| Negative binomial, joint gradient | central differences | 2.76e-10 |
| Negative binomial, joint Hessian | central differences | 1.13e-06 |
| Bernoulli logit, derivatives | closed form | 4.44e-16 |
| Exponential TTE, uncensored | closed form | 3.64e-12 |
| Exponential TTE, right-censored | closed form | 0.00e+00 |
| Poisson subject, conditional-mode gradient | central differences | 1.49e-10 |
| Poisson subject, conditional-mode Hessian | central differences | 4.76e-05 |

Every closed-form comparison agrees to within 3.64e-12 (status `passed`). The central-difference rows are limited by the finite-difference oracle, not by the derivatives under test (section 1 of the visual evidence shows the error of that oracle against its step size).
<!-- oracle-agreement:end -->

---

## Visual Diagnostic Evidence

### 1. Step-Size Error Grid & Quadratic Convergence

![Step-Size Error Grid](assets/custom-likelihood-step-size-error-grid.png)

<!-- step-grid:start -->
| step h | d1 error | d2 error | d3 error | d4 error |
|---|---:|---:|---:|---:|
| 1e-02 | 9.15e-09 | 4.35e-09 | 5.60e-05 | 5.33e-05 |
| 1e-03 | 9.36e-13 | 1.03e-10 | 5.64e-07 | 1.83e-05 |
| 1e-04 | 7.24e-13 | 5.87e-09 | 1.45e-05 | 1.01e-01 |
| 1e-05 | 1.15e-11 | 9.94e-07 | 1.05e-02 | 1.78e+03 |
| 1e-06 | 4.11e-11 | 1.44e-04 | 1.05e+01 | 2.96e+07 |
| 1e-07 | 8.24e-10 | 9.41e-03 | 1.04e+04 | 1.78e+11 |
| 1e-08 | 1.89e-10 | 2.96e-01 | 1.87e-01 | 2.07e+15 |

Finite differences of a Poisson record (`poisson`, lambda = 3.5, y = 4) against the exact derivatives: the fourth-derivative error is smallest at h = 1e-03 (1.83e-05) and exceeds $10^7$ from h = 1e-06 down (2.07e+15 at h = 1e-08), the roundoff explosion of higher-order finite differences. For the subject conditional-mode gradient of `one_compartment_poisson`, the error falls by a factor of 46 to 100 per decade of h from 6.89e-05 at h = 1e-02 to 1.49e-10 at h = 1e-05 (quadratic convergence), and then rises again; the Hessian error is smallest at h = 1e-04 (4.69e-07). Production forward-mode AD has no step size; its errors against closed forms are in the oracle table above.
<!-- step-grid:end -->

### 2. Accuracy & Performance Summary

![Accuracy & Performance](assets/custom-likelihood-accuracy-performance.png)

<!-- performance:start -->
- **Record Throughput**: scalar NLL evaluates at **12.2 million evaluations/second** (82.0 ns/eval). Second-order AD evaluates at **1.9 million evals/second** (527.1 ns/eval). Fourth-order AD (all of $d_1$..$d_4$) evaluates at **1.02 million evals/second** (0.981 µs/eval). A five-point finite-difference record derivative costs 431.9 ns/eval.
- **Subject Conditional-Mode Solve**: exact AD computes the conditional-mode gradient and Hessian in **7.10 µs/eval**, running **12.20x faster** than central finite differences (86.59 µs/eval) while delivering exact, noise-free derivatives.
<!-- performance:end -->

---

## Reproducing Validation

To re-run all custom likelihood validation tests, error grids, and benchmarks:

```bash
# Run independent oracle verification across all formulations
cargo run --release -p mantra-engine --example custom_likelihood_oracle_validation

# Generate step-size error grids
cargo run --release -p mantra-engine --example custom_likelihood_step_size_grid

# Run performance and throughput benchmarks
cargo run --release -p mantra-engine --example custom_likelihood_benchmark

# Regenerate diagnostic plots
python3 validation/scripts/plot_custom_likelihood_diagnostics.py .
```

## History

- 2026-09-07 (899539e7): the benchmark section read scalar NLL at 83.4 ns/eval (12.0 million evals/s), second order at 0.9 million evals/s, fourth order at 1.052 µs/eval and the subject gradient+Hessian solve 1.27x faster than central finite differences; superseded by the rendered figures above (the subject solve measured 7.24x faster at the regeneration of 8b1c5b56 and scalar NLL has measured about 2x slower since that of a38277e3); see git history at 899539e7.
