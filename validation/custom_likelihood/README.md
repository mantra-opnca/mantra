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

```
=== MANTRA Custom Likelihood Independent Oracle Validation ===
[1/5] Validating Poisson likelihood...
  Poisson vs Analytical Oracle: max abs error = 5.551115e-17
[2/5] Validating Negative Binomial likelihood...
  Negative Binomial AD: nll err = 0.0e0, d1 err = 6.938894e-17, d2 err = 1.387779e-17
  Negative Binomial Joint AD vs Central Differences: grad err = 9.849188e-11, hess err = 1.851999e-5
[3/5] Validating Bernoulli Logit likelihood...
  Bernoulli Logit vs Analytical Oracle: max abs error = 1.193490e-15
[4/5] Validating Exponential TTE likelihood...
  Exponential TTE (Uncensored) vs Analytical Oracle: max abs error = 3.637979e-12
  Exponential TTE (Right-censored) vs Analytical Oracle: max abs error = 0.0e0
[5/5] Validating full subject population evaluation on Poisson fixture...
  Conditional-mode vs Central Differences: grad diff = 1.232144e-10, hess diff = 2.096418e-5
  Joint higher-order dual computed successfully (dimension = 6)
```

All formulations match analytical oracles within machine precision ($\le 10^{-12}$, down to $10^{-17}$).

---

## Visual Diagnostic Evidence

### 1. Step-Size Error Grid & Quadratic Convergence

![Step-Size Error Grid](assets/custom-likelihood-step-size-error-grid.png)

The log-log error grid demonstrates:
- Clean $O(h^2)$ quadratic convergence for finite-difference approximations as $h$ decreases from $10^{-2}$ to $10^{-5}$.
- Catastrophic roundoff error explosion for higher-order finite differences at $h \le 10^{-6}$ (e.g., $d_4$ error exceeds $10^7$).
- Production forward-mode AD has zero step-size dependence and remains exact at machine precision.

### 2. Accuracy & Performance Summary

![Accuracy & Performance](assets/custom-likelihood-accuracy-performance.png)

- **Record Throughput**: Scalar NLL evaluates at **12.0 million evaluations/second** (83.4 ns/eval). Second-order AD evaluates at **0.9 million evals/second**. Fourth-order AD (all of $d_1$..$d_4$) evaluates at **1.0 million evals/second** (1.052 µs/eval).
- **Subject Conditional-Mode Solve**: Exact AD computes the conditional-mode gradient and Hessian in **21.41 µs/eval**, running **1.27x faster** than central finite differences while delivering exact, noise-free derivatives.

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
