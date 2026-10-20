# Bounded parameter variability, IOV decomposition, and SHASH manifold diagnostics

This directory documents the mathematical foundations, independent oracle comparisons, variance decompositions, and latent manifold diagnostics for bounded parameter domains (`ParameterDomain::Bounded { lower, upper }`), addressing **GitHub Issues #69, #70, and #80** in alignment with G0/G1 requirements (`AGENTS.md` Invariant 1 and Invariant 2).

---

## 1. Executive Summary and Survey of Existing Tools

In population pharmacokinetics/pharmacodynamics (PopPK/PD), parameters such as bioavailability ($F \in (0, 1)$), maximum inhibition ($I_{\max} \in (0, 1)$), transit compartment rates, or bounded clearances are constrained to open intervals $(L, U)$. Existing non-linear mixed effects tools handle bounded variability inconsistently:

- **NONMEM**: Does not provide native support for bounded random effects. Practitioners implement custom logit transformations in `$PRED` or `$PK` blocks (e.g. `P = L + (U - L) / (1 + EXP(-THETA(1) - ETA(1)))`). In post-processing, `$OMEGA` reports simply report $\sqrt{\Omega_{kk}} \times 100\%$ or rely on naive first-order delta approximations. As shown in section 2, this delta-method breaks down near boundaries.
- **Monolix**: Provides a native `logitnormal` parameter distribution on $(L, U)$. Variability is estimated as the standard deviation $\omega$ on the latent logit scale. However, reporting natural-scale dispersion in standard tables often relies on ad-hoc approximations that either distort near boundaries or omit the exact population moments.
- **PharmPy**: Allows specifying parameter transformations and distribution families, but natural-scale variability reporting remains unstandardized between latent Gaussian variances and observation-scale percentages.

### MANTRA's Solution
MANTRA resolves this ambiguity by establishing clear scientific contracts per `AGENTS.md` Invariant 1:
1. **Never report a bare "CV%"**: MANTRA explicitly distinguishes **Conventional Integration-based CV%** (exact moments via Prybylski 2024 `pmxcv`), **Conventional Mode Delta-Method CV%**, and **Intrinsic Riemannian Dispersion** ($\sigma_g = \omega$).
2. **Boundary-Preserving IOV Composition**: Between-subject variability ($\eta_i \sim \mathcal{N}(0, \omega^2)$) and inter-occasion variability ($\kappa_{i,j} \sim \mathcal{N}(0, \pi^2)$) compose additively on the manifold chart: $\theta_{i,j} = \theta_{\mathrm{pop}} + \eta_i + \kappa_{i,j}$, guaranteeing zero boundary breaches across all draws.
3. **Law of Total Variance Decomposition**: Exact quadrature decomposes natural-scale variance into IIV and IOV fractions: $\operatorname{Var}(P) = \operatorname{Var}_{\mathrm{IIV}} + \operatorname{Var}_{\mathrm{IOV}}$.
4. **Latent Manifold SHASH Diagnostics**: Sinh-Arcsinh (SHASH, Jones & Pewsey 2009) deformation diagnostics $(\epsilon, \delta)$ monitor latent EBE distributions for skewness and tail-weight departures. A nuisance-adjusted Rao score gate provides an $O(N)$ zero-iteration Gaussian screen; rejected samples proceed to an exact-derivative likelihood-ratio fit.

---

## 2. Conventional CV% vs. Intrinsic Riemannian Dispersion

![Bounded Variability Dashboard](assets/bounded-variability-dashboard.png)

### The Three Variability Paradigms

For a bounded parameter $P \in (L, U)$ with scaled logit chart $\theta = \operatorname{logit}\left(\frac{P - L}{U - L}\right)$ and random effect $\eta \sim \mathcal{N}(0, \omega^2)$:

1. **Intrinsic Riemannian Dispersion ($\sigma_g = \omega$)**:
   On the 1D parameter manifold $\mathcal{M} = (L, U)$ equipped with the canonical metric pullback $g(\theta) = 1$, the intrinsic geodesic distance between an individual value $P_i$ and the typical population value $P_{\mathrm{pop}}$ is:
   $$d_g(P_i, P_{\mathrm{pop}}) = |\theta(P_i) - \theta(P_{\mathrm{pop}})| = |\eta_i|$$
   The root-mean-square Riemannian dispersion is:
   $$\sigma_g \equiv \sqrt{\mathbb{E}[d_g(P_i, P_{\mathrm{pop}})^2]} = \sqrt{\mathbb{E}[\eta_i^2]} = \omega$$
   **Key Property**: $\sigma_g$ is **strictly invariant** to the typical value $P_{\mathrm{pop}}$ and boundary proximity (Panel A above, horizontal dotted lines). It provides a coordinate-free measure of population dispersion.

2. **Conventional Integration-based CV% (Prybylski 2024 `pmxcv`)**:
   Under $z \sim \mathcal{N}(0, 1)$, individual values follow $P(z) = L + (U - L)\,\sigma(\theta_{\mathrm{pop}} + \omega z)$. The exact natural moments are:
   $$\mathbb{E}[P] = \int_{-\infty}^{\infty} P(z)\,\phi(z)\,dz, \quad \operatorname{Var}(P) = \int_{-\infty}^{\infty} P(z)^2\,\phi(z)\,dz - (\mathbb{E}[P])^2$$
   $$\mathrm{CV}_{\mathrm{integ}}\% = 100 \times \frac{\sqrt{\operatorname{Var}(P)}}{\mathbb{E}[P]}$$
   In MANTRA, these integrals are computed via a 32-node Golub-Welsch Gauss-Hermite quadrature rule.

3. **Conventional Mode Delta-Method CV%**:
   Linearizing $P(\eta)$ at the mode $\eta = 0$:
   $$\left.\frac{dP}{d\eta}\right|_{\eta=0} = (U - L)\,s\,(1 - s)\,\omega, \quad s = \frac{P_{\mathrm{pop}} - L}{U - L}$$
   $$\mathrm{CV}_{\mathrm{delta}}\% = 100 \times \frac{|dP/d\eta|}{\mathbb{E}[P]} \approx 100\,(1 - s)\,\omega \quad (\text{for } L=0, U=1)$$

### Why the Delta-Method Fails
<!-- delta-error:start -->
As shown in Panel B of the dashboard, as $P_{\mathrm{pop}}$ approaches the physical boundaries ($F \to 0$ or $F \to 1$) the delta-method's error grows: its relative error against the integrated CV% reaches $70.4\%$ on the validation grid of section 3 (at $F_{\mathrm{pop}} = 0.99$, $\omega = 1.5$). The delta-method assumes symmetric local linearity, ignoring the substantial second-order curvature $P''(0)$ over the spread of $\omega$. MANTRA mandates integration-based CV% for all bounded parameters.
<!-- delta-error:end -->

---

## 3. Quadrature Verification Against Independent Oracles

<!-- quadrature-intro:start -->
Across 77 points on the unit interval $F \in (0, 1)$ ($F_{\mathrm{pop}} \in [0.01, 0.99]$, $\omega \in [0.1, 1.5]$), MANTRA's 32-node Gauss-Hermite quadrature was benchmarked against:
<!-- quadrature-intro:end -->

1. **Simpson Oracle**: Independent clean-room composite Simpson rule with 4,000 intervals over $[-8, 8]$ in `mantra-reference`.
2. **SciPy Oracle**: Independent Python `scipy.integrate.quad` (Gauss-Kronrod / Clenshaw-Curtis adaptive quadrature).
3. **Monte Carlo Oracle**: 100,000 pseudo-random draws with standard error tracking.

<!-- quadrature:start -->
The 10 rows shown are a selection of the 77-point grid in `reports/bounded_variability_report.json`.

| $F_{\mathrm{pop}}$ | $\omega$ | Intrinsic $\sigma_g$ | Exact Integ CV% | Delta CV% | Delta Rel Err | Simpson Abs Err | MC $z$-score |
|:---|:---|:---|:---|:---|:---|:---|:---|
| $0.01$ | $0.50$ | $0.500$ | $52.32\%$ | $49.50\%$ | $5.39\%$ | $6.00 \times 10^{-11}\%$ | $0.72$ |
| $0.01$ | $1.50$ | $1.500$ | $186.95\%$ | $148.50\%$ | $20.57\%$ | $4.81 \times 10^{-6}\%$ | $1.12$ |
| $0.10$ | $0.50$ | $0.500$ | $44.96\%$ | $45.00\%$ | $0.08\%$ | $3.06 \times 10^{-12}\%$ | $0.61$ |
| $0.10$ | $1.50$ | $1.500$ | $106.96\%$ | $135.00\%$ | $26.21\%$ | $8.86 \times 10^{-7}\%$ | $0.23$ |
| $0.50$ | $0.50$ | $0.500$ | $23.63\%$ | $25.00\%$ | $5.81\%$ | $8.17 \times 10^{-14}\%$ | $0.56$ |
| $0.50$ | $1.50$ | $1.500$ | $54.14\%$ | $75.00\%$ | $38.54\%$ | $2.61 \times 10^{-6}\%$ | $0.34$ |
| $0.90$ | $0.50$ | $0.500$ | $5.50\%$ | $5.00\%$ | $9.03\%$ | $2.17 \times 10^{-12}\%$ | $0.77$ |
| $0.90$ | $1.50$ | $1.500$ | $21.59\%$ | $15.00\%$ | $30.52\%$ | $2.48 \times 10^{-7}\%$ | $0.85$ |
| $0.99$ | $0.50$ | $0.500$ | $0.60\%$ | $0.50\%$ | $16.24\%$ | $3.33 \times 10^{-11}\%$ | $0.84$ |
| $0.99$ | $1.50$ | $1.500$ | $5.06\%$ | $1.50\%$ | $70.37\%$ | $1.32 \times 10^{-7}\%$ | $1.13$ |
<!-- quadrature:end -->

<!-- quadrature-conclusion:start -->
**Conclusion**: across all 77 configurations the maximum discrepancy of MANTRA's production Gauss-Hermite quadrature from the Simpson oracle is $5.35 \times 10^{-6}\%$ and from the SciPy oracle $5.35 \times 10^{-6}\%$; the SciPy comparison also holds the mean to $7.29 \times 10^{-10}$ and the delta-method formula to $2.84 \times 10^{-14}$. The largest Monte Carlo $|z|$ is $1.15$.
<!-- quadrature-conclusion:end -->

---

## 4. Inter-Occasion Variability (IOV) and Law of Total Variance

When modeling multiple dosing occasions, individual parameters vary both between subjects (IIV) and between occasions within a subject (IOV). On the bounded manifold chart:
$$\theta_{i, j} = \theta_{\mathrm{pop}} + \eta_i + \kappa_{i, j}, \quad \eta_i \sim \mathcal{N}(0, \omega^2), \quad \kappa_{i, j} \sim \mathcal{N}(0, \pi^2)$$
$$P_{i, j} = L + (U - L)\,\sigma(\theta_{i, j})$$

<!-- iov-intro:start -->
By construction, $P_{i, j} \in (L, U)$ with probability 1. In numerical validation across 9 configurations and 900,000 draws, 0 boundary breaches occurred (0.00%).
<!-- iov-intro:end -->

### Variance Decomposition
By the Law of Total Variance:
$$\operatorname{Var}(P) = \operatorname{Var}_{\eta}\left(\mathbb{E}_\kappa[P \mid \eta]\right) + \mathbb{E}_\eta\left[\operatorname{Var}_\kappa(P \mid \eta)\right] \equiv \operatorname{Var}_{\mathrm{IIV}} + \operatorname{Var}_{\mathrm{IOV}}$$

<!-- iov-additivity:start -->
MANTRA computes both components using 2D Gauss-Hermite product quadrature. Verification confirms additivity: the largest discrepancy $|\operatorname{Var}(P) - (\operatorname{Var}_{\mathrm{IIV}} + \operatorname{Var}_{\mathrm{IOV}})|$ over the 9 configurations is 0.0e+00 in the SciPy comparison.
<!-- iov-additivity:end -->

<!-- iov:start -->
| $\omega_{\mathrm{IIV}}$ | $\pi_{\mathrm{IOV}}$ | Total $\sigma_g$ | Total Var | IIV Var Fraction | IOV Var Fraction | Breaches |
|:---|:---|:---|:---|:---|:---|:---|
| $0.20$ | $0.10$ | $0.2236$ | $0.003050$ | $80.00\%$ | $20.00\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.20$ | $0.30$ | $0.3606$ | $0.007640$ | $30.75\%$ | $69.25\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.20$ | $0.50$ | $0.5385$ | $0.015928$ | $13.76\%$ | $86.24\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.40$ | $0.10$ | $0.4123$ | $0.009816$ | $94.11\%$ | $5.89\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.40$ | $0.30$ | $0.5000$ | $0.013956$ | $63.93\%$ | $36.07\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.40$ | $0.50$ | $0.6403$ | $0.021499$ | $38.88\%$ | $61.12\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.60$ | $0.10$ | $0.6083$ | $0.019696$ | $97.28\%$ | $2.72\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.60$ | $0.30$ | $0.6708$ | $0.023252$ | $79.85\%$ | $20.15\%$ | $0 / 100,000$ ($0.0\%$) |
| $0.60$ | $0.50$ | $0.7810$ | $0.029811$ | $58.71\%$ | $41.29\%$ | $0 / 100,000$ ($0.0\%$) |
<!-- iov:end -->

---

## 5. Latent Random Effect Manifold & SHASH Diagnostics

![SHASH Manifold Diagnostics](assets/shash-manifold-diagnostics.png)

In non-linear mixed effects models, misspecified structural relationships, unmodeled covariates, or extreme outliers deform the distribution of Empirical Bayes Estimates (EBEs) away from Gaussianity.

### The Sinh-Arcsinh (SHASH) Family
The 4-parameter SHASH distribution (Jones & Pewsey 2009) applies a continuous, smooth deformation to standard normal variates:
$$Z = \sinh\left(\delta \operatorname{asinh}\left(\frac{X - \mu}{\sigma}\right) - \epsilon\right) \sim \mathcal{N}(0, 1)$$
- **$\epsilon$ (Asymmetry)**: Controls skewness. $\epsilon = 0$ is symmetric; $\epsilon > 0$ indicates right-skewness; $\epsilon < 0$ indicates left-skewness.
- **$\delta$ (Tail weight)**: Controls kurtosis. $\delta = 1$ matches normal tails; $\delta < 1$ indicates heavy tails (leptokurtic); $\delta > 1$ indicates light tails (platykurtic).
- **$(\epsilon, \delta) = (0, 1)$**: Reduces exactly to a standard Gaussian distribution.

The log-likelihood for sample $x_1, \dots, x_N$ is:
$$\ln L(\mu, \sigma, \epsilon, \delta) = -N \ln(\sqrt{2\pi}\sigma) + \sum_{i=1}^N \ln \delta + \sum_{i=1}^N \ln C_i - \frac{1}{2}\sum_{i=1}^N \ln(1 + Z_i^2) - \frac{1}{2}\sum_{i=1}^N S_i^2$$
where $Z_i = (x_i - \mu)/\sigma$, $S_i = \sinh(\delta \operatorname{asinh}(Z_i) - \epsilon)$, and $C_i = \cosh(\delta \operatorname{asinh}(Z_i) - \epsilon)$.

### Gaussian Rao Gate and Product-Manifold Fit

The executable chart is
$$\boldsymbol{\xi}=(\mu,\zeta=\log\sigma,\epsilon,\tau=\log\delta)\in\mathbb{R}^4,$$
with retractions $\sigma=e^\zeta$ and $\delta=e^\tau$. The Gaussian null is the exact maximum-likelihood point $(\bar X,\log s_{\mathrm{MLE}},0,0)$, where both nuisance scores vanish. No clipping or finite positive-scale boundary is used.

At that point MANTRA evaluates the closed-form deformation scores and the nuisance-adjusted expected-information block. The declared Rao statistic is
$$\lambda_{\mathrm{Score}}=S_{\mathrm{def}}^T I_{\mathrm{def,eff}}^{-1}S_{\mathrm{def}},$$
with the asymptotic $\chi^2_2$ reference law and exact 95% threshold $5.9914645471$. Samples below the threshold return the Gaussian identity with zero optimization iterations. Rejected samples use a damped trust-region Newton method driven by exact `HigherOrderDual` gradients and Hessians. The likelihood-ratio deviance for this second stage is
$$\Delta \mathrm{NLL} = 2 \left( \mathrm{NLL}_{\mathrm{Gauss}} - \mathrm{NLL}_{\mathrm{SHASH}} \right)$$
with a separately declared asymptotic $\chi^2_2$ reference law. Inverting the converged observed Hessian in the declared chart supplies Laplace standard errors; the $\tau$ uncertainty is mapped to $\delta$ by the delta method.

### Validation Cohorts

Three synthetic cohorts of $N = 250$ EBEs were evaluated:
- **Cohort A (Gaussian Null)**: $\epsilon^* = 0.0, \delta^* = 1.0$.
- **Cohort B (Skewed)**: $\epsilon^* = 0.5, \delta^* = 1.0$.
- **Cohort C (Heavy-Tailed)**: $\epsilon^* = 0.0, \delta^* = 0.65$.

<!-- shash-cohorts:start -->
| Cohort | Rao statistic | Iterations | Fitted $(\hat\epsilon,\hat\delta)$ | LRT deviance | Decision |
|---|---:|---:|---|---:|---|
| **A: Gaussian** | $1.53$ | $0$ | $(0,1)$ | not evaluated | Gaussian consistent |
| **B: Skewed** | $21.79$ | $6$ | $(0.72,1.23)$ | $31.46$ | Significant positive skewness |
| **C: Heavy-tailed** | $18.71$ | $5$ | $(0.03,0.65)$ | $16.58$ | Significant heavy tails / outlier concentration |
<!-- shash-cohorts:end -->

<!-- shash-evidence:start -->
**Independent evidence**: Composite-Simpson score oracles agree with production to at most $1.23 \times 10^{-11}$. Independent golden-section fits make the same Gaussian/non-Gaussian decisions as the score gate. Both fitted alternatives exhibit local convergence orders of 2.31 and 2.47. In a deterministic 200-replicate, 250-subject simulation, unconditional 95% interval coverage was $95.5\%$ for $\epsilon$ and $95.0\%$ for $\delta$; 1 score-screened replicate(s) remained in the denominator and 0 fits failed. Exact chart gradients and Hessians are also checked against central finite differences.
<!-- shash-evidence:end -->

The CLI report keeps the score statistic/p-value distinct from the likelihood-ratio deviance/p-value and names the test used for classification. Score-screened results have the exact null fit (`shash_epsilon = 0`, `shash_delta = 1`, deviance $0$, LRT p-value $1$); their classification is based on the separately reported Rao result. Optimization failures are retained explicitly as `shash_failure` rather than being silently dropped.

### CLI Activation and Policy
Per user requirements, SHASH diagnostics are evaluated automatically during `mantra diagnostics` whenever the subject count $N \ge 10$.
- For $N \ge 10$: Users may explicitly opt out with `--disable-shash`.
- For $N < 10$: SHASH is skipped by default to avoid small-sample over-parameterization, but users may explicitly opt in with `--enable-shash`.

---

## 6. Verification Commands

To reproduce the validation artifacts and run the independent verification oracles:

```bash
# 1. Run the Rust validation example to generate bounded_variability_report.json
cargo run --release -p mantra-engine --example bounded_variability_validation

# 2. Run independent SciPy verification oracle
python3 validation/scripts/verify_bounded_variability_oracle.py

# 3. Generate publication-quality PNG and SVG figures
python3 validation/scripts/plot_bounded_variability.py
```

All figures are written to `validation/bounded_variability/assets/` and machine-readable comparison artifacts to `validation/bounded_variability/reports/`.

---

## 7. Declaring the placement in the model (issue #109)

Sections 1-6 report variability that *assumes* the eta acts on the parameter's chart. Nothing in
the model package could request that placement: a bounded `Ka` written `Ka * exp(ETA_KA)` is
multiplicative and can leave its bounds. `ScientificModel.bounded_variability` closes the gap
(grammar in [`docs/model-ir.md`](../../docs/model-ir.md)): a declaration names an individual
parameter whose expression is a bare `fixed(population)` leaf, the random effects (etas and/or
kappas) summed onto one chart coordinate, and a required `form` matching the population domain
(`additive`, `exponential`, `inverse_logit`, `reflected_exponential`; the last is for the new
`less_than` domain). `compile()` rewrites it into an ordinary expression, so no evaluator or
derivative code changed and the effects stay real-valued and Gaussian (SHASH assessment valid).

Fixtures: `fixtures/one_compartment_oral_bounded_iiv.model.json` (IIV on all three parameters) and
`fixtures/one_compartment_oral_bounded_iov.model.json` (an eta plus an occasion kappa summed on the
bounded `Ka` chart).

The primary evidence is parameter recovery through the default `Rtr` from data generated by an
independent closed-form generator on the logit chart. The control is the model written the
pre-declaration way, which fits the same likelihood but puts the variability on the log scale:

<!-- declared-evidence:start (generated by plot_bounded_variability_declared.py) -->
Truth: `V` = 20.0 on (10.0, 40.0), chart-scale `omega_V` = 0.6; 100 subjects per cohort, seeds [1, 2, 3, 4], default `Rtr`. Medians over seeds.

| model | V | omega_V | max gradient norm |
|---|---|---|---|
| declared `inverse_logit` | 19.316 (-3.4%) | 0.535 (-10.8%) | 3.3e-06 |
| log-scale control `V*exp(eta)` | 19.378 (-3.1%) | 0.049 (-91.8%) | 6.2e-06 |

![Declared bounded variability recovery](assets/declared-bounded-variability-recovery.png)
<!-- declared-evidence:end -->

Regenerate with `just validation` (about 5 s). Every-commit tests:
`crates/mantra-fit/tests/bounded_variability_recovery.rs` (recovery and bound preservation),
`crates/mantra-model` unit tests `bounded_variability_*` (closed forms, form/domain rejections,
kappa), and `crates/mantra-engine/tests/bounded_variability.rs` (the report reads the declaration).
<!-- declared-convergence:start -->
8 of the 8 fits (four seeds, declared and control) report convergence; the largest final gradient norm is 6.2e-06.
<!-- declared-convergence:end -->

## History

- 2026-09-06 (4d74866a): the page showed nine quadrature rows from an earlier grid ($F_{\mathrm{pop}}$ and $\omega$ values the current 77-point grid no longer holds) and six IOV rows that disagreed with the report; superseded by the rendered tables above; see git history at 4d74866a.
- 2026-10-12 (7d026ae1): one of the four declared-`inverse_logit` fits stopped with its trust region collapsed at a gradient norm of $1.0 \times 10^{-5}$, just over the convergence threshold; superseded when the 2026-10-14 regeneration (c60eed42) converged all eight fits; see git history at 7d026ae1.
