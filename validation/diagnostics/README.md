# MANTRA Population NLME & Geometric Diagnostics Validation

This directory provides validation reports, mathematical foundations, and visual diagnostic dashboards for empirical Bayes estimates (EBEs), shrinkage statistics, standardized and decorrelated residuals (PRED, IPRED, RES, IRES, WRES, IWRES, CWRES, NPDE), and information-geometric diagnostics.

---

## 1. Executive Summary

NLME model evaluation relies on empirical Bayes estimates of individual random effects $\hat{\eta}_i$ and standardized residuals. However, when individual data are sparse, EBEs experience **shrinkage** toward the population prior ($0$), which conceals model misspecifications in conventional individual-level plots.

MANTRA provides an exact, mathematically rigorous diagnostic pipeline:
1. **Empirical Bayes Estimation**: Second-order Newton/Fisher scoring mode finding with full posterior curvature calculation.
2. **Multi-Scale Shrinkage**: Standard deviation shrinkage, variance shrinkage, individual posterior variance shrinkage, and $\epsilon$-shrinkage.
3. **Exact CWRES Linearization**: First-order Taylor linearization of model equations evaluated at the empirical Bayes mode $\hat{\eta}_i$ rather than $\eta=0$, with exact Cholesky forward-substitution decorrelation.
4. **Decorrelated Simulation-Based NPDE**: Replicate simulation ($K \ge 500$) with empirical covariance decorrelation and continuity-corrected quantile transformation.
5. **Information-Geometric Metrics**: Fisher-Rao information distance $d_{\text{info}}^2 = \hat{\eta}_i^T I_i \hat{\eta}_i$, Riemannian tangent leverage $h_{jj}$, and scale-invariant geodesic residuals.
6. **Algorithmic Independence**: Production Cholesky forward substitution ($L^{-1} r$) validated against an independent Jacobi rotation eigendecomposition oracle ($Q \Lambda^{-1/2} Q^T r$).

---

## 2. Visual Diagnostics Dashboard

![MANTRA NLME Diagnostics Dashboard](assets/diagnostics-dashboard.png)

### Dashboard Panel Interpretation
- **A. Observed vs PRED**: Assesses population-level structural accuracy. Departure from identity indicates structural misspecification or unmodeled covariate effects.
- **B. Observed vs IPRED**: Assesses individual conditional fit accuracy. High correlation confirms that individual parameterization captures individual data profiles.
- **C. CWRES vs Time**: Evaluates time-dependent structural bias. Points outside $[-2, 2]$ indicate potential outliers or misspecified absorption/elimination phases.
- **D. CWRES vs PRED**: Evaluates concentration-dependent residual bias and variance model misspecification.
- **E. IWRES vs IPRED**: Tests individual residual model adequacy. Homoscedastic scatter around 0 confirms that the error model ($\sigma_{\text{prop}}$, $\sigma_{\text{add}}$) is well-specified.
- **F. NPDE Distribution & Empirical Normality**: Displays the empirical distribution of decorrelated prediction distribution errors against theoretical $\mathcal{N}(0, 1)$. Unbiased models yield mean $\approx 0$ and variance $\approx 1$.
- **G. Riemannian Tangent Leverage ($h_{jj}$)**: Measures the geometric sensitivity of individual observations in the tangent space of the parameter manifold. Observations with high leverage have substantial influence on EBE mode determination.
- **H. Subject Information Distance ($d_{\text{info}}^2$)**: Measures the Fisher-Rao distance from the population prior ($\eta=0$) to the empirical Bayes mode $\hat{\eta}_i$, weighted by the subject's empirical Fisher information matrix $I_i$.
- **I. Shrinkage & Verification Summary**: Summary table detailing $\eta$-shrinkage, $\epsilon$-shrinkage, NPDE moment recovery, and geometric leverage rank bounds.

---

## 3. Mathematical Foundations

### 3.1. Empirical Bayes Estimation (EBE)
For each subject $i \in \{1, \dots, N\}$, the conditional objective is:
$$\ell_i(\eta_i) = \frac{1}{2} \eta_i^T \Omega^{-1} \eta_i + \frac{1}{2} \sum_{j=1}^{n_i} \left[ \ln(2\pi \sigma_{ij}^2(\eta_i)) + \frac{(y_{ij} - f_{ij}(\eta_i))^2}{\sigma_{ij}^2(\eta_i)} \right]$$

The empirical Bayes estimate is the mode:
$$\hat{\eta}_i = \arg\min_{\eta_i} \ell_i(\eta_i)$$

The posterior curvature Hessian is:
$$H_i = \nabla^2 \ell_i(\hat{\eta}_i) = \Omega^{-1} + I_i(\hat{\eta}_i)$$
where $I_i(\hat{\eta}_i) = J_i^T \Sigma_i^{-1} J_i$ is the individual Fisher information matrix and $J_i = \left. \frac{\partial f_i}{\partial \eta_i} \right|_{\hat{\eta}_i}$.

### 3.2. Shrinkage Formulations
When individual data contain limited information ($I_i$ is small relative to $\Omega^{-1}$), the EBE $\hat{\eta}_i$ shrinks toward $0$. MANTRA computes four complementary shrinkage metrics:

1. **Standard Deviation $\eta$-Shrinkage**:
   $$\text{sh}_{\text{sd}, k} = 1 - \frac{\text{SD}(\{\hat{\eta}_{1,k}, \dots, \hat{\eta}_{N,k}\})}{\omega_k}$$
2. **Variance $\eta$-Shrinkage**:
   $$\text{sh}_{\text{var}, k} = 1 - \frac{\text{Var}(\{\hat{\eta}_{1,k}, \dots, \hat{\eta}_{N,k}\})}{\omega_k^2}$$
3. **Individual Posterior Variance Shrinkage**:
   $$\text{sh}_{i, k} = \frac{\omega_k^2 - [H_i^{-1}]_{kk}}{\omega_k^2} = 1 - \frac{\text{Var}(\eta_{ik} \mid y_i)}{\omega_k^2}$$
4. **Residual $\epsilon$-Shrinkage**:
   $$\text{sh}_{\epsilon} = 1 - \text{SD}(\text{IWRES})$$

### 3.3. Standardized & Conditional Residuals

| Diagnostic | Definition | Linearization / Scale | Purpose |
| :--- | :--- | :--- | :--- |
| **PRED** | $f_i(\theta, \eta=0)$ | Population mean trajectory | Baseline structural prediction |
| **IPRED** | $f_i(\theta, \hat{\eta}_i)$ | Individual conditional mode | Individual expected trajectory |
| **RES** | $y_i - \text{PRED}_i$ | Raw population error | Structural error |
| **IRES** | $y_i - \text{IPRED}_i$ | Raw individual error | Individual fit error |
| **WRES** | $V_{0, i}^{-1/2}(y_i - \text{PRED}_i)$ | Linearized at $\eta=0$, $V_0 = J_0 \Omega J_0^T + \Sigma_0$ | Population weighted residual |
| **IWRES** | $\frac{y_{ij} - \text{IPRED}_{ij}}{\sigma_{ij}(\hat{\eta}_i)}$ | Individual standard deviation scale | Error model validation |
| **CWRES** | $V_{c, i}^{-1/2} [y_i - f_i(\hat{\eta}_i) + J_i \hat{\eta}_i]$ | Linearized at $\hat{\eta}_i$, $V_c = J_i \Omega J_i^T + \Sigma_i$ | Exact FOCE/Laplace population residual |

#### Exact CWRES Decorrelation
For each subject $i$, the linearized error vector is:
$$r_{c, i} = y_i - f_i(\hat{\eta}_i) + J_i \hat{\eta}_i$$
with conditional covariance:
$$V_{c, i} = J_i \Omega J_i^T + \Sigma_i(\hat{\eta}_i)$$

MANTRA computes the lower-triangular Cholesky factor $L_i$ such that $V_{c, i} = L_i L_i^T$, and solves the triangular system:
$$L_i \, \text{CWRES}_i = r_{c, i} \implies \text{CWRES}_i = L_i^{-1} r_{c, i}$$
This ensures that $\text{CWRES}_i \sim \mathcal{N}(0, I)$ under the null model, with Mahalanobis distance:
$$\|\text{CWRES}_i\|_2^2 = r_{c, i}^T V_{c, i}^{-1} r_{c, i}$$

The factorization is carried out on the correlation scale. With $S_i = \operatorname{diag}(\sqrt{V_{c,i,jj}})$ and $V_{c,i} = S_i C_i S_i$, the factor is $L_i = S_i L_{C,i}$ where $C_i = L_{C,i} L_{C,i}^T$, so $\text{CWRES}_i = L_{C,i}^{-1} S_i^{-1} r_{c,i}$: the same vector, computed in a way that does not depend on the units of the data. Nothing is added to $V_{c,i}$. A $V_{c,i}$ that is not positive definite to working precision (a pivot of $C_i$, the fraction of a record's variance not explained by the records before it, at or below $10^{-10}$) leaves that subject's records with `cwres: null`, counted and named under `unavailable_residuals`; it is never turned into a number (issue #277, §4).

### 3.4. Normalized Prediction Distribution Errors (NPDE)
To eliminate reliance on first-order linearization, MANTRA implements decorrelated Monte Carlo NPDE:
1. Simulate $K$ independent population datasets: $Y_i^{(1)}, \dots, Y_i^{(K)} \sim p(y_i \mid \theta, \Omega, \Sigma)$.
2. Compute the empirical simulation mean $\bar{Y}_i = \frac{1}{K} \sum_{k=1}^K Y_i^{(k)}$ and covariance matrix $\Sigma_{Y, i} = \frac{1}{K-1} \sum_{k=1}^K (Y_i^{(k)} - \bar{Y}_i)(Y_i^{(k)} - \bar{Y}_i)^T$.
3. Decorrelate the observed data and all simulations using the lower Cholesky factor $L_{Y, i}$:
   $$\tilde{y}_i = L_{Y, i}^{-1} y_i, \quad \tilde{Y}_i^{(k)} = L_{Y, i}^{-1} Y_i^{(k)}$$
4. For each observation $j \in \{1, \dots, n_i\}$, compute the continuity-corrected empirical percentile:
   $$\text{PDE}_{ij} = \frac{\sum_{k=1}^K \mathbb{I}(\tilde{Y}_{ij}^{(k)} < \tilde{y}_{ij}) + 0.5 \sum_{k=1}^K \mathbb{I}(\tilde{Y}_{ij}^{(k)} = \tilde{y}_{ij}) + 0.5}{K + 1}$$
5. Transform to standard normal quantiles using Acklam's inverse normal CDF:
   $$\text{NPDE}_{ij} = \Phi^{-1}(\text{PDE}_{ij})$$

$\Sigma_{Y,i}$ is factored the same way as $V_{c,i}$: on the correlation scale, with nothing added. It has rank at most $K - 1$, so $K$ must exceed the number of continuous observations of the subject; where it does not, or where the factorization fails, the subject's continuous records carry `npde: null` and are counted under `unavailable_residuals` (issue #277).

### 3.5. Information Geometry & Riemannian Residual Metrics
MANTRA extends classical diagnostics to the Riemannian parameter manifold:

1. **Empirical Bayes Information Distance**:
   $$d_{\text{info}}^2 = \hat{\eta}_i^T I_i(\hat{\eta}_i) \hat{\eta}_i = \hat{\eta}_i^T (J_i^T \Sigma_i^{-1} J_i) \hat{\eta}_i$$
   This is the intrinsic quadratic norm of the EBE vector measured under the subject's empirical Fisher information metric tensor $g(\hat{\eta}_i) = I_i$. Large values indicate subjects whose data pull the individual estimates far from the population prior in high-information directions.

2. **Riemannian Tangent Leverage Matrix**:
   $$H_i = J_i (J_i^T \Sigma_i^{-1} J_i + \Omega^{-1})^{-1} J_i^T \Sigma_i^{-1}$$
   The diagonal elements $h_{jj} \in [0, 1]$ represent the geometric leverage of observation $j$. The trace $\text{tr}(H_i)$ satisfies:
   $$\sum_{j=1}^{n_i} h_{jj} = \text{tr}(H_i) = \text{tr}\left( (I_i + \Omega^{-1})^{-1} I_i \right) \le \min(n_i, q)$$
   where $q$ is the dimension of $\eta$. Observations with $h_{jj} \to 1$ dominate the individual parameter estimates.

3. **Scale-Invariant Geodesic Residual**:
   $$r_{\text{geo}, ij} = \text{sign}(y_{ij} - \text{IPRED}_{ij}) \sqrt{2\, D_{\text{KL}}\!\left(p_{y_{ij}} \,\Vert\, p_{\text{IPRED}_{ij}}\right)}$$
   where $p_{y}$ is the *saturated* member of the observation family (the prediction that maximises $\ln p(y \mid \cdot)$, residual parameters held fixed; a point mass at $y$ when the supremum is a discrete support edge). For Gaussian noise $r_{\text{geo}} \equiv \text{IWRES}$. For a one-parameter natural exponential family (Poisson, Bernoulli) the KL of the saturated member is half the unit deviance, so $r_{\text{geo}} = r_{\text{dev}}$; outside one (Student-t, Cauchy) the two differ. `dev_res` is $\text{sign}(y - \text{IPRED})\sqrt{2[\ell(y \mid y) - \ell(y \mid \text{IPRED})]}$.

### 3.6. Generalized (non-Gaussian, discrete) residuals — issue #67
Every quantity is derived from the record's own declared log-density (`mantra-engine::observation_law`), so one code path serves library `distribution`s, `mixed_likelihood`s, `observed_lag_likelihood`s and user-defined likelihoods: exact variance (Pearson residuals), unit deviance, KL, and the CDF interval $[F(y^-), F(y)]$ (discrete laws by enumeration of the pmf, which must sum to one; continuous laws by quadrature). The report (`mantra.diagnostics-report/v1alpha2`) lists any residual that could not be computed, and why, under `unavailable_residuals`; nothing is silently dropped.

**Randomized PIT.** For a discrete record $\text{rPIT}_{ij} \sim \mathcal{U}(F(y_{ij}^-), F(y_{ij}))$, `rpit_normal` $=\Phi^{-1}(\text{rPIT})$. The simulation-based NPDE breaks ties by the same randomization and skips the Gaussian Cholesky decorrelation for discrete endpoints.

**User-defined likelihoods** declare no sampler; simulation (and hence NPDE) draws them by inverse CDF from the density they do declare, and reports an explicit error if it is not normalisable.

<!-- generalized-evidence:start -->
Evidence (`cargo run --release -p mantra-engine --example generalized_residuals_evidence`, regenerated by `just validation`): data are generated by the model itself (250 subjects per scenario, random effects and observation noise from the production simulator), then scored with 400 NPDE replicates. Oracles are `mantra_reference::diagnostics` (closed-form deviances, pmf-summation CDF and KL), algorithmically independent of production.
<!-- generalized-evidence:end -->

![Generalized residuals](assets/generalized-residuals.png)

<!-- generalized-residuals:start -->
| scenario | records | max dev_res err | max geodesic err | max PIT-bound err | rPIT in interval | NPDE mean | NPDE var | rPIT-score mean | rPIT-score var | KS rPIT | KS mid-p control |
|---|---|---|---|---|---|---|---|---|---|---|---|
| poisson | 1500 | 6.5e-13 | 9.0e-08 | 2.7e-15 | 1.000 | +0.007 | 1.023 | -0.021 | 0.889 | 0.027 | 0.087 |
| bernoulli_logit | 1500 | 4.4e-16 | 4.4e-16 | 2.2e-16 | 1.000 | +0.009 | 1.011 | -0.015 | 0.988 | 0.022 | 0.276 |
<!-- generalized-residuals:end -->

<!-- generalized-reading:start -->
Reading the table: deviance/geodesic/PIT-bound errors are at rounding level (the geodesic column for Poisson, $9.04 \times 10^{-8}$, is the quadrature/summation tolerance of the KL, not a defect). The randomized PIT is uniform (KS 0.022-0.027) where the tie-blind mid-p control is visibly not (0.09 Poisson, 0.28 Bernoulli). The simulation NPDE is N(0,1) (mean within 0.009 of 0, variance 1.011-1.023); the rightmost panels overlay its histogram on the N(0,1) density. The *conditional* randomized PIT given the EBEs has variance below one for Poisson (0.89): conditioning on EBEs fitted to the same data under-disperses it, which is why the NPDE, not `rpit_normal`, is the marginal-calibration diagnostic.
<!-- generalized-reading:end -->

---

## 4. Algorithmic Independence & Oracle Verification

To guarantee scientific correctness per `AGENTS.md`, MANTRA verifies all diagnostic algorithms against two algorithmically independent numerical oracles:

```mermaid
flowchart TD
    subgraph Production Path [mantra-engine::diagnostics]
        A[Observed Data & EBEs] --> B[Exact Forward AD Jacobians J_i]
        B --> C[Conditional Covariance V_c = J Omega J^T + Sigma]
        C --> D[Cholesky Factorization V_c = L L^T]
        D --> E[Forward Substitution: CWRES = L^-1 r]
        A --> F[Monte Carlo Simulation K=500]
        F --> G[Cholesky Decorrelation & Acklam Inverse CDF]
        G --> H[Production NPDE & Leverage]
    end

    subgraph Rust Reference Oracle [mantra-reference::diagnostics]
        A --> I[Independent Sensitivity Formulations]
        I --> J[Full Covariance Assembly V_c]
        J --> K[Cyclic Jacobi Eigendecomposition V_c = Q Lambda Q^T]
        K --> L[Spectral Matrix Root: CWRES_ref = Q Lambda^-1/2 Q^T r]
        L --> M[Mahalanobis Norm Invariance r^T V^-1 r]
    end

    subgraph Python/NumPy Oracle [verify_diagnostics_oracle.py]
        A --> N[Analytical Symbolic Sensitivities]
        N --> O[NumPy/SciPy Linear Algebra eigh/cholesky/solve]
        O --> P[scipy.stats.norm.ppf Inverse CDF Benchmark]
        P --> Q[Independent Leverage & Information Distance]
    end

    E -.->|Error < 1e-12| M
    E -.->|Error < 1e-12| Q
```

### Numerical Oracle Agreement Summary

All calculations are continuously verified against independent Rust and Python/NumPy oracles in the commit gate (`just validation`):

<!-- oracle-agreement:start -->
| Diagnostic Quantity | Production Implementation | Independent Oracle Method | Max Absolute Difference | Verification Tolerance | Status |
|:---|:---|:---|:---|:---|:---|
| **CWRES Mahalanobis Norm** | Cholesky forward substitution $\lVert L^{-1} r \rVert_2^2$ | NumPy solve ($r^T V^{-1} r$) & Jacobi $Q \Lambda Q^T$ | **$5.55 \times 10^{-17}$** | $< 1.00 \times 10^{-8}$ | **PASS** |
| **Riemannian Tangent Leverage** | $H = J (J^T \Sigma^{-1} J + \Omega^{-1})^{-1} J^T \Sigma^{-1}$ | Pure NumPy matrix inversion `np.linalg.inv` | **$3.89 \times 10^{-16}$** | $< 1.00 \times 10^{-8}$ | **PASS** |
| **Fisher-Rao Information Distance** | $d_{\text{info}}^2 = \hat{\eta}^T (J^T \Sigma^{-1} J) \hat{\eta}$ | Pure NumPy quadratic form | **$4.44 \times 10^{-16}$** | $< 1.00 \times 10^{-8}$ | **PASS** |
| **$\eta$-Shrinkage Percentages** | Sample variance & prior ratio | NumPy unbiased sample variance (`ddof=1`) | **$0.00\%$** | $< 1.00 \times 10^{-8}$ | **EXACT** |
| **$\epsilon$-Shrinkage Percentage** | Residual sample variance | NumPy sample standard deviation | **$1.42 \times 10^{-14}\%$** | $< 1.00 \times 10^{-8}$ | **PASS** |
| **Inverse Normal Quantile** | Acklam rational approximation | `scipy.stats.norm.ppf` ($1000$ points in $(10^{-6}, 1-10^{-6})$) | **$5.01 \times 10^{-9}$** | $< 2.00 \times 10^{-6}$ | **PASS** |
<!-- oracle-agreement:end -->

Reports generated at:
- `validation/diagnostics/reports/oracle_verification.json` (Rust Jacobi Spectral Oracle)
- `validation/diagnostics/reports/numpy_oracle_comparison.json` (Python/NumPy/SciPy Oracle)

### Covariance conditioning: larger subjects, other units, singular covariances (issues #275, #277)

The fixture above has five observations per subject and concentrations of order one, which is the easy case for both sides. Two defects sat outside it:

- **Production and oracle both regularized the covariance silently.** Production added an absolute $10^{-12}$ to every diagonal of $V_c$ (and $10^{-10}$ to the simulated covariance of the NPDE); the oracle clamped every eigenvalue of $V_c$ at $10^{-12}$. The constants are absolute, so the answer depended on the units of the data, and on a singular $V_c$ the two sides agreed because they shared the fudge.
- **The oracle's Jacobi eigensolver stopped after 100 rotations** whatever the size of the matrix and returned an unconverged diagonal, which is wrong from about ten observations per subject.

<!-- conditioning-run:start -->
`diagnostics_independent_oracle_validation` also runs `validation/geometric_uncertainty/fixtures/positive_initial.model.json` on `population.events.json` (48 subjects, 12 observations each, 576 observed records, 100 NPDE replicates), as committed, with every amount and concentration rescaled (dose, observations and the additive residual SD, which is the same data set in other units), with the residual error collapsed, and with too few NPDE replicates. Written to `reports/covariance_conditioning_table.md` and the `covariance_conditioning` section of `reports/oracle_verification.json` by `just validation`:
<!-- conditioning-run:end -->

<!-- covariance-conditioning:start -->
| case | subjects | observed records | CWRES reported | NPDE reported | max CWRES change vs. unit scale | max NPDE change vs. unit scale | max Mahalanobis difference vs. oracle | max CWRES error of the old 1e-12 ridge (control) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 observations per subject, as committed (mg, mg/L) | 48 | 576 | 576 | 576 | n/a | n/a | 7.2e-12 | 7.4e-10 |
| the same data, ng and ng/L scale (x 1e-9) | 48 | 576 | 576 | 576 | 2.3e-14 | 0.0e0 | 7.1e-12 | 3.5e0 |
| the same data, x 1e6 | 48 | 576 | 576 | 576 | 4.1e-14 | 0.0e0 | 7.0e-12 | 4.6e-14 |
| residual error collapsed (V of rank 2 in 12) | 48 | 576 | 0 | 0 | n/a | n/a | oracle refuses V too | n/a |
| 12 NPDE replicates for 12 observations | 48 | 576 | 576 | 0 | 0.0e0 | n/a | n/a | n/a |
<!-- covariance-conditioning:end -->

Reading the table:

<!-- conditioning-reading:start -->
- **12 observations.** Production and oracle agree to $7 \times 10^{-12}$ in the Mahalanobis norm on a 12x12 $V_c$.
- **Units.** CWRES and NPDE are dimensionless. Rescaling the data by $10^{-9}$ or $10^{6}$ moves no CWRES by more than $4 \times 10^{-14}$ and no NPDE at all.
- **The control column** is CWRES computed the old way (a plain Cholesky of $V_c + 10^{-12} I$, kept in the example for this comparison). In the committed units it differs from the present value by $7 \times 10^{-10}$, which is how far every committed CWRES moved when the ridge was removed. At the nanogram scale it is wrong by 3.5, the size of a CWRES itself: there the ridge is larger than $V_c$ and the old CWRES were all near zero.
- **Singular $V_c$.** With both residual scales set to $10^{-9}$, 12 observations driven by two random effects have a $V_c$ of rank two to working precision. 0 CWRES and 0 NPDE are reported; 576 records are counted under `unavailable_residuals`, and the oracle returns an error for the same $V_c$ instead of a clamped answer.
- **Too few replicates.** 12 NPDE replicates cannot span 12 observations. 0 NPDE are reported; CWRES is unaffected (576 reported).
<!-- conditioning-reading:end -->

---

## 5. Validation Fixture Results

The following table summarizes the diagnostic output generated from `fixtures/one_compartment_oral.model.json` with `fixtures/one_compartment_oral.events.json`:

<!-- fixture-results:start -->
| Parameter / Diagnostic | Population Prior ($\omega$) | Empirical SD ($s$) | SD Shrinkage ($sh_{\text{sd}}$) | Variance Shrinkage ($sh_{\text{var}}$) | Mean Posterior Shrinkage | Status |
|:---|:---|:---|:---|:---|:---|:---|
| **$\text{ETA\_CL}$** | $0.300$ | $0.041$ | $86.4\%$ | $98.2\%$ | $94.7\%$ | High Shrinkage |
| **$\text{ETA\_V}$** | $0.300$ | $0.027$ | $91.1\%$ | $99.2\%$ | $85.4\%$ | High Shrinkage |
| **$\text{ETA\_KA}$** | $0.400$ | $0.075$ | $81.2\%$ | $96.5\%$ | $76.4\%$ | High Shrinkage |
| **$\epsilon$-Shrinkage** | $1.000$ | $\text{SD}(\text{IWRES}) = 0.098$ | $90.2\%$ | — | — | High Shrinkage |
| **NPDE Mean** | $0.000$ (target) | $-0.019$ | — | — | — | 10 records |
| **NPDE Variance** | $1.000$ (target) | $0.046$ | — | — | — | 10 records |
| **Leverage Sum $\sum_j h_{jj}$** | $\le \min(n_i, q) = 3$ | $2.53$ (subject-1), $2.55$ (subject-2) | — | — | — | Bound satisfied |

The NPDE moments are over 10 records from 2 subjects; the calibration of the NPDE itself is checked on simulated data in section 3.6, not on this fixture.
<!-- fixture-results:end -->

---

## 6. CLI Usage & Reproducibility

Generate diagnostic reports using the MANTRA CLI:

```bash
# Run diagnostics on oral fixture with 100 NPDE simulation replicates (as `just validation` does)
cargo run --release -p mantra-cli -- diagnostics \
    fixtures/one_compartment_oral.model.json \
    fixtures/one_compartment_oral.events.json \
    --npde-replicates 100 \
    --seed 20260901 \
    --output validation/diagnostics/reports/oral_diagnostics.json

# Regenerate validation dashboard plots
python3 validation/scripts/plot_diagnostics.py .
```

Every report conforms to JSON Schema `mantra.diagnostics-report/v1alpha2`.

---

## 7. A report for every model (issue #512)

`mantra diagnostics` gives every section a model defines. A statistic that the model does not define
takes only itself out of the report: `unavailable_sections` names it, with the endpoint, the reason and,
where one exists, a command that supplies it. [`../diagnostics_capabilities/`](../diagnostics_capabilities/)
lists every model kind.

| Model | In place of the residuals | Still reported |
|:---|:---|:---|
| hidden chain | `hidden_chains`: state probabilities, occupancy, forward pseudo-residuals (`mantra decode`) | effects and their shrinkage; every residual of another endpoint |
| `geometric_distance` | `geometric_distance`: nearest point, distance and probability transform of each record | effects and their shrinkage |
| `time_to_event` | none: an event time less a hazard is no residual; `mantra vpc` compares the event times with simulated ones | effects and their shrinkage; every residual of another endpoint |
| process noise | `innovations`: each record's standardized one-step prediction error | effects and their shrinkage |
| population mixture | `mixture`: posterior class probabilities, and one report per class, each subject weighted by its probability of that class | NPDE, whose simulations draw the class |
| FREM | none needed: PRED, CWRES and NPDE are given the subject's recorded covariates (`frem`) | all, except where an ordinal covariate is recorded |
| occasion, group and nested group effects | none needed: read at the joint mode of the unit's effects, and whitened over the unit (a subject, or a whole group in member order) | all; an individual parameter with an occasion effect has no one value |

A subject that only one class admits (a FREM cell its recorded covariates give) is reported under that
class. No subject is assigned to its likeliest class.

Three things stay apart:

- A quantity the model does not define is named in `unavailable_sections` or `unavailable_residuals`.
- A subject whose evaluation failed is, under `--capture-failures`, in `evaluation_failures` with its
  stage and reason, and in the denominator. A failure in a group takes the group's members with it.
- Invalid input, and a request for a statistic no record can have (`--npde-replicates` on a hidden
  chain, `--enable-shash` where a subject has no single estimate), are errors.
