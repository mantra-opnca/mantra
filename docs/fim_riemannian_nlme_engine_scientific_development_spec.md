# Rust-Native FIM and Riemannian NLME Engine

## Scientific theory, system architecture, development plan, calibration program, feature coverage, and ecosystem positioning

**Document status:** Proposed research and development specification  
**Date:** 2026-08-30  
**Relationship to `opnca`:** Proposed sibling engine that may reuse selected data, provenance, and numerical concepts; not an extension of the validated NCA execution path  
**Primary use case:** Information-geometric analysis, Riemannian computation, and semantically portable execution of population PK/PD and nonlinear mixed-effects models  
**Primary benchmark:** Correctness, calibration, cross-runtime semantic equivalence, and practical value of FIM/Riemannian methods—not feature parity with general NLME software  

---

## Executive recommendation

Build the proposed tool as a **FIM- and Riemannian-first NLME research engine**. It should not be a tensorized copy of NONMEM, a general NONMEM replacement, or a direct competitor to FeRx.

Its purpose is to make the geometry of nonlinear mixed-effects models computationally accessible across five connected tasks:

1. **Model geometry and identifiability:** expected and observed information, eigenspectra, parameter correlations, weak directions, curvature, and boundary behavior.
2. **Commutable model execution:** one portable scientific model object that can be bound to datasets and used for simulation, fitting, information analysis, and design across compatible runtimes without maintaining hand-translated near-duplicates.
3. **Riemannian fitting and initialization:** natural-gradient/Fisher-scoring updates, manifold-aware covariance optimization, geodesic or trust-region diagnostics, and robust starting-value generation.
4. **Experimental design:** FIM evaluation, sensitivity to sampling and allocation, ordered-time/simplex optimization, robust and Bayesian design criteria, and simulation verification.
5. **Model-space research:** disciplined screening of structural mechanisms and IIV/IOV support, with explicit separation between local geometric evidence and population likelihood evidence.

Ordinary NLME machinery is still necessary, but it is **supporting scientific infrastructure**. The engine needs event processing, simulation, likelihood evaluation, conditional random effects, and one or more conventional likelihood approximations so that geometric methods have a legitimate statistical target and can be calibrated. It does not need to reproduce the entire NONMEM language, estimator catalog, or endpoint catalog.

The engine should have seven defining properties:

1. **A precise event, data-state, model, and likelihood contract.** Doses, infusions, observations, BLQ records, missing records, time-varying covariates, occasions, multiple dependent variables, and discontinuities must retain their scientific meaning through compilation and execution.
2. **A commutable model object.** The mathematical model, dataset binding, analysis request, and runtime policy must be separable. A model should cross tool boundaries through a versioned semantic representation, capability negotiation, and explicit translation evidence—not through opaque syntax conversion or a second hand-maintained implementation.
3. **Information as a first-class computational object.** Expected FIM, observed information, complete-data information, score covariance, pullback metrics, block approximations, eigenstructure, and regularized metrics must have distinct types and provenance.
4. **A product-manifold parameter model.** Positive parameters, fractions, ordered quantities, covariance matrices, random effects, and sampling schedules occupy different constrained spaces and should use appropriate charts, metrics, retractions, and diagnostics.
5. **Inference-independent scientific kernels.** Simulation, individual likelihoods, derivatives, conditional modes, population reductions, and information calculations should be reusable by conventional and Riemannian objectives, design evaluation, and calibration comparators.
6. **Hybrid batch execution rather than forced lockstep tensor execution.** Population factorization, batched linear algebra, shape bucketing, and reusable buffers are valuable. Adaptive ODE integration and irregular event histories should remain subject-local where lockstep stepping would cause wasted work or incorrect event semantics.
7. **Calibration as a shipped product.** Each geometric and commutability claim should have numerical tests, simulation calibration, cross-runtime equivalence evidence, ablation against a conventional optimizer/metric, machine-readable artifacts, and documented failure regions.

The first release should be narrow, but narrow in a geometric sense: a continuous-data PK/PD domain with sufficiently complete NLME infrastructure to validate the following coherent surface:

- multiple well-defined FIMs and approximations;
- model-manifold and covariance-manifold diagnostics;
- Riemannian/natural-gradient fitting against a declared likelihood approximation;
- robust initial-estimate refinement;
- ordered sampling-design optimization;
- curvature and practical-identifiability diagnostics;
- a versioned portable model package with explicit data bindings and translation reports;
- calibration against conventional optimizers and established FIM/design tools.

This is not “FIM as an add-on.” The FIM/metric layer is the organizing center. The likelihood and event layers exist so the metric is scientifically defined; conventional estimation exists as an oracle and comparator; broad clone-like feature coverage is intentionally subordinate.

Supporting these tasks will inevitably produce a broadly useful simulator and population objective evaluator. General-purpose execution should be treated as an expected consequence of the scientific architecture, not as a reason to suppress reusable capabilities. The boundary is that breadth does not displace the geometric and commutability cores or become a parity contest.

### Scope boundaries

The project should explicitly exclude the following from its primary roadmap:

- full NM-TRAN compatibility or behavioral reproduction of a named commercial estimator;
- broad endpoint, solver, and estimator parity with NONMEM, Monolix, Pumas, nlmixr2, or FeRx;
- routine-modeling workflow parity as a prerequisite for a useful geometric release;
- graphical model-building, reporting, or regulatory-workflow claims before the geometric methods are calibrated (G4, section 6.1, assembles evidence and makes no such claim);
- neural, variational, or high-dimensional extensions that do not test a specific information-geometric hypothesis;
- performance claims based only on language choice, iteration count, or a single favorable model.

These boundaries do not prohibit a general-purpose solver. They reserve implementation effort for the portable semantic model, information operators, manifold algorithms, diagnostics, design methods, and calibration evidence that define the product.

### Immediate decisions

| Decision | Recommendation | Reason |
|---|---|---|
| Repository relationship | Create a sibling repository/workspace | NLME inference has different scientific invariants and a much larger validation surface than NCA |
| Reuse from `opnca` | Reuse concepts and extract only genuinely generic crates | Avoid coupling a regulated-style NCA path to experimental population inference |
| Execution identity | Hybrid subject-parallel and tensor/batch kernels | Preserves event and adaptive-solver correctness while exploiting population factorization |
| Primary method surface | FIM construction, information diagnostics, Riemannian optimization, and design | This is the product, not an add-on to an estimator catalog |
| Likelihood anchor | A transparent Laplace/FOCE-style continuous-data objective | Supplies conditional modes and a deterministic target without implying NONMEM replacement scope |
| Stochastic comparator | Importance sampling and, later, a limited SAEM reference path | Tests approximation error and metric behavior; not a breadth race |
| Natural gradient | Core method after derivative/FIM validation | It is primary, but cannot precede a correctly defined objective and metric |
| First frontend | CLI plus R binding; stable JSON run bundle underneath | Supports pharmacometric workflows while keeping the core language-neutral and automatable |
| Model commutability | Versioned semantic model package, detachable data bindings, capability negotiation, and translation certificates | One model object should support multiple engines and tasks without silent semantic drift |
| Compatibility | Bidirectional adapters and fixed-point equivalence harnesses | Conventional engines are execution partners and calibration references, not target products to clone |
| Primary differentiator | A portable geometric laboratory spanning fitting, identifiability, and design | Geometry and model commutability reinforce one another: the same model can be interrogated without rebuilding it in each tool |

---

## 1. What should carry forward from `opnca`

The most transferable part of `opnca` is not a particular NCA metric. It is the discipline of making scientific state, execution policy, quality status, and provenance explicit.

### 1.1 Concepts worth retaining

- **Actual time as first-class data.** Nominal time may label a schedule, but event integration and observation evaluation use actual time unless a model explicitly says otherwise.
- **Orthogonal state rather than overloaded `NaN`.** Structural absence, missingness, censoring, exclusion, dose events, and observed values are different states.
- **Named axes and shape-aware execution.** Subject, occasion, endpoint, time, random-effect draw, simulation replicate, and quadrature/sample axes should be visible in contracts even when an implementation uses views, segmentation, or tiled buffers.
- **Reference and production implementations.** A transparent profile-wise reference path is an important oracle for batch kernels and performance attribution.
- **Machine-readable provenance.** Results must say which model, estimator, numerical policies, tolerances, seeds, data transformations, and software versions produced them.
- **Honest negative calibration.** The current FIM screening work reports weak exact recovery and coverage for several complex mechanisms. This is evidence of good validation practice, not a defect to hide.
- **Explicit experimental estimands.** Model-assisted, imputed, censored-likelihood, and observed-only results should never be silently combined.

### 1.2 Concepts that should not be transferred literally

The NCA rule that production scientific calculation should not dispatch profile-by-profile does not generalize cleanly to NLME ODE integration. Conditional on population parameters, the NLME likelihood does factor by subject, but subjects commonly have:

- different dose and covariate event histories;
- different observation times and endpoints;
- different stiffness and local error-control requirements;
- different conditional random-effect modes;
- different numbers of occasions and random effects;
- different BLQ and missingness patterns.

Forcing every subject through a single adaptive step sequence can make the hardest subject dictate the work for the entire batch. A better definition of “batch native” is:

> The model compiler exposes complete population operations and named axes, while the execution planner may choose subject tasks, shape buckets, SIMD kernels, batched factorizations, segmented reductions, or accelerator kernels according to the mathematical operation and measured workload.

This remains operator-oriented without turning “no subject loop” into a scientific constraint.

### 1.3 The existing FIM work is the scientific seed, not a finished population method

The FIM screening code in `opnca` currently explores a compositional structural space and produces local information, condition numbers, curvature diagnostics, initial estimates, and cohort screening summaries. Its checked-in calibration also establishes important limits:

- strong exact recovery for simpler IV and first-order oral scenarios;
- weak recovery for several rich absorption, EHR, and higher-compartment scenarios;
- coverage values that are conditional on fitted/estimable cases;
- independent-subject screening that is explicitly not an NLME likelihood.

The proposed engine should generalize this work from independent-profile geometry to **hierarchical population geometry**. That means retaining the compositional model and FIM ideas while replacing ad hoc pooling with an explicit NLME generative model, population objective, random-effect integration/approximation, and population-level information calculation.

The existing implementation supplies the first research hypotheses:

1. NCA-anchored and information-scaled updates may generate robust initial values.
2. FIM eigenspectra and curvature may identify overparameterized structures earlier than likelihood criteria alone.
3. Cohort patterns in local geometry may suggest a shared structural model and plausible IIV support.
4. Ordered-time Riemannian optimization may improve sampling designs without collision-prone projections.
5. A compositional structure grammar may permit calibrated mechanism screening across administration, input, disposition, elimination, and recirculation choices.

These are not peripheral utilities: validating them is a central purpose of the new engine. However, the current selected structures, pooled parameter values, GIC, CRLB bands, and IIV gates must remain labeled as local/screening evidence until population-level calibration shows what they mean. The engine should test whether geometric proposals improve structure recovery, initialization, convergence, uncertainty, and experimental design relative to prespecified baselines.

The goal is not to suppress failures. The weak existing recovery for several richer mechanisms should define the initial challenge set and motivate population-aware FIMs, robust criteria, model averaging, or explicit “indeterminate” outcomes.

Relevant internal sources are the [`opnca` tensor specification](https://github.com/mantra-opnca/opnca/blob/main/docs/opnca_tensor_native_specification.md), [information-geometry report](https://github.com/mantra-opnca/opnca/blob/main/docs/opnca_information_geometry_research.md), [FIM calibration report](https://github.com/mantra-opnca/opnca/blob/main/validation/ml/fim_analysis/README.md), and [issue #35](https://github.com/mantra-opnca/opnca/issues/35).

---

## 2. Scientific target

### 2.1 Generative model

For subject \(i=1,\ldots,N\), let:

- \(y_i\) be the observed data across times and endpoints;
- \(e_i\) be the ordered dose, covariate, reset, and observation event history;
- \(x_i(t)\) be the latent structural-model state;
- \(\theta\) be fixed population parameters;
- \(\eta_i\) be between-subject random effects;
- \(\kappa_{io}\) be optional between-occasion random effects;
- \(\Omega\) and \(\Pi\) be their covariance matrices;
- \(\sigma\) denote residual/error-model parameters.

An event-driven structural model is

$$
\frac{dx_i(t)}{dt}=f\!\left(t,x_i(t),p_i(t),z_i(t);\theta\right),
$$

with event actions

$$
x_i(t_j^+)=a\!\left(x_i(t_j^-),e_{ij},p_i(t_j),\theta\right),
$$

and individual parameters defined through an explicit transformation

$$
p_i(t)=g\!\left(\theta,\eta_i,\kappa_{io(t)},z_i(t)\right).
$$

The observation model for endpoint \(d\) is

$$
y_{ijd}\sim p_d\!\left(y\mid h_d(t_{ij},x_i(t_{ij}),p_i(t_{ij})),\sigma_d,z_i(t_{ij})\right).
$$

The subject marginal likelihood is

$$
L_i(\Theta)=
\int\!\int
p(y_i\mid \eta_i,\kappa_i,e_i,\Theta)
p(\eta_i\mid\Omega)
p(\kappa_i\mid\Pi)
\,d\kappa_i\,d\eta_i,
$$

where \(\Theta=(\theta,\Omega,\Pi,\sigma)\). Under independent subjects,

$$
\ell(\Theta)=\sum_{i=1}^{N}\log L_i(\Theta).
$$

This factorization is the core parallel-computing opportunity. It does not imply that the random-effects integral, conditional mode, event integration, or derivatives are ordinary tensor reductions.

### 2.2 Transformations and constraints

The model intermediate representation must distinguish a scientific parameter from its unconstrained optimizer coordinate. Typical defaults include:

- log coordinates for positive parameters;
- logit or probit coordinates for fractions;
- Cholesky-factor or standard-deviation/correlation coordinates for covariance matrices;
- ordered transforms for thresholds;
- simplex coordinates for mixture probabilities;
- optional user-defined smooth transforms.

Every estimate, gradient, Hessian, covariance, and reported standard error must declare its coordinate system. Delta-method transformations back to the reported scale must use the same transformation Jacobian used by the model compiler.

### 2.3 Observation likelihoods

The likelihood layer should be a registry of typed observation families, not hard-coded residual formulas inside estimators.

Initial continuous-data support should include:

- additive normal;
- proportional normal;
- combined additive/proportional normal;
- lognormal;
- Student-t or another robust continuous likelihood as a later extension;
- correlated residual blocks where scientifically justified.

For a left-censored observation with lower quantification limit \(L_{ijd}\), the contribution is a CDF term, for example

$$
\log p(y_{ijd}\le L_{ijd}\mid \eta_i,\Theta)
=\log F_d\!\left(L_{ijd};\mu_{ijd},\sigma_d\right),
$$

not a density evaluated at a substituted value. Missing observations contribute no observation likelihood unless a separate missingness model is explicitly declared. BLQ, missing, excluded, and structural-absence records must remain distinct in the data IR.

Later likelihood families should include:

- binary, nominal, ordinal, count, and bounded outcomes;
- single and repeated time-to-event likelihoods with right/left/interval censoring;
- joint longitudinal/event models;
- mixture and latent-class models;
- transformed and multivariate observation models.

### 2.4 Conditional random effects

For FOCEI/Laplace methods, each individual evaluation requires a conditional mode

$$
\hat\eta_i(\Theta)=
\arg\min_{\eta_i}
\left\{-\log p(y_i\mid\eta_i,\Theta)
-\log p(\eta_i\mid\Omega)\right\}.
$$

This inner optimization must expose:

- objective, gradient, and Hessian in eta coordinates;
- convergence status and reason;
- active bounds or transform saturation;
- condition number and factorization status;
- warm-start provenance;
- retry or fallback history;
- exact event/solver failure context.

Conditional modes are not merely diagnostic EBEs. Their accuracy affects the population approximation, outer gradients, covariance, and reproducibility. Inner tolerances therefore require estimator-level calibration rather than being treated as generic optimizer preferences.

### 2.5 Approximate and stochastic inference

No practical estimator solves every NLME marginal integral exactly. The engine should make each approximation explicit.

#### FO/FOCE/FOCEI/Laplace

These methods use local expansion or Laplace approximation around fixed or conditional random effects. A transparent Laplace/FOCE-style approximation should be the first population **objective anchor** because it provides:

- a deterministic objective for differential testing;
- conditional modes and shrinkage diagnostics;
- a demanding derivative and event-processing test;
- a common fixed-parameter comparison target across NONMEM, nlmixr2, Pumas, OpenPMX, and FeRx;
- a foundation for observed-Hessian and sandwich covariance calculations.

The purpose is to define a differentiable hierarchical objective on which information metrics and Riemannian optimizers can be tested. Full behavioral compatibility is not required. The implementation must document precisely which terms are included in the objective and derivatives. “FOCEI-compatible” is insufficient because implementations differ in parameterization, interaction handling, finite-difference versus analytic derivatives, inner tolerance, and covariance conventions.

#### SAEM

SAEM treats random effects as latent data, combines MCMC simulation with stochastic approximation of sufficient statistics, and performs a maximization step. A generic representation is

$$
s_k=s_{k-1}+\gamma_k\left(S(y,\eta^{(k)})-s_{k-1}\right),
$$

followed by

$$
\Theta_k=\arg\max_{\Theta} Q(\Theta;s_k).
$$

SAEM is an optional later reference path for complete-data/Louis information and for auditing Laplace-based geometry in strongly nonlinear cases. If implemented, it should come only after the same model, event, and complete-data likelihood kernels can be independently evaluated. Validation must include MCMC mixing, acceptance behavior, burn-in sensitivity, stochastic approximation schedules, seed reproducibility, convergence stability, and final likelihood evaluation.

#### Importance sampling and SIR

Importance sampling is valuable for:

- evaluating or refining a marginal objective after SAEM;
- comparing likelihood approximations;
- estimating uncertainty when Hessian-based covariance is unreliable;
- serving as a bridge between FOCEI and more expensive integration.

Diagnostics must include effective sample size, weight concentration, proposal mismatch, repeated-seed variability, and failure when the conditional posterior is poorly covered.

#### Variational inference

Variational EM or full-Bayes variational inference maximizes an evidence lower bound

$$
\mathcal L(q,\Theta)=
\mathbb E_q[\log p(y,\eta\mid\Theta)]
-\mathbb E_q[\log q(\eta)].
$$

It is an approximation to a different optimization target than the exact marginal log likelihood. It should be an experimental estimator until calibrated against quadrature, importance sampling, SAEM plus likelihood evaluation, or Bayesian sampling over scenarios where posterior shape, tail behavior, and random-effect correlations are known.

Natural gradients may be especially useful for variational covariance parameters, but their value must be assessed through ELBO progress, posterior-moment error, predictive calibration, and end-to-end runtime—not iteration count alone.

### 2.6 Four information matrices that must not be conflated

The proposal should use distinct types and names for:

| Quantity | Typical role | Main risk if conflated |
|---|---|---|
| Expected design FIM | Design evaluation and prior identifiability | Predictive precision mistaken for realized-data uncertainty |
| Observed negative Hessian | Local covariance after estimation | Numerical curvature mistaken for expected information |
| Outer-product/score matrix | Sandwich covariance and diagnostics | Misspecification-robust term mistaken for Hessian |
| Complete-data/Louis information | Information recovery in EM/SAEM | Monte Carlo/stochastic approximation error hidden |

Natural-gradient preconditioners may use exact, expected, empirical, block-diagonal, damped, or low-rank metrics. The run bundle must identify which one was used. A preconditioner that improves optimization does not automatically provide a valid covariance estimate.

### 2.7 The NLME parameter space as a product manifold

The full parameter domain is not naturally one Euclidean vector space. A useful formalization is a product manifold

$$
\mathcal M =
\mathcal M_{\mathrm{fix}}
\times \mathcal S_{++}^{q}
\times \mathcal S_{++}^{r}
\times \mathcal M_{\mathrm{res}}
\times \mathcal M_{\mathrm{design}},
$$

where:

- \(\mathcal M_{\mathrm{fix}}\) contains fixed effects, itself a product of unconstrained, positive, bounded, fractional, or ordered factors;
- \(\mathcal S_{++}^{q}\) is the symmetric-positive-definite manifold for IIV covariance \(\Omega\);
- \(\mathcal S_{++}^{r}\) is the corresponding IOV covariance space when present;
- \(\mathcal M_{\mathrm{res}}\) contains residual and observation-model parameters;
- \(\mathcal M_{\mathrm{design}}\) contains ordered sampling times, allocations, doses, or other design variables.

This framing separates three ideas that are often blurred:

1. a **coordinate chart**, such as log-transforming clearance;
2. a **Riemannian metric**, such as a Fisher pullback metric or affine-invariant SPD metric;
3. an **optimization mechanism**, such as retraction-based trust region or line search.

Log coordinates alone are useful but do not make an optimizer a natural-gradient method. Conversely, an exact Fisher metric is coordinate-invariant in theory, but finite precision, damping, approximate information, and retraction choices can materially affect the implemented trajectory.

**Terminology warning:** “Riemannian nonlinear mixed-effects model” is already used in other fields for mixed-effects models whose outcomes or trajectories are themselves manifold-valued, including neuroimaging deformation models. This project instead applies information geometry and Riemannian optimization to the parameter, covariance, and design spaces of conventional pharmacometric NLME models. Publications should state that distinction explicitly.

### 2.8 Metric construction

For a declared approximate or exact subject likelihood \(p_i(y_i\mid\Theta)\), the population Fisher metric is conceptually

$$
G(\Theta)
=\sum_{i=1}^{N}
\mathbb E_{Y_i\sim p_i(\cdot\mid\Theta)}
\left[s_i(\Theta)s_i(\Theta)^\top\right],
\qquad
s_i(\Theta)=\nabla_{\Theta}\log p_i(Y_i\mid\Theta).
$$

The engine should implement a family of explicitly named metric providers:

| Metric provider | Construction | Primary use |
|---|---|---|
| `ObservedHessian` | \(-\nabla^2\ell(\Theta;y)\) | Local realized-data geometry and covariance diagnostics |
| `ScoreOuterProduct` | \(\sum_i s_i s_i^\top\) | Empirical geometry and sandwich component |
| `ExpectedFimAnalytic` | Sensitivity-based expectation under a supported model | Fast design and local identifiability |
| `ExpectedFimMonteCarlo` | Simulated outcomes/random effects and score covariance | General models and approximation audit |
| `LaplacePullback` | Metric induced by a Laplace/FOCE-style marginal approximation | Natural-gradient population fitting |
| `CompleteDataLouis` | Conditional expected Hessian minus score variance | SAEM/latent-data research |
| `GaussNewton` | Weighted prediction Jacobian cross-product | Stable positive-semidefinite local metric |
| `HybridDamped` | Named base metric plus damping/diagonal/low-rank policy | Robust optimization near singularity |

Each result should include the parameter chart, evaluation point, expectation distribution, random-effect treatment, censoring treatment, residual-error assumptions, approximation order, symmetry error, eigenvalues, rank estimate, condition number, and regularization applied.

For the common first-order Gaussian design approximation, let

$$
Y_i\approx \mathcal N\{\mu_i(\Theta),V_i(\Theta)\},
\qquad
V_i=H_i\Omega H_i^\top+R_i,
$$

where \(H_i\) is the sensitivity of predictions to individual random effects and \(R_i\) is residual covariance. A standard expected-information element is

$$
G_{i,ab}
=
\frac{\partial\mu_i^\top}{\partial\Theta_a}
V_i^{-1}
\frac{\partial\mu_i}{\partial\Theta_b}
+\frac{1}{2}\operatorname{tr}\!\left(
V_i^{-1}\frac{\partial V_i}{\partial\Theta_a}
V_i^{-1}\frac{\partial V_i}{\partial\Theta_b}
\right).
$$

This is a useful fast metric and design approximation, not the universal population FIM. Censoring, non-Gaussian endpoints, strong nonlinear random-effect propagation, and parameter-dependent residual variance can require different analytic terms or Monte Carlo score expectations. The engine should make these choices swappable and empirically compare them on the same scenarios.

The central computational abstraction is not `Matrix<f64>`. It is an `InformationOperator` that can provide:

- matrix materialization when small;
- matrix-vector products when large;
- factorizations or linear solves;
- log-determinant and rank diagnostics;
- block contributions by subject, endpoint, parameter family, and occasion;
- transformations between optimizer and report coordinates.

### 2.9 Natural-gradient and Riemannian optimization

Given objective \(J(\Theta)=-\ell(\Theta)\), the natural direction solves

$$
\left(G(\Theta)+\lambda R(\Theta)\right)v
=\nabla J(\Theta),
$$

and updates through a retraction

$$
\Theta_{k+1}=\operatorname{Retr}_{\Theta_k}(-\alpha_k v_k).
$$

The implementation should solve the linear system; it should not form \(G^{-1}\). The damping \(\lambda R\), trust radius, factorization, rank truncation, and retraction are part of the method definition.

At least four optimizers should exist for controlled ablation:

1. transformed-coordinate Euclidean BFGS/L-BFGS baseline;
2. Gauss-Newton/Fisher-scoring baseline;
3. damped natural-gradient line-search method;
4. Riemannian trust-region method on the product manifold.

Comparison endpoints should include objective accuracy, final parameter error, failed/false convergence, sensitivity to units and parameterization, number and cost of model evaluations, metric construction cost, and wall time. Fewer iterations alone is not success when each metric step is expensive.

### 2.10 Geometry of covariance parameters

Covariance matrices deserve more than Cholesky coordinates passed to a generic optimizer. Candidate geometries for \(\Omega\in\mathcal S_{++}^{q}\) include:

- affine-invariant metric;
- log-Euclidean metric;
- Fisher metric for multivariate normal covariance;
- Cholesky-coordinate pullback metric;
- structured block or correlation/scale product metrics.

The engine should compare these rather than assume one is universally best. Required stress cases include near-zero variances, high correlations, block-diagonal truth, unnecessarily dense Omega, sparse information, and covariance parameters near a positive-definite boundary.

Outputs should distinguish:

- optimizer coordinates;
- covariance and correlation matrices;
- geodesic or chart distance to the boundary;
- eigenvalue/rank diagnostics;
- whether damping or eigenvalue floors changed the fitted target or only the step computation.

### 2.11 Curvature, sloppiness, and geodesic diagnostics

FIM eigenvalues reveal local sensitivity directions, but “sloppy” directions are not automatically non-identifiable, and a high condition number is coordinate-dependent unless interpreted with a declared metric. The engine should provide several related diagnostics:

- eigenvalues/eigenvectors and parameter loadings;
- effective rank under explicit thresholds;
- profile likelihood along weak directions;
- prediction change along metric-normalized directions;
- Bates–Watts parameter-effects and intrinsic curvature where its nonlinear-regression assumptions apply;
- geodesic paths toward boundaries or alternative structures;
- subject/endpoint/design contributions to weak directions;
- stability under reparameterization and data perturbation.

Extending Bates–Watts curvature from individual nonlinear regression to a marginal NLME expectation manifold is a research problem, not a direct code translation. The specification should require a derivation for the chosen manifold, coordinate/metric conventions, and simulation evidence linking the diagnostic to actual interval or approximation failure.

### 2.12 Experimental design as manifold optimization

For design \(\xi\), parameter prior/distribution \(\pi(\Theta)\), and information \(G(\xi,\Theta)\), support criteria such as:

$$
\Phi_D(\xi)=\mathbb E_{\pi}\left[\log\det G(\xi,\Theta)\right],
$$

$$
\Phi_A(\xi)=-\mathbb E_{\pi}\left[\operatorname{tr}\{W G(\xi,\Theta)^{-1}\}\right],
$$

and prediction- or estimand-specific criteria

$$
\Phi_c(\xi)=-c^\top G(\xi,\Theta)^{-1}c.
$$

Ordered sampling times occupy an open simplex. The log-gap/barrier-Hessian work from `opnca` is a direct starting point, but the new engine should extend design variables to:

- multiple groups and sampling schedules;
- discrete allocation counts;
- dose and occasion choices;
- fixed and optional sampling times;
- clinical feasibility windows and minimum spacing;
- dropout and BLQ-aware expected information;
- robust, Bayesian, and compound criteria;
- specific PK/PD or NCA-derived estimands.

The design optimizer should separate continuous Riemannian moves from discrete allocation/search decisions. Every proposed design must be verified by simulation-estimation, because local FIM gains do not guarantee empirical bias, coverage, convergence, or operational feasibility.

### 2.13 Population-aware geometric model screening

The compositional model-search idea should be reformulated as a staged evidence system:

1. **Feasibility:** route/event compatibility and sufficient data support.
2. **Local geometry:** individual or pooled conditional FIM, curvature, and boundary diagnostics.
3. **Population geometry:** information and weak directions under a declared NLME approximation.
4. **Likelihood evidence:** objective differences, uncertainty, and predictive checks.
5. **Stability evidence:** sensitivity to initialization, subjects, sampling, and residual model.
6. **Decision:** preferred, plausible alternative, or geometrically indeterminate.

The last category is essential. A geometric engine should be better than a clone at explaining *why the data cannot distinguish models*, not merely faster at naming a winner.

---

## 3. Data and event model

### 3.1 Canonical record semantics

The ingest layer should accept common long-form pharmacometric data and compile it into a canonical event IR. The external column vocabulary may include:

| Domain | Example fields |
|---|---|
| Identity | `ID`, study, cohort, arm, sequence, period |
| Time | actual `TIME`, optional nominal time, date/time origin, time-after-dose |
| Event | `EVID`, `AMT`, `RATE`, `DUR`, `CMT`, reset/steady-state/additional-dose flags |
| Observation | `DV`, `MDV`, `DVID`, endpoint, `CENS`, `LLOQ`, exclusion reason |
| Variability | occasion, inter-occasion level, nested grouping variables |
| Covariates | static and time-varying numeric/categorical covariates plus interpolation policy |
| Units | explicit per-field units and conversion provenance |

The parser should not make scientific decisions based only on missing numeric values. It should compile records into explicit event variants such as:

- `BolusDose`;
- `InfusionStart` and `InfusionStop`;
- `Observation`;
- `CensoredObservation`;
- `MissingObservation`;
- `CovariateChange`;
- `StateReset`;
- `OccasionBoundary`;
- `ModelDiscontinuity`;
- `EndOfFollowup`.

### 3.2 Deterministic event ordering

Simultaneous records require a documented priority order. For example, a predose sample at the same nominal timestamp as a dose differs from a postdose sample. The model compiler should require or derive an unambiguous `before`/`after` relation and retain it in provenance.

Calibration fixtures must cover:

- observation immediately before versus after bolus;
- infusion start/stop at an observation time;
- reset plus dose;
- multiple doses at one timestamp;
- occasion transition at a dose;
- covariate update at an event;
- tied actual times with explicit ordering;
- zero-duration or invalid infusion requests.

### 3.3 Ragged populations and execution planning

The canonical representation should have two levels:

1. a **segmented event store** with subject offsets and exact record order;
2. optional **dense or bucketed views** for operations that benefit from regular shapes.

This avoids padding every event history to the longest subject while allowing batch kernels for:

- analytical compartment solutions;
- residual likelihood evaluation;
- random-effect transforms;
- small Hessian factorizations;
- score and information reductions;
- replicated simulations;
- quadrature, importance, or variational draw axes.

### 3.4 Dataset validation

Validation should be divided into:

- **fatal semantic errors:** invalid event ordering, impossible units, negative dose, unknown compartment, inconsistent endpoint definition;
- **model-dependent errors:** missing infusion duration, covariate unavailable when referenced, unidentifiable endpoint mapping;
- **warnings:** nominal/actual time discrepancy, duplicates resolved by policy, extreme covariate extrapolation;
- **informational diagnostics:** counts by event/state, BLQ fraction, observations per subject and occasion, dose-history summary.

No record should be silently dropped or transformed.

### 3.5 Data-binding profiles

Model commutability fails if every destination engine still requires a new analysis dataset and a new set of hidden preprocessing assumptions. A reusable data-binding profile should map a source table or stream into the canonical record model without modifying the scientific model.

The profile may declare:

- source columns and semantic roles such as subject, time, event, amount, compartment, endpoint, censoring, and occasion;
- unit conversions, categorical value maps, endpoint/compartment aliases, and nominal-versus-actual time;
- event priorities, infusion-duration/rate interpretation, covariate interpolation, and missing/BLQ states;
- derivation provenance and source-row lineage;
- validation expectations such as allowed routes, endpoints, units, categories, and subject-level invariants.

Binding should produce a canonical event/observation stream, a structured validation report, and a semantic fingerprint. Two differently arranged datasets should be considered equivalent only when their bound canonical streams agree. Arbitrary transformations that change the scientific estimand or model meaning belong in a versioned upstream data derivation, not in an opaque binding hook.

---

## 4. Model intermediate representation

### 4.1 Requirements

The model IR should be a typed graph, not executable text embedded directly in an estimator. It must represent:

- stable semantic identifiers, units, population parameters, bounds, priors, and transforms;
- covariance structures and named random effects;
- individual parameter equations;
- analytical compartment models or arbitrary differential equations;
- algebraic outputs and endpoint likelihoods;
- dose routes and compartment mappings;
- time-varying covariate interpolation;
- state and parameter discontinuities;
- multiple dependent variables;
- derived variables requested for output;
- estimator-independent simulation behavior;
- extension nodes whose semantics are declared without forcing every runtime to implement them.

### 4.2 Compilation stages

```text
User model / imported model
        -> parsed syntax tree
        -> typed scientific IR
        -> unit and shape checks
        -> event/endpoint binding
        -> derivative plan
        -> executable model plan
        -> estimator-specific evaluation plan
```

Each stage should emit structured diagnostics with source locations. The typed IR, not the original DSL, is the stable reproducibility boundary.

### 4.3 Frontend strategy

Avoid making a new DSL the first major project. Begin with one minimal declarative syntax or Rust builder plus adapters. Candidate adapters include:

- an R model builder;
- a JSON/YAML model interchange format;
- PharmPy model conversion where semantics are representable;
- later import from nlmixr2/RxODE syntax or constrained NM-TRAN subsets.

Compatibility should be reported as a capability matrix. Unsupported constructs should fail explicitly rather than being approximated without notice.

### 4.4 Model commutability contract

In this specification, a model is **commutable** when the same versioned scientific artifact can be interpreted by more than one compatible runtime without manual reconstruction, and the claimed equivalence can be tested at shared data and parameter values. This is stronger than parsing another tool's syntax and weaker than claiming that different estimation algorithms will follow identical paths.

The portable artifact should keep four layers distinct:

| Layer | Contains | Must not silently contain |
|---|---|---|
| Scientific model | States, equations, algebraic outputs, parameters, random effects, covariance structures, likelihoods, derived quantities | Dataset column names, optimizer settings, engine-specific code |
| Data-binding profile | Semantic roles, column mappings, units, category encodings, event priorities, covariate interpolation, censoring/missingness rules | Changes to model equations or residual-error meaning |
| Analysis request | Simulation, objective, information metric, optimizer, design criterion, requested outputs | Backend-specific numerical shortcuts |
| Runtime policy | Solver/backend, tolerances, precision, parallelism, RNG and reproducibility policy | Undeclared changes to the scientific target |

The model package should contain:

- a canonical, schema-versioned typed IR and semantic hash;
- source-language text or AST plus source maps when imported;
- parameter, state, endpoint, compartment, random-effect, occasion, and covariate identities with units;
- one or more detachable data-binding profiles;
- declared extension namespaces rather than a lowest-common-denominator core;
- import/export provenance and a construct-by-construct translation report;
- capability requirements and optional features;
- small reference fixtures with parameter values, events, predictions, likelihood contributions, derivatives, and information products where available.

Adapters should negotiate capabilities and classify every construct as:

1. **exact:** directly representable with the same semantics;
2. **equivalent rewrite:** a different representation with demonstrated fixed-point equivalence;
3. **lossy:** export is possible only after an explicit, user-approved semantic change;
4. **unsupported:** translation stops with a structured explanation.

The default policy must reject lossy conversion. An exported model should carry its translation report so that another runtime or reviewer can identify renamed parameters, changed charts, expanded helper states, altered event conventions, or unsupported diagnostics. A successful parse is not evidence of commutability.

The first adapter target should be chosen for semantic leverage rather than market coverage. PharmPy is attractive because it already represents pharmacometric models as manipulable objects; an R-side builder or nlmixr2/RxODE path would then test a meaningfully different ecosystem. NM-TRAN import can be valuable, but full round-trip preservation of arbitrary control-stream code should not be promised.

The project should build on, not ignore, prior interchange work. PharmML was designed as an open, tool-independent exchange representation for pharmacometric models, trial designs, and modeling steps. PharmPy provides a current executable model-object abstraction and conversions among generic, NONMEM, nlmixr, and RxODE-oriented forms. Phase 0 should compare the proposed semantic IR against both at the construct and ontology level before defining a new format. PharmML may supply schema and semantic lessons; PharmPy may supply the most practical initial object adapter. The added requirement here is a commutability evidence layer—detachable data bindings, capability negotiation, semantic fingerprints, and fixed-point equivalence tests—which should remain required even if an established interchange representation is reused. See the [PharmML paper](https://doi.org/10.1002/psp4.57), [DDMoRe Foundation](https://www.ddmore.foundation/), and [PharmPy model documentation](https://pharmpy.github.io/latest/model.html).

### 4.5 Solver abstraction

The solver layer should support:

- analytical linear-compartment solutions;
- adaptive nonstiff and stiff ODE solvers;
- dense output at observation times;
- exact scheduled stop times and event boundaries;
- forward sensitivities;
- adjoint sensitivities where beneficial;
- independent tolerance control for states and sensitivities;
- optional DAE/DDE/SDE extensions only after core validation.

`diffsol` is a strong candidate because it exposes BDF/SDIRK methods, events, dense output, and forward/adjoint sensitivities. `pharmsol` should also be evaluated as a reusable pharmacometric simulation layer or interoperability target rather than rebuilding overlapping dose/event/model behavior by default. The choice should be made through a time-boxed architectural spike with the event and derivative fixtures in this document, not by a feature checklist alone. See the [diffsol repository](https://github.com/martinjrobins/diffsol), [diffsol JOSS paper](https://doi.org/10.21105/joss.09384), [pharmsol repository](https://github.com/LAPKB/pharmsol), and [pharmsol JOSS paper](https://doi.org/10.21105/joss.10580).

---

## 5. Execution architecture

### 5.1 Core computational decomposition

At a fixed population parameter vector, the production path should resemble:

```text
population parameters
        -> parameter transforms and covariance factors
        -> parallel/bucketed subject evaluations
             -> event-aligned structural solve
             -> endpoint predictions
             -> observation likelihood
             -> eta objective/gradient/Hessian or latent draw statistics
        -> stable population reduction
        -> estimator update
        -> covariance/information/diagnostics
```

The subject evaluator is a pure, cache-aware scientific kernel. Estimators orchestrate it; they do not reimplement event handling or observation likelihoods.

### 5.2 Proposed Rust workspace

| Crate/module | Responsibility |
|---|---|
| `*-types` | Stable IDs, arrays/views, units, status, provenance, result schemas |
| `*-data` | Dataset parsing, validation, segmentation, state masks |
| `*-events` | Canonical event IR, ordering, dose/covariate/occasion compilation |
| `*-model-ir` | Typed model graph, transforms, covariance structures, endpoint definitions, canonicalization |
| `*-model-package` | Versioned portable artifact, data-binding profiles, capability requirements, semantic hashes, fixtures |
| `*-solver` | Analytical models, ODE adapter, event landing, dense output |
| `*-likelihood` | Continuous/censored and later discrete/TTE likelihoods |
| `*-derivatives` | AD/sensitivity plans, finite-difference oracle, derivative QA |
| `*-subject` | Conditional objective, EBE optimization, subject diagnostics |
| `*-population` | Stable reductions, scheduling, caching, reproducible parallelism |
| `*-objective` | Transparent Laplace/FOCE-style and complete-data population objectives |
| `*-information` | Information operators, contributions, approximations, factorizations, transformations |
| `*-manifolds` | Product factors, charts, metrics, retractions, transports, boundary diagnostics |
| `*-riemann` | Natural-gradient, Fisher-scoring, line-search, and trust-region methods |
| `*-geometry` | Eigenspectra, rank, curvature, geodesics, profiles, contribution analysis |
| `*-design` | Expected information, design criteria, ordered-time and allocation optimization |
| `*-screening` | Compositional model space and population-aware geometric evidence synthesis |
| `*-covariance` | Hessian, score, sandwich, transformation, and uncertainty comparators |
| `*-importance` | Marginal-likelihood and posterior-geometry reference calculations |
| `*-saem-reference` | Optional MCMC/latent-data comparator and Louis-information research |
| `*-simulation` | Deterministic and stochastic population simulation |
| `*-diagnostics` | Predictions, residuals, shrinkage, VPC inputs, influence |
| `*-reference` | Simple independent evaluators and high-precision fixtures |
| `*-validation` | Scenario runner, comparator adapters, artifact manifest |
| `*-cli` | Batch execution and run-bundle creation |
| `*-r` | R bindings and ergonomic objects |
| `*-interop` | Bidirectional converters, capability negotiation, source maps, translation certificates |
| `*-research` | VEM, neural-scale inference beyond the G3 envelope, alternative geometries, and other uncalibrated methods |

The prefix should be chosen after the repository name is settled. Research features should not become dependencies of the core estimation path.

### 5.3 Backend and linear algebra

Use narrow traits around required operations rather than exposing a general tensor framework throughout the scientific API. Likely needs include:

- small dense Cholesky/LDLT/QR/SVD operations for random-effect Hessians;
- stable log-determinants and triangular solves;
- symmetric eigenanalysis for diagnostics;
- sparse or matrix-free solves for large research models;
- deterministic reductions;
- optional batched small-matrix kernels.

`faer` is a plausible CPU linear-algebra backend, but every algorithm should request operations through numerical contracts that declare symmetry, definiteness assumptions, fallback behavior, and conditioning status. Never compute a matrix inverse when a factorization/solve is sufficient.

### 5.4 Parallelism and reproducibility

Parallel execution must specify:

- deterministic subject and replicate indexing;
- counter-based or splittable RNG streams keyed by run/subject/occasion/replicate;
- stable summation or reproducible reduction modes;
- thread count and scheduler in provenance;
- tolerance for cross-platform floating-point differences;
- a strict reproducibility mode and a faster relaxed mode if needed.

Bitwise identity across hardware is not always practical. The claim should instead be precise: same scientific input, seed map, numerical mode, and platform class produce results within declared tolerances, with deterministic failures and status codes.

---

## 6. Geometric and commutability feature coverage plan

### 6.1 Release tiers

- **G0 — Portable geometric numerical kernel:** canonical model package, data bindings, model/event simulation, sensitivities, likelihood, information operators, manifold primitives, and analytical fixtures.
- **G1 — Population geometry and commutability release:** continuous-data Laplace/FOCE-style objective; multiple continuous endpoints/analytes (#46; reclassified from G3 — the matrix row below is required at G1); first bidirectional adapter; expected/observed metrics; natural-gradient and Riemannian optimization; eigenspectrum, curvature, and initialization analyses; CLI/R and calibration bundle.
- **G2 — Design and screening release:** ordered-time/group design, robust/Bayesian criteria, compositional model-space evidence, population-aware IIV proposals, simulation verification, and established-tool comparisons.
- **G3 — Broader hierarchical geometry:** BLQ/IOV information, importance-based metric audits, stochastic/Louis information, higher-dimensional or approximate metrics, and bounded declarative neural covariate/structural/ODE components with one validated scalable `LaplaceContinuous` fitting route for their tested envelope (#56/#103; reclassified from X on 2026-11-18).
- **G4 — Regulatory-facing evidence and reuse support** (added for #328): assembly of existing, pinned results against a declared context of use, with criteria declared before the results, applicability to other uses, and a packet that verifies offline ([`mmf.md`](mmf.md)). It adds no scientific method, changes no G0–G3 exit criterion, and supplies no evidence for another tier. Its outputs record evidence and gaps and claim no regulatory decision. The matrix below has no G4 column, because no capability in it depends on this tier.
- **X — Exploratory research:** variational geometry, neural-scale inference beyond the G3 envelope (general variational inference, $10^4$–$10^5+$ weights, amortized inference; #55/#58/#177), discrete/TTE geometry, nonparametric manifolds, and accelerator backends.

These are research-capability tiers, not claims of parity with general-purpose NLME packages.

### 6.2 Capability matrix

| Capability | G0 | G1 | G2 | G3/X |
|---|:---:|:---:|:---:|:---:|
| One-, two-, three-compartment analytical PK | ✓ | ✓ | ✓ | ✓ |
| Arbitrary ODE model | ✓ | ✓ | ✓ | ✓ |
| Bolus, infusion, oral, repeated dosing | ✓ | ✓ | ✓ | ✓ |
| Event discontinuities and resets | ✓ | ✓ | ✓ | ✓ |
| Static and time-varying covariates | ✓ | ✓ | ✓ | ✓ |
| Versioned canonical model package | ✓ | ✓ | ✓ | ✓ |
| Detachable data-binding profiles | ✓ | ✓ | ✓ | ✓ |
| Capability negotiation and translation report | prototype | ✓ | ✓ | ✓ |
| Bidirectional adapter with semantic round-trip tests | prototype | ✓ | ✓ | ✓ |
| Cross-runtime prediction/likelihood fingerprints | prototype | ✓ | ✓ | ✓ |
| Full/block-diagonal IIV covariance | kernel | ✓ | ✓ | ✓ |
| Inter-occasion variability |  | targeted | targeted | ✓ |
| Additive/proportional/combined/lognormal error | ✓ | ✓ | ✓ | ✓ |
| Multiple continuous endpoints/analytes | targeted | ✓ | ✓ | ✓ |
| BLQ likelihood/M3-style contribution | kernel | targeted | ✓ | ✓ |
| Transparent Laplace/FOCE-style objective |  | ✓ | ✓ | ✓ |
| Euclidean optimizer comparator | ✓ | ✓ | ✓ | ✓ |
| Expected FIM: analytic/sensitivity-based | ✓ | ✓ | ✓ | ✓ |
| Expected FIM: Monte Carlo | targeted | ✓ | ✓ | ✓ |
| Observed Hessian and score information | targeted | ✓ | ✓ | ✓ |
| Complete-data/Louis information |  |  | targeted | ✓ |
| Matrix-free information operator | targeted | ✓ | ✓ | ✓ |
| Natural-gradient line search | prototype | ✓ | ✓ | ✓ |
| Riemannian trust region | prototype | ✓ | ✓ | ✓ |
| SPD covariance-manifold optimization | prototype | ✓ | ✓ | ✓ |
| Eigenspectrum/effective-rank diagnostics | ✓ | ✓ | ✓ | ✓ |
| Curvature and geodesic diagnostics | prototype | ✓ | ✓ | ✓ |
| Geometric initialization | prototype | ✓ | ✓ | ✓ |
| Ordered sampling-simplex optimization | ✓ | ✓ | ✓ | ✓ |
| Multi-group/allocation design |  | targeted | ✓ | ✓ |
| Robust/Bayesian/compound design criteria |  | targeted | ✓ | ✓ |
| Compositional structural screening | prototype | targeted | ✓ | ✓ |
| Population-aware IIV/IOV support proposals |  | targeted | ✓ | ✓ |
| Importance sampling metric audit |  |  | targeted | ✓ |
| SAEM reference pathway |  |  |  | targeted |
| Simulation and simulation with uncertainty | ✓ | ✓ | ✓ | ✓ |
| EBE, shrinkage, residual diagnostics |  | ✓ | ✓ | ✓ |
| Simulation-estimation verification of designs |  | targeted | ✓ | ✓ |
| Binary/ordinal/count/TTE geometry | registry design |  |  | X (information delivered, #57: `validation/discrete_geometry`; curvature of the metric adds nothing) |
| DAE/DDE/SDE models | adapter design |  |  | X |
| VEM/full-Bayes variational geometry |  |  |  | X |
| Neural covariate/structural/ODE components (#56/#103) |  |  |  | targeted (G3) |
| Neural-scale inference beyond the G3 envelope |  |  |  | X |

“Targeted” means the architecture and fixtures exist, but release support depends on calibration gates.

### 6.3 Minimum credible core release criteria

G1 should not be presented as a credible Riemannian NLME and model-commutability research release until it provides:

1. validated analytical and ODE simulation for common routes and repeated dosing;
2. event-aligned actual-time behavior and time-varying covariates;
3. a versioned canonical model package with detachable data-binding profiles;
4. at least one genuinely bidirectional external adapter with capability negotiation, structured loss reporting, semantic round-trip tests, and fixed-point cross-runtime evidence;
5. a declared population objective with conditional modes, gradients, and numerical reference path;
6. at least analytic/sensitivity expected FIM, Monte Carlo expected FIM, observed Hessian, and score-outer-product implementations with distinct types;
7. Euclidean, Fisher-scoring, natural-gradient, and Riemannian trust-region comparator implementations;
8. product-manifold support for positive/fractional fixed effects, SPD Omega, and ordered sampling times;
9. eigenspectrum, rank, contribution, boundary, and curvature reports whose parameterization dependence is explicit;
10. natural-gradient invariance and damping/retraction ablation tests (evidence: `validation/optimizer_invariance/`, issue #42);
11. sampling-design optimization compared with PopED/PFIM or analytical optima and verified by simulation-estimation;
12. R and CLI interfaces producing the same stable geometric run bundle;
13. external objective/information comparisons where formulations match, without requiring feature parity with FeRx or NONMEM;
14. a documented domain of calibration, unsupported-feature matrix, and no silent fallback.

---

## 7. Calibration and validation program

### 7.1 Validation doctrine

Validation should answer six different questions:

1. **Algebraic correctness:** Does each primitive compute its defined quantity?
2. **Numerical correctness:** Does it remain accurate over relevant scales, tolerances, stiffness, and censoring?
3. **Algorithmic equivalence:** Do reference and optimized implementations evaluate the same target?
4. **Statistical calibration:** Across repeated datasets, do point estimates and uncertainty have acceptable operating characteristics?
5. **Workflow reproducibility:** Can an independent user recreate the fit, diagnostics, and comparison from a run bundle?
6. **Semantic commutability:** Does a transported model retain the same scientific meaning, and where does a target runtime lack the required capability?

Passing one layer does not substitute for another. Matching NONMEM on one dataset is not calibration; nominal 95% coverage on only converged replicates is not unconditional coverage; a fast natural-gradient iteration is not evidence of estimator accuracy; and a positive-definite FIM is not evidence that its implied uncertainty or design is empirically calibrated.

### 7.2 Geometric-method validation matrix

The following tests are specific to the engine's central claim.

| Claim | Required test | Comparator/expected behavior |
|---|---|---|
| Metric transformation | Reparameterize the same model with units and smooth one-to-one charts | Pullback metric and natural direction map consistently |
| Natural-gradient scale robustness | Fit identical data in L/mL, mg/ng, raw/log coordinates | Equivalent scientific trajectory/final solution within declared numerical effects |
| Information correctness | Normal-normal, linear mixed, and analytical PK fixtures | Closed-form or quadrature information |
| Metric approximation | Analytic, Monte Carlo, Hessian, Gauss-Newton, and score metrics at shared points | Difference decomposed and reported, not hidden |
| SPD manifold validity | Retraction, inverse retraction/log map where supplied, distance symmetry, boundary stress | Known SPD identities and high-precision linear algebra |
| Riemannian optimizer value | Euclidean versus geometric methods over identical starts and objectives | Accuracy, false convergence, evaluations, wall time, and robustness |
| Curvature diagnostic value | Simulate increasing nonlinearity/sparsity | Diagnostic predicts approximation/interval failure better than simple condition number |
| Weak-direction interpretation | Perturb along information eigenvectors | Predicted local likelihood/prediction change agrees for sufficiently small steps |
| Design-gradient correctness | Differentiate criterion with respect to times/allocations | Finite differences and analytical special cases |
| Design benefit | Optimize then simulate/estimate under proposed and baseline designs | Empirical precision/convergence/coverage improvement |
| Screening value | Known model-space simulations with ambiguity | Recovery, false selection, indeterminate rate, and stability |

Required invariance tests should distinguish exact theory from implementation choices. Damping, finite trust radii, approximate metrics, rank truncation, and coordinate-specific stopping rules may break exact invariance; these effects should be measured and exposed rather than treated as implementation noise.

### 7.3 Model-commutability validation matrix

Commutability must be evaluated separately from optimizer agreement. Two engines can correctly implement the same model and still return different fitted estimates because of approximation, initialization, tolerance, or convergence differences. The portable-model tests therefore begin at fixed scientific states.

| Claim | Required test | Evidence |
|---|---|---|
| Canonical stability | Serialize, deserialize, and canonicalize the model package | Stable semantic hash and graph equivalence |
| Source round trip | Import, export, and reimport supported constructs | Exact/equivalent constructs preserved; differences enumerated |
| Data rebinding | Apply the same model to datasets with different columns, units, categories, and record layouts | Same canonical event/observation stream after binding |
| Prediction equivalence | Evaluate shared events and parameter values in two runtimes | States and outputs agree over tolerances, including event boundaries |
| Likelihood equivalence | Evaluate per-record and per-subject contributions at fixed parameters/random effects | Contributions agree or the translation report identifies the semantic difference |
| Derivative equivalence | Compare gradients, sensitivities, and Hessian-vector products | Agreement after declared coordinate and unit transformations |
| Information equivalence | Compare named information matrices or operator products | Same metric definition and compatible numerical result |
| Capability honesty | Attempt models containing unsupported and extension constructs | Structured rejection; no silent lowering or dropped terms |
| Analysis separation | Run simulation, fitting, FIM, and design requests against one package | Scientific model hash unchanged across analyses |
| Runtime separation | Change solver, tolerances, precision, or threads | Runtime policy changes without mutating the scientific model |

The reference corpus should include adversarial cases that frequently break translation: simultaneous dose/observation records, infusion stops, time-varying covariates, IOV occasion resets, correlated random effects, transformed residual models, BLQ contributions, multiple endpoints, and derived variables reused inside the likelihood.

### 7.4 Layer A: numerical primitives

Test against high-precision or established-library references:

- normal/lognormal log-density and log-CDF in extreme tails;
- inverse Mills ratios and derivatives;
- log-sum-exp and weighted log-sum-exp;
- Student-t, chi-square, F, beta, and gamma functions when introduced;
- Cholesky/LDLT/QR/SVD fallbacks and log-determinants;
- covariance transforms and Jacobians;
- RNG distribution moments and stream separation;
- stable summation and reduction-order sensitivity.

The recent `opnca` discovery of an inaccurate incomplete-beta approximation illustrates why distribution helpers need direct reference grids across the full practical domain rather than tests at a few favorable points.

### 7.5 Layer B: event and solver fixtures

#### Analytical fixtures

- one-compartment IV bolus;
- one-compartment constant infusion, including infusion stop;
- one-compartment first-order oral absorption;
- repeated dosing and steady state;
- two-compartment IV and oral solutions;
- mass conservation in amount-based models;
- state resets and multiple simultaneous inputs.

For each fixture compare:

- analytical solution versus numerical solve;
- state and observation values at event boundaries;
- forward sensitivities versus analytical derivatives;
- adjoint gradient versus forward sensitivity and numerical difference;
- tolerance convergence as `rtol`/`atol` tighten;
- invariance to harmless record reformatting that preserves event order.

#### Stress fixtures

- stiff TMDD-like or turnover systems;
- parameters spanning several orders of magnitude;
- very short infusions and closely spaced events;
- long follow-up with near-zero states;
- time-varying covariate discontinuities;
- observation times immediately adjacent to dose events;
- solver failure and retry behavior.

### 7.6 Layer C: likelihood and derivative calibration

For fixed population and individual parameters:

- compare subject log likelihood to an independent reference implementation;
- compare analytic/AD gradients with central finite differences over a step-size grid;
- use complex-step derivatives where the code path can be made analytic and generic;
- compare Hessian-vector products to gradient differences;
- verify transform-scale versus report-scale derivatives;
- verify BLQ likelihood continuity as prediction crosses LLOQ;
- verify missing observations contribute exactly zero likelihood and derivative;
- test multi-endpoint factorization and declared correlation blocks.

Derivative tests should report absolute error, relative error, step-size curves, and conditioning. A single tolerance is inappropriate near zero derivatives.

### 7.7 Layer D: conditional-mode calibration

Construct scenarios with known or independently optimized conditional modes:

- one and multiple etas;
- diagonal and correlated Omega;
- rich and sparse sampling;
- low and high shrinkage;
- eta modes near zero and in tails;
- IOV with uneven occasions;
- BLQ-heavy subjects;
- multimodal or nearly flat conditional objectives.

Compare objective, mode, gradient norm, Hessian, and retry status with an independent optimizer and multi-start grid. Warm-started and cold-started solutions must agree within a predeclared tolerance when the same mode is targeted.

### 7.8 Layer E: objective and optimizer differential tests

For fixed datasets, compare conventional and Riemannian paths at the same evaluation points and starts:

- objective-function evaluations at shared parameter vectors;
- EBEs/conditional modes;
- subject and total objective contributions;
- population score and gradient;
- Hessian/covariance components;
- final estimates and likelihood;
- metric construction, damping, rank, and natural direction;
- iteration path in parameterization-independent scientific coordinates;
- objective evaluations, model solves, metric solves, and wall time;
- predictions and residuals.

Comparators should include:

1. the internal transparent reference evaluator;
2. NONMEM, nlmixr2, OpenPMX, or FeRx for a shared Laplace/FOCE-style objective where practical;
3. PopED/PFIM for expected-FIM and design calculations;
4. high-precision or general Riemannian optimization libraries on abstract manifold fixtures;
5. Monolix/SAEM or importance/quadrature references when auditing marginal approximations;
6. Pumas/SciML where useful for sensitivity and advanced-model comparisons.

Differences must be localized at shared parameter values before comparing final optima. Final estimates can differ because optimizers take different paths even when the objective is equivalent.

### 7.9 Layer F: simulation-estimation and design calibration

Use fixed, versioned scenarios with independent data generators where practical. Every scenario should vary one or more of:

- rich, medium, and sparse sampling;
- balanced and unbalanced observation schedules;
- \(N\) small, moderate, and large;
- IIV low, moderate, and high;
- Omega correlations near 0, moderate, and near a practical boundary;
- IOV absent/present and balanced/unbalanced;
- residual error low/high and correctly/misspecified;
- BLQ fractions around 0%, 10%, 30%, and 60%;
- missing observations under declared MCAR/MAR sensitivity conditions;
- dropout unrelated/related to latent response;
- linear and strongly nonlinear structural models;
- parameter values near transform boundaries;
- covariate effects absent, weak, and strong;
- one versus multiple endpoints.

Report metrics both **unconditionally** and **conditional on successful estimation**:

- convergence and covariance-success probability;
- bias, relative bias, RMSE, and median absolute error;
- empirical SD versus mean reported SE;
- interval coverage and width;
- boundary and singular-covariance frequency;
- false convergence and wrong-mode frequency;
- EBE bias/shrinkage where relevant;
- runtime and evaluation counts;
- predicted FIM SE versus empirical estimator SD;
- local criterion gain versus empirical design gain;
- geometry-assisted versus conventional initialization failure rates;
- for stochastic/IS references: seed-to-seed variability, ESS, mixing, and likelihood stability.

Coverage should be interpreted with its Monte Carlo confidence interval. For example, a 95% nominal interval is accepted when the observed coverage is statistically and practically compatible with the predeclared target at the chosen number of replicates; it should not be accepted merely because a rounded estimate lies between two arbitrary percentages.

### 7.10 Calibration scenario ladder

| Tier | Scenario | Purpose | Gate |
|---|---|---|---|
| 0 | Normal-normal random-intercept model | Closed-form marginal likelihood/FIM | Machine-precision objective, metric, and direction agreement |
| 1 | Analytical one-compartment IV, rich | Expected/observed information and natural gradient | Closed-form/simulation agreement and coordinate invariance |
| 2 | One-compartment oral, sparse | Eta shrinkage and correlated weak direction | Stable modes, eigendirection interpretation, calibrated uncertainty |
| 3 | Two-compartment IV/oral | Sloppiness and correlated etas | Metric approximation and optimizer stress |
| 4 | Repeated dosing with IOV | Product covariance geometry | Correct variance decomposition and boundary behavior |
| 5 | BLQ continuous model | CDF likelihood information | Bias/coverage and information loss versus quantifiable design |
| 6 | Nonlinear elimination or turnover PD | Strong curvature | Curvature diagnostic and Laplace-approximation failure map |
| 7 | Ordered sampling optimization | Design simplex geometry | Criterion derivative, feasibility, and simulation-verified gain |
| 8 | Compositional ambiguous models | Geometric screening | Recovery, false winner, and indeterminate classification |
| 9 | Large/high-dimensional model | Matrix-free/low-rank geometry | Accuracy-runtime-memory frontier, not speed alone |

### 7.11 Artifact contract

Each validation run should produce:

- scenario definition and generator version;
- truth and initialization distributions;
- estimator configuration and software/build hashes;
- external comparator versions and translated models;
- per-replicate estimates, status, warnings, runtime, and seed keys;
- aggregate metrics with Monte Carlo uncertainty;
- failed-run inventory rather than discarded cases;
- numerical environment and hardware metadata;
- a manifest linking tables and figures to source rows.

The checked-in report should be generated from these artifacts. Hand-entered benchmark or calibration tables should not be the source of truth.

---

## 8. Performance program

### 8.1 What to benchmark

Measure separately:

1. model parsing and compilation;
2. first/cold evaluation;
3. warm subject likelihood;
4. conditional-mode solve;
5. population objective and gradient;
6. expected/observed information assembly or operator products;
7. information factorization, rank analysis, and natural-direction solve;
8. Riemannian retraction/trust-region overhead;
9. design criterion and gradient evaluation;
10. full Euclidean versus Riemannian optimization wall time;
11. simulation throughput;
12. peak resident memory and allocations;
13. scaling by subjects, observations, states, etas, endpoints, design points, and threads.

This prevents an AOT-versus-JIT startup difference from being mistaken for superior scientific computation, or a faster geometric iteration from being mistaken for better end-to-end optimization.

### 8.2 Fair comparisons

For internal performance attribution:

- same language, compiler, optimization flags, hardware, model, tolerances, and thread count;
- reference subject-wise evaluator versus production hybrid/batched evaluator;
- identical likelihood and convergence target;
- single-thread results before parallel results;
- evaluation counts and objective accuracy alongside runtime.

For external scientific comparisons:

- publish the translated model, metric definition, and all configuration;
- compare shared objective and information values at fixed parameters;
- distinguish cold, warm, and end-to-end time;
- report convergence quality and parameter agreement;
- do not compare default settings without verifying they target equivalent tolerances and approximations.

### 8.3 Workload matrix

| Dimension | Levels |
|---|---|
| Subjects | 12, 100, 1,000, 10,000 |
| Observations/subject | sparse 2–4, medium 8–15, rich 30–100 |
| Structural states | analytical, 2–5 ODE, 10–30 stiff ODE |
| Random effects | 1, 3, 6, 12, research-scale high dimension |
| Event complexity | single dose, repeated, infusion, IOV, time-varying covariates |
| Endpoints | 1 continuous, multiple continuous, mixed likelihood |
| BLQ | none, moderate, heavy |
| Objective/metric | Laplace/FOCE-style; expected analytic/MC; Hessian; score; hybrid |
| Optimizer | Euclidean BFGS; Fisher scoring; natural gradient; Riemannian trust region |
| Design | fixed evaluation; ordered times; multiple groups; robust prior scenarios |
| Hardware | x86 Linux, arm64 macOS, Windows; CPU core scaling |

### 8.4 Performance acceptance

Do not require the engine to win every benchmark. G1/G2 is successful when:

- the optimized path matches the reference scientific target;
- runtime and memory make repeated geometric analysis practical on representative models;
- scaling behavior is explained by workload characteristics;
- performance does not depend on loosening scientific tolerances;
- geometric methods show a measured robustness, interpretability, or design benefit on at least some predeclared domains;
- domains without benefit or with excessive metric cost are identified rather than hidden by aggregate medians.

---

## 9. Ecosystem positioning

The engine should stand out in the expanding NLME ecosystem by **occupying a different layer while removing a shared infrastructure failure**. NONMEM, Monolix, nlmixr2, Pumas, OpenPMX, and FeRx primarily aim to let users specify, estimate, simulate, and diagnose broad classes of population models. This project should let researchers interrogate and manipulate the *information geometry* of those models, while making the underlying scientific model substantially more commutable between tools.

Model reuse is often promised at the level of source syntax or one-way conversion. In practice, engine-specific data preparation, event conventions, parameter transforms, likelihood details, helper variables, and output mappings frequently produce two similar but independently maintained models. A frontline requirement of this engine is therefore not merely “support imports.” It is to make semantic transport inspectable and testable. The geometric core makes this especially valuable: a model should be movable into the engine for information analysis and returned to another workflow without becoming a fork.

That distinction changes product decisions:

- a NONMEM-compatible categorical likelihood is less urgent than a correct population FIM and product-manifold optimizer;
- a polished new end-user language is less urgent than a versioned semantic model package, data-binding profiles, and bidirectional adapters;
- SAEM parity is less urgent than a reliable marginal-objective/reference pathway for auditing metrics;
- direct end-to-end speed leadership is less urgent than making repeated FIM, curvature, geodesic, and design calculations practical;
- FeRx is a potential comparator, import/export target, or even computational backend—not the product to defeat;
- commutability is successful only when fixed-point scientific equivalence is demonstrated, not when a translated file parses.

### 9.1 Complement and validation matrix

| System | Current strength relevant here | Implication for the proposed engine |
|---|---|---|
| NONMEM | Broad mature estimator/model surface, covariance and design methods | Source models/results and fixed-objective calibration; not a parity roadmap |
| Monolix | SAEM-centered inference and broad observation models | Stochastic/marginal reference for selected geometric audits |
| nlmixr2/rxode2 | Open R-native models, estimation, simulation, and emerging methods | High-value bidirectional model/data-binding integration target |
| Pumas | AD/SciML integration and advanced model/inference environment | Scientific comparator for sensitivities and differentiable-model geometry |
| OpenPMX | Compact transparent C estimator | Readable independent objective/reference implementation |
| FeRx | Rust NLME estimation with ambitious breadth | Direct Rust interoperability/comparator and potential shared-model execution target |
| pharmsol | Published Rust analytical/ODE/SDE simulation library | Reusable structural simulation substrate and test of Rust-level model commutability |
| PopED/PFIM | Established population FIM and optimal-design implementations | Primary scientific comparison for expected information and designs |

Sources: [NONMEM official feature page](https://www.iconplc.com/solutions/technologies/nonmem), [Monolix documentation](https://monolixsuite.slp-software.com/monolix/), [nlmixr2](https://nlmixr2.org/), [Pumas estimation documentation](https://docs.pumas.ai/stable/basics/estimation/), [OpenPMX](https://github.com/deleveld/OpenPMX), [FeRx](https://github.com/FeRx-NLME/ferx-core), [pharmsol](https://github.com/LAPKB/pharmsol), and [PopED](https://andrewhooker.github.io/PopED/).

### 9.2 A defensible identity

The proposed engine can stand out through the combination of:

1. **A commutable scientific model object.** A versioned model package, detachable data bindings, extension mechanism, capability negotiation, and translation certificates replace hand-maintained near-duplicates.
2. **A typed information algebra.** Expected, observed, score, complete-data, approximate, regularized, block, and matrix-free information are explicit computational objects.
3. **Product-manifold NLME optimization.** Fixed effects, SPD covariance matrices, residual parameters, and ordered designs are optimized in geometries appropriate to their domains.
4. **Geometry across the workflow.** The same model, sensitivities, and information contributions support initialization, fitting, identifiability, model discrimination, and design.
5. **Explanatory outputs.** The tool reports weak directions, subject/endpoint/design contributions, boundaries, curvature, and indeterminate model distinctions rather than only estimates.
6. **Typed data-state semantics inherited from `opnca`.** BLQ, missing, excluded, structural, nominal-time, actual-time, and event states remain scientifically distinct during model transport and information calculation.
7. **Calibration artifacts as an interface.** Translation evidence, metric approximations, invariance checks, optimizer ablations, design verification, failures, and coverage evidence ship with the software.
8. **Portable composition.** A Rust library, CLI, R frontend, and model adapters allow the engine to sit beside existing estimators rather than replace them.

### 9.3 Claims to avoid

- “The first Rust pharmacometric engine.”
- “Rust makes the engine uniquely safe or fast.”
- “Tensor execution eliminates subject-wise work.”
- “Natural gradients solve ill-conditioning.”
- “SAEM is exact.”
- “Louis’ formula eliminates FOCEI bias.”
- “FIM-based screening avoids eta shrinkage and therefore selects the correct covariates.”
- “VEM scales sub-quadratically” without an explicit model, implementation, and empirical scaling analysis.
- “AOT deployment is categorically superior to Julia JIT.”
- “Agreement with one NONMEM example validates the engine.”
- “The model is portable because it can be exported.”
- “Successful translation implies identical estimator results.”
- “The canonical IR should contain only constructs supported by every target engine.”
- “A local individual FIM is a population FIM.”
- “A large condition number proves non-identifiability.”
- “Coordinate invariance in exact theory guarantees invariance after damping, truncation, and finite stopping tolerances.”
- “The design with the largest local determinant will have the best empirical operating characteristics.”

### 9.4 Proposed publication claim

A credible eventual claim is:

> We developed an open Rust-native information-geometric engine for nonlinear mixed-effects pharmacometric models. A versioned semantic model package separates the scientific model from data bindings, analysis requests, and runtime policies, enabling tested model interchange across compatible tools. The engine represents fixed effects, covariance parameters, and ordered designs on an explicit product manifold; exposes multiple expected and observed information operators; and applies the resulting geometry to initialization, natural-gradient fitting, identifiability analysis, structural discrimination, and experimental design. A versioned calibration suite quantifies semantic translation, metric approximation, coordinate robustness, optimizer behavior, and simulation-verified design performance.

The project is complementary to general NLME estimators. Its likelihood and estimation components establish reference objectives and make the geometric methods executable; they are not intended to reproduce the full behavior or feature surface of NONMEM or FeRx.

---

## 10. Phased development plan and gates

### Phase 0 — Geometric and commutability scientific charter

**Deliverables**

- Freeze the target manifolds, charts, metric-provider definitions, objective approximations, and supported data states.
- Freeze the separation between scientific model, data binding, analysis request, and runtime policy.
- Define commutability, adapter capability classes, extension namespaces, and the default no-lossy-translation policy.
- Predeclare the claims for coordinate robustness, optimization, identifiability, screening, and design.
- Select closed-form information/manifold fixtures and three pharmacometric comparator fixtures.
- Specify stable run-bundle and validation-artifact schemas.
- Time-box `diffsol` versus `pharmsol`/other solver integration.
- Decide repository name, license, and extraction boundary from `opnca`.
- Establish unsupported-feature and no-silent-fallback policies.

**Gate**

An independent reviewer can determine exactly which objective and which information metric each proposed method uses, including expectation, parameter chart, regularization, and random-effect treatment. The reviewer can also distinguish the portable scientific model from its dataset binding and runtime policy and determine what every proposed adapter promises to preserve.

### Phase 1 — Portable model/event IR, simulation, and sensitivities

**Deliverables**

- Versioned canonical model package and typed scientific IR.
- Segmented population dataset, detachable data-binding profiles, and explicit event variants.
- Semantic identifiers, units, canonicalization, source maps, capability requirements, and extension namespaces.
- One import path and one export path for a bounded external model subset.
- Translation certificate and reference-fingerprint schema.
- Deterministic simultaneous-event ordering.
- Units and covariate interpolation policies.
- Analytical one-/two-/three-compartment models.
- Arbitrary ODE adapter with event landing and dense output.
- Parameter, random-effect, and design sensitivity interfaces.
- Simulation API, CLI command, and machine-readable output.
- Layer A/B analytical, event, and solver fixtures.

**Gate**

Analytical and numerical predictions/sensitivities pass declared tolerances across single/repeated dose, infusion, oral, and time-varying-covariate fixtures. Supported models survive serialization and the first external round trip with stable canonical semantics; cross-runtime predictions agree at fixed parameters. Unsupported or lossy constructs are rejected and explained. No population estimation code is required yet.

### Phase 2 — Likelihood, objective, and information operators

**Deliverables**

- Continuous likelihood registry and initial censored-observation kernel.
- Population/random-effect transforms and covariance parameterization.
- Subject complete/conditional likelihood evaluator.
- Forward sensitivity and/or AD gradient plan.
- Independent finite-difference/reference evaluator.
- Derivative error reports over step-size grids.
- Closed-form expected and observed information fixtures.
- Analytic/sensitivity and Monte Carlo expected-FIM providers.
- Observed-Hessian, score-outer-product, and Gauss-Newton providers.
- Block contribution and matrix-free operator APIs.

**Gate**

Subject likelihoods, gradients, Hessian-vector products, information matrices/operators, and coordinate pullbacks agree with independent references over analytical and pharmacometric fixtures. Where an external runtime exposes the same quantity, comparisons use the same model package/data-binding semantics and shared fixed points.

### Phase 3 — Product-manifold numerical core

**Deliverables**

- Manifold factors for Euclidean, positive, bounded/fractional, ordered-simplex, and SPD parameters.
- Product metrics, tangent representations, retractions, vector transports, and boundary diagnostics.
- Damped natural-gradient line search and Riemannian trust region.
- Euclidean BFGS/L-BFGS and Fisher-scoring ablation comparators.
- Abstract Gaussian, SPD, and ordered-simplex verification problems.
- Coordinate/unit reparameterization test suite.

**Gate**

Retractions and metric solves pass mathematical property tests; natural directions transform correctly under supported charts; optimizer comparisons reach equivalent optima on abstract fixtures and disclose invariance losses caused by damping or stopping rules.

### Phase 4 — Population Riemannian NLME fitting

**Deliverables**

- Robust conditional-mode optimizer with warm start, multi-start diagnostic mode, and structured failures.
- Transparent Laplace/FOCE-style population objective and subject decomposition.
- Riemannian population optimizer over fixed effects and SPD Omega.
- Geometric stopping, trust-region, damping, and rank diagnostics.
- Optimized subject scheduler, information reduction, and cache plan.
- R binding and stable CLI geometry/fitting commands.
- G1 simulation-estimation and optimizer-ablation suite.

**Gate**

- The declared population objective agrees with an independent reference at shared parameters.
- Euclidean and Riemannian methods target the same optimum where expected.
- Bias, RMSE, uncertainty behavior, false convergence, and boundary failures are reported.
- Riemannian benefit or lack of benefit is quantified over units, initializations, condition numbers, and model classes.
- No gate depends on outperforming FeRx or reproducing its feature surface.

### Phase 5 — Geometry, identifiability, and initialization reports

**Deliverables**

- Information eigenspectra, effective rank, parameter loadings, and block contributions.
- Weak-direction perturbations and profile-likelihood/geodesic probes.
- Curvature diagnostics with an explicit NLME derivation/domain.
- Covariance-manifold boundary and correlation diagnostics.
- `opnca` NCA/FIM initial proposals plus conventional/multi-start baselines.
- Prediction and likelihood sensitivity maps.
- Machine-readable geometric report schema.

**Gate**

Diagnostics predict or explain approximation, convergence, uncertainty, or model-discrimination failures better than simpler baselines on predeclared scenarios. Initialization gains survive controlled ablation; unsupported curvature interpretations are flagged.

*Evidence status (issue #48, `validation/curvature_geometry/README.md`):* the curvature/geodesic contract, derivation and analytic fixtures are implemented; the predeclared PKPD comparison against simpler baselines (condition number, weakest eigenvalue, straight probe, geodesic departure) is **not met** in either declared design, so curvature is reported as a flagged diagnostic, not as a validated predictor of approximation failure.

*Evidence status (issue #47, `validation/weak_direction_probes/README.md`):* weak-direction perturbation (with its quadratic prediction beside the realized change), profile-likelihood probes along weak eigendirections (a directional profile in `mantra-explore`, composed in `mantra-api`) and the #48 geodesic probes are implemented and verified against closed forms. The predeclared gate (12 scenarios, outcome: departure of the nuisance-profiled objective from the Wald quadratic along `log IC50`; baselines: condition number, `1/lambda_min`, straight-probe asymmetry) is **not met** for the straight probe, the profile probe and the geodesic departure. The profile probe is the closest (Spearman 0.87 against 0.94 for `1/lambda_min`), and that correlation is largely a scenario split (in 3 of 12 scenarios the weakest direction is an IIV direction, not `log IC50`). A second declaration, written after that result, scored the other three named outcomes on the same 12 scenarios (30 replicate datasets per scenario for uncertainty and discrimination, 12 perturbed starts for convergence): **not met for any of them**. Uncertainty (Wald under-coverage of `log IC50`; 95% Wald coverage fell from 0.97 to 0.80 across the scenarios): profile probe rho -0.51, straight -0.03, geodesic 0.45 against 0.52 for `1/lambda_min`. Convergence (fraction of starts not at the best objective): profile probe 0.61, straight 0.07, geodesic -0.20, while the observed-Hessian log10 condition number reaches 0.98. Model discrimination: the geodesic departure reaches 0.75 but ties exactly with `1/lambda_min` of the observed Hessian (the rule needs strictly above), and the outcome is almost entirely non-convergence of the 30-iteration fit of the true model, not a small likelihood gap. Sixty-five of 360 replicate Wilks profiles did not reproduce the fit's objective at their centre point and are reported as invalid, so the profile-interval coverage column is a lower-quality estimate than the Wald one. Each outcome has one dataset family and 12 scenarios, so the verdicts describe this family only. The Phase 5 gate is not met on any measured outcome.

### Phase 6 — Riemannian experimental design

**Deliverables**

- D-, A-, c-, robust, Bayesian, and compound criteria.
- Ordered-time/simplex optimizer generalized from `opnca`.
- Multiple groups, fixed/optional times, minimum spacing, and feasibility windows.
- Continuous allocation relaxations plus discrete rounding/search policies.
- PopED/PFIM comparison adapters.
- Simulation-estimation verification pipeline.

**Gate**

Criteria and gradients agree with analytical/established-tool references where formulations match. Optimized designs remain feasible and produce simulation-verified improvements or documented counterexamples.

### Phase 7 — Population-aware geometric model screening

**Deliverables**

- Compositional administration/input/disposition/elimination/EHR model grammar.
- Local and population FIM evidence layers.
- Geometric information criterion candidates treated as research policies.
- Shared-structure and IIV-support proposal generation.
- Preferred/plausible/indeterminate decision states.
- Stability to subjects, residual models, schedules, initialization, and search pool.

**Gate**

Known-model and deliberately ambiguous simulations quantify exact recovery, overfitting, false certainty, indeterminate rate, convergence, and downstream likelihood/predictive behavior. Real-data interpretation cannot be reported as physiological truth.

### Phase 8 — Extended hierarchical information

**Deliverables**

- Full M3-style BLQ information and design implications.
- Complete IOV mapping and block/product geometry.
- Multiple continuous endpoints/analytes and contribution decomposition.
- Importance sampling/quadrature audits of Laplace-pullback metrics.
- Optional SAEM/Louis information reference implementation.
- Missingness/dropout sensitivity scenarios where scientifically defined.
- Declarative feed-forward neural components in direct expressions and `generic_ode` right-hand sides (#56), fitted under `LaplaceContinuous` by one validated scalable derivative/optimizer route for a stated tested envelope (#103).

**Gate**

Metric approximations and information loss under censoring, sparsity, IOV, and multiple endpoints are calibrated against simulation or higher-fidelity references. Approximation error is surfaced in the geometric report. The neural route agrees with the exact small-network `LaplaceContinuous` objective and gradient within predeclared tolerances and shows a predeclared memory or wall-time benefit at a moderate tier; requests outside the tested envelope are refused by the missing capability.

### Phase 9 — Exploratory geometric extensions

**Deliverables**

- Mean-field and structured-covariance VEM.
- Variational natural gradients and posterior-manifold diagnostics.
- Neural-scale extensions beyond the G3 envelope (variational, amortized, or $10^4$–$10^5+$-weight inference).
- Discrete/count/TTE information geometry (#57, closed: the exact information of an event time, and
  which operators hold as events become sparse; [`validation/discrete_geometry`](../validation/discrete_geometry/README.md)).
- Large-model matrix-free, low-rank, and accelerator metrics.
- Accuracy-runtime frontier against importance, stochastic, or Bayesian references.

**Gate**

Each extension demonstrates a practically meaningful geometric or computational gain on predeclared scenarios without degrading calibration beyond an explicitly accepted margin. Exploratory outputs remain namespaced and cannot masquerade as G1/G2 evidence.

---

## 11. Testing structure

### 11.1 Required test families

| Test family | Typical frequency | Purpose |
|---|---|---|
| Unit/property tests | Every commit | Algebra, transforms, state invariants |
| Golden analytical fixtures | Every commit | Solver/event/likelihood stability |
| Model-package round-trip tests | Every commit | Canonicalization, serialization, and adapter semantic stability |
| Differential reference tests | Every commit or nightly | Reference versus production equivalence |
| Cross-runtime fixed-point tests | Nightly/release | Prediction, likelihood, derivative, and information commutability |
| External fixed-parameter comparisons | Nightly/release | Objective and derivative parity |
| Small simulation-estimation smoke | Nightly | Detect gross estimator drift |
| Full calibration suite | Release/candidate | Bias, coverage, convergence, failure regions |
| Performance suite | Scheduled/release | Runtime, allocations, memory, scaling |
| Artifact/schema validation | Every generated report | Traceability and reproducibility |

### 11.2 Mutation and adversarial tests

Add tests that deliberately break:

- event priority;
- adapter unit conversion or parameter-chart mapping;
- random-effect, endpoint, or compartment identity mapping;
- data-binding category/censoring encoding;
- BLQ CDF sign or tail calculation;
- covariance transform Jacobian;
- subject reduction order;
- warm-start mapping;
- eta Hessian term;
- omitted interaction terms;
- unit conversion;
- censoring indicator interpretation.

A good validation test must fail under the plausible wrong implementation it is meant to detect. Tests that only assert a statistic is positive or finite are inadequate for scientific output.

### 11.3 Release evidence levels

- **Verified primitive:** direct analytical/library comparison.
- **Verified kernel:** reference-versus-production differential test.
- **Semantically commutable model pair:** declared construct subset passes canonical, rebinding, translation, and cross-runtime fixed-point tests.
- **Calibrated estimator-feature pair:** simulation-estimation evidence for a defined scenario domain.
- **Externally compared:** translated model evaluated by a named comparator/version.
- **Experimental:** plausible implementation without sufficient operating-characteristic evidence.

Documentation and APIs should display these levels.

---

## 12. Interfaces and run bundle

### 12.1 CLI

Initial command families:

```text
engine validate-data
engine inspect-model
engine import-model
engine export-model
engine bind-data
engine verify-commutability
engine compile-model
engine simulate
engine evaluate-subject
engine evaluate-population
engine information --metric expected-fim
engine geometry
engine fit --optimizer riemannian-trust-region
engine profile-direction
engine optimize-design
engine screen-models
engine calibrate
engine compare
```

Commands should accept configuration files, support `--dry-run`, produce structured progress, and write atomic run directories.

### 12.2 R interface

The R frontend should:

- accept data frames and common pharmacometric column mappings;
- construct/import the portable model package and create reusable data-binding profiles;
- display adapter capability, translation, and semantic-equivalence reports;
- reuse the same model object for simulation, fitting, information, geometry, and design requests;
- return S3/S4 objects backed by stable serialized results;
- expose predictions, parameter tables, covariance, EBEs, and status without parsing logs;
- expose information matrices/operators, eigendirections, metric contributions, design criteria, optimizer paths, and geometric status without parsing logs;
- support tidy tabular extraction;
- preserve the exact run configuration and hashes;
- invoke the same core path as the CLI.

R should remain responsible for rich workflow composition and plotting. Numerical estimator logic should not be duplicated in R.

### 12.3 Run bundle contents

```text
run/
  manifest.json
  model/
    package.json
    scientific.ir.json
    capabilities.json
    source-map.json          # when imported
  data-binding.json
  configuration.json
  estimates.parquet|csv
  covariance.json
  information.json
  geometry.json
  design.json             # optional
  screening.json          # optional
  subject-results.parquet
  predictions.parquet
  diagnostics.json
  iteration-log.parquet
  warnings.json
  environment.json
  translation/             # optional import/export certificates
  comparator/              # optional
  calibration/             # optional
```

All tabular outputs should contain stable IDs and units. Warnings and failures must be structured and queryable. The scientific-model hash should remain unchanged when only the data binding, analysis request, or runtime policy changes.

---

## 13. Risk register

| Risk | Consequence | Mitigation/decision gate |
|---|---|---|
| Drift into NONMEM-clone scope | Geometric research is displaced by estimator/endpoint parity work | G1/G2 charter; adapters and comparators instead of parity roadmap |
| Interchange limited to syntax conversion | Users still maintain two semantically drifting models | Portable package, detachable bindings, translation certificates, fixed-point equivalence tests |
| Canonical IR becomes a lowest common denominator | Advanced constructs are lost to achieve nominal portability | Versioned extension namespaces, capability negotiation, no silent lowering |
| Source semantics are ambiguous or engine-specific | Adapter claims equivalence it cannot establish | Classify as lossy/unsupported; preserve source maps; require user approval for semantic changes |
| Forced tensorization | Wasted ODE work or incorrect events | Hybrid execution planner and reference ablations |
| AD/sensitivity errors across events | Biased gradients and false convergence | Analytical event sensitivities, finite-difference grids, fixed-parameter comparisons |
| Inner-mode tolerance error | Noisy outer objective and covariance | Mode calibration, warm/cold equivalence, tolerance sensitivity |
| Information-matrix conflation | Invalid uncertainty claims | Separate types/modules and provenance |
| Exact-geometry overstatement | Approximate/damped implementation claimed as invariant | Reparameterization ablations and explicit metric/damping/retraction provenance |
| Metric construction dominates runtime | Fewer iterations but slower analyses | Matrix-free/block metrics, cost accounting, Euclidean fallback, end-to-end benchmarks |
| Curvature misinterpretation | Local diagnostic treated as global model truth | Derived domain, perturbation/profile checks, simulation link to failure |
| FIM screening overclaim | Wrong structure/IIV recommendations | Treat as proposals; validate downstream NLME benefit |
| Comparator circularity | Shared bug appears “validated” | Multiple independent engines and analytical fixtures |
| Conditional-only coverage reporting | Overstates reliability | Always report unconditional and conditional metrics |
| Numerical helper shortcuts | Wrong p-values/CDFs/tails | Full-domain reference grids and established libraries |
| DSL or adapter breadth too early | Delays the scientific kernel and weakens semantic guarantees | Minimal builder/IR plus one deep adapter first; polished DSL and additional adapters later |
| Solver dependency mismatch | Event or derivative limitations | Phase 0 spike using required fixtures |
| Reproducibility versus throughput | Nondeterministic results | Strict and relaxed reduction modes with provenance |
| License incompatibility | Limits embedding/distribution | Decide license before adopting GPL components |
| Rust estimator ecosystem convergence | Pressure to imitate FeRx feature breadth | Remain complementary; differentiate on geometry, commutability, and evidence |
| Regulatory overstatement | Misuse of immature software | Evidence levels, explicit intended-use statement, audit bundles |

---

## 14. First 12 implementation epics

1. Scientific charter defining product manifolds, metric providers, objective approximations, commutability claims, and falsifiable evidence.
2. Canonical scientific model/event IR with units, stable identities, parameter/covariance transforms, and extension namespaces.
3. Versioned portable model package with detachable data bindings, capability requirements, semantic hashes, and reference fixtures.
4. First bounded bidirectional adapter plus translation-certificate, round-trip, and cross-runtime fingerprint harness.
5. Stable result, status, warning, provenance, and run-bundle schemas.
6. Solver/dependency spike using analytical, stiff, event-sensitivity, and rebinding fixtures.
7. Continuous/censored likelihood registry and subject reference evaluator.
8. Derivative validation harness and sensitivity backend.
9. Expected/observed/score/Gauss-Newton information operators with closed-form fixtures.
10. Product-manifold library and Euclidean/natural-gradient/trust-region ablation suite.
11. Transparent population objective, conditional-mode reference, and Riemannian fitter.
12. Versioned G1 commutability, geometry, optimization, design, and simulation-estimation calibration corpus.

Do not divert the first 12 epics into estimator parity, broad observation-model support, production VEM, neural models, or exhaustive NONMEM-syntax emulation. Model commutability should be proven deeply on a bounded semantic subset before adding many shallow adapters. Compositional structural screening may continue as a research fixture, but it should not be presented as calibrated population screening until the G1 foundation exists.

---

## 15. Definition of success

The project succeeds if it can answer, with artifacts rather than assertions:

- What likelihood and approximation was optimized?
- Is this the same scientific model object used for simulation, fitting, information analysis, and design?
- Can the model be rebound to a differently structured but semantically equivalent dataset without changing its scientific graph?
- Which constructs were exact, equivalently rewritten, lossy, or unsupported during each import/export?
- Do states, predictions, likelihood contributions, derivatives, and named information products agree across compatible runtimes at shared fixed points?
- How were doses, BLQ records, missing records, covariates, occasions, and simultaneous events interpreted?
- Are state predictions, likelihoods, gradients, and conditional modes independently correct?
- Which parameter manifold, chart, information metric, damping, and retraction were used?
- Does the natural direction transform appropriately under scientifically equivalent parameterizations?
- Where do Riemannian methods improve or worsen convergence, robustness, and runtime versus Euclidean methods?
- Do weak directions and curvature diagnostics predict actual approximation, uncertainty, or model-discrimination problems?
- Do FIM-optimized designs deliver empirical gains under simulation-estimation?
- Where are estimates biased or uncertainty/FIM predictions miscalibrated?
- How often does estimation or covariance fail, including failed replicates?
- Which information matrix is being reported or used?
- Does the optimized engine reproduce its reference path?
- How does performance change with model size, sparsity, stiffness, and event complexity?
- How can this engine consume models from or return geometric evidence to FeRx, nlmixr2, OpenPMX, Pumas, and established commercial workflows?

The best answer to the last question is not “another Rust NONMEM clone.” It is:

> a compact, inspectable, portable laboratory for the information geometry of pharmacometric NLME models—able to move one semantic model between compatible workflows and to calculate, visualize, optimize, and challenge the local and population geometry that conventional fitting tools usually leave implicit.

---

## 16. Selected references and implementation sources

### Internal foundation

- [`opnca`: Tensor-Native Operator NCA](https://github.com/mantra-opnca/opnca)
- [`opnca` tensor-native specification](https://github.com/mantra-opnca/opnca/blob/main/docs/opnca_tensor_native_specification.md)
- [`opnca` information-geometry research](https://github.com/mantra-opnca/opnca/blob/main/docs/opnca_information_geometry_research.md)
- [`opnca` FIM screening calibration](https://github.com/mantra-opnca/opnca/blob/main/validation/ml/fim_analysis/README.md)
- [`opnca` issue #35](https://github.com/mantra-opnca/opnca/issues/35)

### NLME inference and derivatives

- Delyon B, Lavielle M, Moulines E. Convergence of a stochastic approximation version of the EM algorithm. *Annals of Statistics*. 1999. [DOI](https://doi.org/10.1214/aos/1018031103)
- Kuhn E, Lavielle M. Maximum likelihood estimation in nonlinear mixed effects models. *Computational Statistics & Data Analysis*. 2005. [DOI](https://doi.org/10.1016/j.csda.2004.07.002)
- Louis TA. Finding the observed information matrix when using the EM algorithm. *JRSS B*. 1982. [DOI](https://doi.org/10.1111/j.2517-6161.1982.tb01203.x)
- Almquist J, Leander J, Jirstrand M. Using sensitivity equations for computing gradients of the FOCE and FOCEI approximations to the population likelihood. *Journal of Pharmacokinetics and Pharmacodynamics*. 2015. [DOI](https://doi.org/10.1007/s10928-015-9409-1)
- Bauer RJ. NONMEM Tutorial Part II: Estimation Methods and Advanced Examples. *CPT: Pharmacometrics & Systems Pharmacology*. 2019. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC6709422/)

### Information geometry and Riemannian optimization

- Amari S. *Information Geometry and Its Applications*. Springer. 2016. [DOI](https://doi.org/10.1007/978-4-431-55978-8)
- Absil P-A, Mahony R, Sepulchre R. *Optimization Algorithms on Matrix Manifolds*. Princeton University Press. 2008. [Author site and full-text links](https://sites.uclouvain.be/absil/amsbook/)
- Bates DM, Watts DG. Relative curvature measures of nonlinearity. *JRSS B*. 1980. [DOI](https://doi.org/10.1111/j.2517-6161.1980.tb01094.x)
- Sembach L, et al. Riemannian optimization for variance estimation in linear mixed models. [Preprint](https://arxiv.org/abs/2212.09081)
- Kim HJ, et al. Riemannian nonlinear mixed effects models: analyzing longitudinal deformations in neuroimaging. 2017. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC5805155/) — relevant primarily as a terminology and manifold-valued mixed-model comparison, not as the pharmacometric method proposed here.

### Observation handling and design

- Beal SL. Ways to fit a PK model with some data below the quantification limit. *Journal of Pharmacokinetics and Pharmacodynamics*. 2001. [DOI](https://doi.org/10.1023/A:1012299115260)
- Mentré F, Mallet A, Baccar D. Optimal design in random-effects regression models. *Biometrika*. 1997. [DOI](https://doi.org/10.1093/biomet/84.2.429)
- [PopED documentation](https://andrewhooker.github.io/PopED/)

### Current software landscape

- [PharmML model-exchange paper](https://doi.org/10.1002/psp4.57)
- [DDMoRe Foundation standards and interoperability](https://www.ddmore.foundation/)
- [PharmPy model object and conversion documentation](https://pharmpy.github.io/latest/model.html)
- [NONMEM official feature page](https://www.iconplc.com/solutions/technologies/nonmem)
- [Monolix documentation](https://monolixsuite.slp-software.com/monolix/)
- [nlmixr2](https://nlmixr2.org/)
- [Pumas estimation documentation](https://docs.pumas.ai/stable/basics/estimation/)
- [OpenPMX](https://github.com/deleveld/OpenPMX)
- [FeRx](https://github.com/FeRx-NLME/ferx-core)
- [pharmsol](https://github.com/LAPKB/pharmsol)
- [diffsol](https://github.com/martinjrobins/diffsol)
