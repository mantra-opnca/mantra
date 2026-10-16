# Population Optimizer Ablation and Benchmark Layer

This layer documents the mathematical formulation, implementation, and empirical comparison of population parameter optimizers in `mantra-fit`, fulfilling **G1 Release Criteria (§6.3 criterion 7)** and resolving **[Issue #40](https://github.com/jprybylski/mantra/issues/40)** and **[Issue #41](https://github.com/jprybylski/mantra/issues/41)**:
> *"Euclidean, Fisher-scoring, natural-gradient, and Riemannian trust-region comparator implementations so Riemannian benefit (or lack of it) can be quantified rather than assumed."*

---

## 1. Mathematical Formulations

All optimizers optimize the joint negative log-likelihood $\mathcal{L}_{\text{Laplace}}(\theta)$ under `LaplaceContinuous` on the unconstrained product-manifold chart:
$$\theta = \begin{bmatrix} \theta_{\text{fixed}} \\ \theta_{\Omega} \\ \theta_{\text{residual}} \end{bmatrix} \in \mathbb{R}^D$$
where:
- $\theta_{\text{fixed}}$: unconstrained parameter domain coordinates (log chart for `Positive`, identity for `Real`, scaled logit for `Bounded`).
- $\theta_{\Omega}$: row-major log-Cholesky coordinates of the symmetric positive-definite covariance matrix $\Omega = L L^T$ ($L_{ii} = e^{\theta_{ii}}$, $L_{ij} = \theta_{ij}$ for $i > j$).
- $\theta_{\text{residual}}$: log-positive residual error variance parameters ($\sigma = e^{\theta_\sigma}$).

The population gradient $g_k = \nabla_\theta \mathcal{L}_{\text{Laplace}}(\theta_k)$ is evaluated exactly via `mantra-information`'s implicit-function-theorem closure without finite differencing.

---

### A. Natural Gradient (`fit_natural_gradient`)
Preconditions the search direction with a block-diagonal Riemannian information metric $G(\theta)$:
$$p_k = - \left( G(\theta_k) + \lambda I \right)^{-1} g_k$$
- **Fixed-effect block**: Dense individual expected Fisher Information Matrix (FIM) evaluated at $\eta = 0$.
- **$\Omega$ and residual blocks**: Diagonal observed curvature in the log-Cholesky and log-positive charts.
- **Cross-block curvature**: Set to zero.

### B. Full Fisher Scoring (`fit_fisher`)
Replaces the observed curvature blocks with linearized REML expected information across all blocks:
- **Fixed-effect block**: Dense individual expected FIM at $\eta = 0$.
- **$\Omega$ block**: Dense expected information in log-Cholesky coordinates (`expected_information_omega_log_cholesky`).
- **Residual block**: Dense expected information in log-positive coordinates (`expected_information_residual_log_positive`).
- Evaluated alongside `RuntimePolicy.eta_optimizer: FisherScoring` for end-to-end Fisher preconditioning.

### C. Dense Quasi-Newton BFGS with Powell Damping (`fit_bfgs`)
Maintains an approximation to the inverse Hessian $H_k \approx (\nabla^2 \mathcal{L})^{-1}$ in unconstrained Euclidean coordinate space:
$$p_k = - H_k g_k$$
Given step $s_k = x_{k+1} - x_k$ and gradient difference $y_k = g_{k+1} - g_k$, standard BFGS requires $s_k^T y_k > 0$ to guarantee $H_{k+1} \succ 0$. On non-convex NLME likelihood surfaces or when passing near saddle points, $s_k^T y_k$ can become non-positive. 

MANTRA employs **Powell (1978) damping**:
$$\theta_k = \begin{cases} 1.0 & s_k^T y_k \ge 0.2 \, s_k^T B_k s_k \\ \frac{0.8 \, s_k^T B_k s_k}{s_k^T B_k s_k - s_k^T y_k} & s_k^T y_k < 0.2 \, s_k^T B_k s_k \end{cases}$$
$$r_k = \theta_k y_k + (1 - \theta_k) B_k s_k$$
where $B_k = H_k^{-1}$. This ensures $s_k^T r_k \ge 0.2 \, s_k^T B_k s_k > 0$ strictly. The symmetric Sherman-Morrison-Woodbury inverse update is then:
$$H_{k+1} = (I - \rho_k s_k r_k^T) H_k (I - \rho_k r_k s_k^T) + \rho_k s_k s_k^T, \quad \rho_k = \frac{1}{r_k^T s_k}$$
$H_k$ and $B_k$ are updated in tandem, initialized to $I$, and scaled on step 1 by $\gamma_0 = \frac{s_0^T y_0}{y_0^T y_0}$.

### D. Limited-Memory BFGS (`fit_lbfgs`)
Stores the $m = 10$ most recent damped pairs $(s_i, r_i, \rho_i)$ and evaluates $H_k g_k$ via Nocedal's two-loop recursion, eliminating $O(D^2)$ matrix storage while retaining superlinear quasi-Newton convergence.

### E. Riemannian Quasi-Newton BFGS with Isometric Vector Transport (`fit_rbfgs`)
Operates directly on the Riemannian product manifold $\mathcal{M} = \mathbb{R}^p \times \operatorname{SPD}(q) \times \mathbb{R}_+^r$:
1. **Metric Tensor $G(x) \succ 0$**: Block-diagonal expected Fisher information matrix ($F_{\theta\theta} \oplus G_\Omega \oplus G_\Sigma$) factorized via Cholesky decomposition $G(x) = L L^T$.
2. **Riemannian Gradient**: $\operatorname{grad} f(x) = G(x)^{-1} \nabla f(x)$ solved via Cholesky forward and back substitution.
3. **Isometric Vector Transport $\mathcal{T}_{x_k \to x_{k+1}}$**: Transports tangent vectors between tangent spaces $T_{x_k}\mathcal{M}$ and $T_{x_{k+1}}\mathcal{M}$:
   $$\mathcal{T}(v) = L_{k+1}^{-T} L_k^T v$$
   preserving Riemannian inner products to machine precision: $\langle \mathcal{T}(u), \mathcal{T}(v) \rangle_{G_{k+1}} \equiv \langle u, v \rangle_{G_k}$.
4. **Operator Transport & Riemannian Secant Update**:
   $$\widetilde{\mathcal{H}}_k = \mathcal{T}_{k \to k+1} \mathcal{H}_k \mathcal{T}_{k+1 \to k}$$
   $$\mathcal{H}_{k+1} = (\mathcal{I} - \rho_k s_k \bar{y}_k^T G_{k+1}) \widetilde{\mathcal{H}}_k (\mathcal{I} - \rho_k G_{k+1} \bar{y}_k s_k^T) + \rho_k s_k s_k^T G_{k+1}$$
   strictly satisfying the Riemannian secant equation $\mathcal{H}_{k+1} \bar{y}_k = s_k$ and self-adjointness under $G_{k+1}$.

### F. Riemannian Trust-Region (`fit_rtr` / `riemannian-trust-region`)
Operates on the product manifold $\mathcal{M} = \mathbb{R}^p \times \operatorname{SPD}(q) \times \mathbb{R}_+^r$ equipped with the Fisher information metric $G(x) \succ 0$:
1. **Model Subproblem**:
   $$\min_{\eta \in T_{x_k}\mathcal{M}, \|\eta\|_{G(x_k)} \le \Delta_k} m_k(\eta) = f(x_k) + \langle \operatorname{grad} f(x_k), \eta \rangle_{G(x_k)} + \frac{1}{2} \langle \mathcal{H}_k[\eta], \eta \rangle_{G(x_k)}$$
   where $\mathcal{H}_k[\eta] = G(x_k)^{-1} H_{\text{euc}}(x_k) \eta$ is the **retraction-pullback**
   Hessian operator (the Hessian of $f \circ R_{x_k}$ at $\eta=0$ under the additive retraction
   $R_x(\eta)=x+\eta$), using the exact implicit-function-theorem population Hessian
   $H_{\text{euc}} = \nabla^2 f(x_k)$ — not the intrinsic Hessian of the Levi-Civita connection of
   $G$, which differs from it away from stationary points by a Christoffel term. Earlier revisions
   of this document called $\mathcal{H}_k$ simply "the Riemannian Hessian operator"; issue #167's
   ablation (`validation/riemannian_hessian_ablation/README.md`) found the distinction real but
   the intrinsic variant not worth adopting, so this correction is terminology-only — `fit_rtr`'s
   behavior is unchanged.
2. **Steihaug-Toint Truncated CG**:
   Iterates in the tangent space endowed with $\langle \cdot, \cdot \rangle_{G(x_k)}$. If negative curvature ($\kappa_j = p_j^T H_{\text{euc}} p_j \le 0$) or boundary violation is detected, solves for the exact positive root $\tau > 0$ such that $\|\eta_j + \tau p_j\|_{G(x_k)} \equiv \Delta_k$ and terminates with guaranteed Cauchy decrease.
3. **Adaptive Radius Update**:
   Evaluates $\rho_k = \frac{f(x_k) - f(R_{x_k}(\eta_k))}{m_k(0) - m_k(\eta_k)}$ along retraction $R_{x_k}(\eta) = x_k + \eta$, contracting radius ($\times 0.25$) on poor agreement ($\rho < 0.25$) and expanding ($\times 2.0$) on strong agreement ($\rho > 0.75$) near the boundary.

This same Steihaug-Toint tCG/adaptive-radius algorithm also has a per-subject counterpart:
`EtaOptimizerMode::TrustRegion` (`--eta-optimizer trust-region`) applies it to the *inner*
per-subject conditional-mode (EBE) search instead of the outer population fit. There the
coordinate is already flat/single-chart (no heterogeneous parameter charts to correct for), so no
Riemannian metric is needed — it is plain, non-Riemannian Steihaug-Toint tCG, implemented
independently in `mantra-engine` (`eta_steihaug_toint_tcg`, `trust_region_eta_search`) rather than
reused from `fit_rtr` here, since `mantra-engine` sits below `mantra-fit` in the crate dependency
graph. See [`validation/population/optimizer_runtime.md`](../population/optimizer_runtime.md) for
its per-subject wall-clock/iteration-count comparison against `damped_newton`/`fisher_scoring`.

### G. Euclidean Steepest Descent (`fit_euclidean`)
Unconditioned descent along the normalized Euclidean gradient:
$$p_k = - \frac{g_k}{\max(\|g_k\|_2, 1.0)}$$

---

## 2. Empirical Benchmark Comparison

The benchmark is executed automatically via `cargo run --release -p mantra-fit --example optimizer_ablation_benchmark` on the standard synthetic population dataset (`validation/basic/fixtures/simple_initial.model.json`, 8 subjects, 72 observations, 3 fixed effects $CL, V, Ka$, 3 random effects $\omega_{CL}^2, \omega_V^2, \omega_{Ka}^2$, 2 residual parameters $\sigma_{\text{add}}, \sigma_{\text{prop}}$).

### Summary Table

<!-- benchmark:start -->
| Optimizer | Metric / preconditioner | Iterations | Status | Final Laplace NLL | Final gradient norm | CL error vs. truth |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| `rtr` | Riemannian trust region (Steihaug-Toint tCG) | 7 | Converged | -32.9843 | $3.77 \times 10^{-8}$ | 0.67 % |
| `lbfgs` | Euclidean L-BFGS (m = 10, Powell damped) | 28 | Converged | -32.9843 | 0.00653 | 0.67 % |
| `bfgs` | Euclidean BFGS (Powell damped) | 23 | Converged | -32.9843 | 0.00259 | 0.67 % |
| `rbfgs` | Riemannian BFGS (isometric transport) | 19 | Converged | -32.9842 | 0.00982 | 0.70 % |
| `fisher` | Riemannian expected information | 30 | Max iterations | -32.9390 | 6.68 | 1.83 % |
| `natural-gradient` | Riemannian block-diagonal FIM | 30 | Max iterations | -32.9379 | 6.74 | 1.84 % |
| `euclidean` | Unconditioned steepest descent | 30 | Max iterations | -32.7245 | 4.07 | 0.01 % |

*simple_population (8 subjects, 72 observations); at most 30 iterations, gradient tolerance 0.0001, objective tolerance 0.0001. Initial NLL from the displaced start: -26.7652. Ground truth: CL = 4.0, V = 20.0, Ka = 1.2.*
<!-- benchmark:end -->

---

## 3. Independent Oracle Verification

Per MANTRA's scientific invariants, all optimizer calculations are validated against independent Rust reference implementations (`mantra-reference::optimizers`) and external Python/NumPy/SciPy oracles (`validation/scripts/verify_optimizer_oracles.py`):

<!-- oracle:start -->
| Calculation / invariant | Independent oracle | Max observed error | Tolerance | Status |
|:---|:---|:---:|:---:|:---:|
| Quadratic inverse-Hessian recovery ($H_d = A^{-1}$) | Nocedal & Wright Theorem 6.1 closed form | $1.52 \times 10^{-14}$ | $1.00 \times 10^{-11}$ | **PASS** |
| Non-convex minimization | `scipy.optimize.minimize(method='BFGS')` on Rosenbrock | $6.12 \times 10^{-8}$ | $1.00 \times 10^{-5}$ | **PASS** |
| Powell damping curvature ($s^T \bar{y} \ge 0.2 s^T B s$) | Adversarial non-convex secant stress test ($s^T y \le 0$) | 0 | $1.00 \times 10^{-14}$ | **PASS** |
| Riemannian vector transport isometry | Inner products before and after transport | $2.84 \times 10^{-14}$ | $1.00 \times 10^{-13}$ | **PASS** |
| Riemannian transport invertibility | Transport and its inverse | $4.44 \times 10^{-16}$ | $1.00 \times 10^{-13}$ | **PASS** |
| Riemannian secant equation ($\mathcal{H}_{k+1} \bar{y}_k = s_k$) | Operator action on the damped gradient difference | $1.00 \times 10^{-14}$ | $1.00 \times 10^{-12}$ | **PASS** |
| Riemannian self-adjointness | $G \mathcal{H}$ against its transpose | $2.49 \times 10^{-14}$ | $1.00 \times 10^{-12}$ | **PASS** |
| Steihaug-Toint tCG boundary | Truncated CG on an indefinite quadratic under a metric $G$ | $2.22 \times 10^{-16}$ | $1.00 \times 10^{-12}$ | **PASS** |
<!-- oracle:end -->

Two invariants are held by Rust tests rather than this report: the L-BFGS two-loop recursion against
the dense unrolled BFGS operator (`crates/mantra-fit/src/tests/trust_region.rs`,
`lbfgs_two_loop_matches_unrolled_dense_bfgs_oracle`), and `mantra-engine`'s independent per-subject
tCG (`eta_steihaug_toint_tcg`) against the same negative-curvature-boundary and
unconstrained-Newton-recovery invariants (`crates/mantra-engine/src/lib.rs`,
`eta_steihaug_toint_*`).

Machine-readable verification report: [`validation/optimizers/reports/oracle_verification.json`](reports/oracle_verification.json).

---

## 4. Diagnostic Visualizations

<!-- tiers:start -->
Issue #168: the 30-max-iteration study below is the on-demand full study (`just
optimizer-ablation`), not what runs every commit. `just validation` runs a reduced
`--max-iterations 8` smoke slice inline instead (same 7 optimizers, less convergence evidence per
optimizer), written to `reports/optimizer_ablation_benchmark_smoke.json` and plotted to
`assets/optimizer-convergence-smoke.png`/`assets/optimizer-step-profile-smoke.png` — the
observations and images below describe the full study only.
<!-- tiers:end -->

### Convergence Trajectories & Gradient Norm Profiles
![Optimizer Convergence](assets/optimizer-convergence.png)

The numbers below are the table's (section 2), read from the same report.

<!-- observations:start -->
1. **Objective trajectories**:
   - **RTR** reaches the lowest Laplace negative log-likelihood (-32.9843) in the fewest iterations (7).
   - **R-BFGS, BFGS and L-BFGS** converge to the same optimum, within $8.25 \times 10^{-5}$ of RTR's objective, in 2.7 to 4.0 times
     as many iterations.
   - **Natural gradient and Fisher scoring** make large early progress, slow in the ill-conditioned
     valley, and stop at the iteration cap 0.045 to 0.046 above the optimum.
   - **Steepest descent** is still descending at the cap, furthest from the optimum (0.260 above it).

2. **Gradient norm decay**:
   - RTR drives the gradient norm to $3.77 \times 10^{-8}$, meeting first- and second-order optimality.
   - The quasi-Newton methods stop with gradient norms of 0.00259 to 0.00982, at their objective
     tolerance.
<!-- observations:end -->

---

### Step Size Behavior and Parameter Recovery
![Optimizer Step Profiles](assets/optimizer-step-profile.png)

1. **Step Size Acceptance**:
   - RTR expands its trust-region radius rapidly as quadratic model agreement $\rho \approx 1.0$, taking large global steps and achieving asymptotic quadratic convergence.
   - R-BFGS, BFGS, and L-BFGS accept unit step sizes ($\alpha = 1.0$) in the asymptotic basin.
<!-- accuracy:start -->
2. **Parameter Accuracy**:
   - RTR, R-BFGS, BFGS, and L-BFGS recover clearance within $0.67\% - 0.70\%$ of ground truth.
<!-- accuracy:end -->

---

## 5. CLI Usage

The population fitting CLI command supports independent selection of outer population and inner subject-mode optimizers:

```sh
# Riemannian Trust-Region (Steihaug-Toint tCG)
cargo run -p mantra-cli -- fit model.json events.json --optimizer riemannian-trust-region

# Or using shorthand alias
cargo run -p mantra-cli -- fit model.json events.json --optimizer rtr

# Riemannian BFGS with isometric vector transport
cargo run -p mantra-cli -- fit model.json events.json --optimizer rbfgs --eta-optimizer damped-newton

# Riemannian Natural Gradient (default) with Damped Newton conditional mode
cargo run -p mantra-cli -- fit model.json events.json --optimizer natural-gradient --eta-optimizer damped-newton

# Full Fisher scoring with Fisher conditional mode
cargo run -p mantra-cli -- fit model.json events.json --optimizer fisher --eta-optimizer fisher-scoring

# Riemannian Natural Gradient outer fit with trust-region (Steihaug-Toint tCG) conditional mode
cargo run -p mantra-cli -- fit model.json events.json --optimizer natural-gradient --eta-optimizer trust-region

# Dense Powell-damped Euclidean BFGS
cargo run -p mantra-cli -- fit model.json events.json --optimizer bfgs

# Limited-memory L-BFGS
cargo run -p mantra-cli -- fit model.json events.json --optimizer lbfgs

# Unconditioned Euclidean steepest descent
cargo run -p mantra-cli -- fit model.json events.json --optimizer euclidean
```

The selected optimizer and runtime policy are recorded in the resulting estimates JSON and run bundle manifests.
