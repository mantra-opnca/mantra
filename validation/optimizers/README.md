# Population Optimizer Ablation and Benchmark Layer

This layer documents the mathematical formulation, implementation, and empirical comparison of population parameter optimizers in `mantra-fit`, fulfilling **G1 Release Criteria (§6.3 criterion 7)** and resolving **[Issue #40](https://github.com/jprybylski/mantra/issues/40)**:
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

### E. Euclidean Steepest Descent (`fit_euclidean`)
Unconditioned descent along the normalized Euclidean gradient:
$$p_k = - \frac{g_k}{\max(\|g_k\|_2, 1.0)}$$

---

## 2. Empirical Benchmark Comparison

The benchmark is executed automatically via `cargo run --release -p mantra-fit --example optimizer_ablation_benchmark` on the standard synthetic population dataset (`validation/basic/fixtures/simple_initial.model.json`, 8 subjects, 72 observations, 3 fixed effects $CL, V, Ka$, 3 random effects $\omega_{CL}^2, \omega_V^2, \omega_{Ka}^2$, 2 residual parameters $\sigma_{\text{add}}, \sigma_{\text{prop}}$).

### Summary Table

| Optimizer | Metric / Preconditioner | Iterations | Status | Final Laplace NLL | Final $\|\nabla f\|_2$ | Wall-Clock (s) | $CL$ Error vs. Truth (%) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`lbfgs`** | Quasi-Newton ($m=10$, Powell damped) | **16** | **Converged** | **-32.9836** | **0.490** | **33.2 s** | **0.68 %** |
| **`bfgs`** | Quasi-Newton (dense, Powell damped) | **19** | **Converged** | **-32.9840** | **0.765** | **38.3 s** | **0.70 %** |
| **`fisher`** | Riemannian REML Expected Info | 30 | Converged | -32.9390 | 6.753 | 55.2 s | 1.84 % |
| **`natural-gradient`** | Riemannian Block-Diagonal FIM | 30 | Max Iters | -32.9379 | 6.744 | 104.4 s | 1.84 % |
| **`euclidean`** | Unconditioned Steepest Descent | 21 | Stalled | -31.1338 | 30.494 | 39.9 s | 5.66 % |

*Note: Initial NLL from perturbed starting point: $-26.7652$. Ground truth parameters: $CL = 4.0, V = 20.0, Ka = 1.2$.*

---

## 3. Diagnostic Visualizations

### Convergence Trajectories & Gradient Norm Profiles
![Optimizer Convergence](assets/optimizer-convergence.png)

1. **Panel 1 & 2 (Objective & Excess NLL)**:
   - **Riemannian Natural Gradient & Fisher Scoring** make the largest immediate decrease on step 1 (NLL dropping from $-26.77$ down to $-31.38$), demonstrating the power of the Fisher Information metric in guiding the initial descent direction through parameter scale differences.
   - **BFGS & L-BFGS** rapidly build second-order curvature information. Once the approximate inverse Hessian captures parameter coupling (iterations 5–15), they achieve quadratic-like convergence, driving the NLL down to $-32.9840$.
   - **Steepest Descent** stalls at $-31.13$, trapped along an ill-conditioned ravine.

2. **Panel 3 (Gradient Norm $\|\nabla f\|_2$)**:
   - BFGS and L-BFGS reduce the gradient norm from $22.5$ down to $0.77$ and $0.49$, satisfying the first-order optimality condition.
   - Steepest descent terminates with a large residual gradient ($\|\nabla f\|_2 \approx 30.5$) because step sizes shrink to zero ($0.125$) along the ravine walls.

3. **Panel 4 (Wall-Clock Efficiency)**:
   - L-BFGS achieves the lowest wall-clock time to convergence ($33.2\text{ s}$), closely followed by dense BFGS ($38.3\text{ s}$). Because quasi-Newton updates cost $O(D)$ or $O(D^2)$ arithmetic rather than solving per-subject sensitivity ODEs for the FIM, each step is significantly faster.

---

### Step Size Behavior and Parameter Recovery
![Optimizer Step Profiles](assets/optimizer-step-profile.png)

1. **Step Size Stability**:
   - Natural gradient and Fisher scoring take full unit steps ($\alpha = 1.0$) across nearly all iterations without line-search backtracking, reflecting well-calibrated Riemannian metric scaling.
   - BFGS takes unit steps ($\alpha = 1.0$) once the inverse Hessian estimate has settled.
   - Steepest descent requires severe backtracking ($\alpha \le 0.125$), confirming poor scaling.

2. **Parameter Accuracy**:
   - BFGS and L-BFGS achieve the most accurate parameter recovery for clearance ($<0.70\%$ error vs ground truth), while steepest descent has significant bias ($>5.6\%$).

---

## 4. CLI Usage

The population fitting CLI command supports selecting the optimizer via the `--optimizer` flag:

```sh
# Default Riemannian natural-gradient
cargo run -p mantra-cli -- fit model.json events.json --optimizer natural-gradient

# Full Fisher scoring
cargo run -p mantra-cli -- fit model.json events.json --optimizer fisher

# Dense Powell-damped BFGS
cargo run -p mantra-cli -- fit model.json events.json --optimizer bfgs

# Limited-memory L-BFGS
cargo run -p mantra-cli -- fit model.json events.json --optimizer lbfgs

# Unconditioned Euclidean steepest descent
cargo run -p mantra-cli -- fit model.json events.json --optimizer euclidean
```

The selected optimizer and its metric provenance are recorded in the resulting estimates JSON and run bundle manifests.
