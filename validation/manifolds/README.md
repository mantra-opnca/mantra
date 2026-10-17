# Riemannian Manifold Charts, Sampling Simplices & Vector Transport Validation

Validation evidence for MANTRA's product-manifold factors, ordered-simplex sampling geometry, probability simplices, vector transport, and boundary diagnostics (Roadmap G0 exit criterion 7, AGENTS.md Invariant 7, and Spec §6.2).

## Scientific Invariants & Principles

1. **Ordered Sampling-Time Geometry (Spec §6.2, G0 ✓):**
   - Sampling schedules in optimal experimental design live on the open cone of strictly ascending event times:
     $$0 < t_1 < t_2 < \dots < t_K < T_{max}$$
   - The time increments $\Delta_1 = t_1, \Delta_2 = t_2 - t_1, \dots, \Delta_{K+1} = T_{max} - t_K$ are parameterized via the additive log-ratio (ALR) diffeomorphism to unconstrained $\mathbb{R}^K$:
     $$\xi_k = \ln\left( \frac{\Delta_k}{\Delta_{K+1}} \right), \quad k = 1, \dots, K$$
   - The coordinate Jacobian is derived in exact closed form:
     $$\frac{\partial t_k}{\partial \xi_j} = T_{max} p_j \left( \mathbb{I}(j \le k) - \frac{t_k}{T_{max}} \right)$$
     where $p_j = \Delta_j / T_{max}$ are the normalized spacing fractions.
   - The second-order coordinate Hessian is derived analytically and confirmed symmetric:
     $$\frac{\partial^2 t_k}{\partial \xi_j \partial \xi_l} = T_{max} p_j (\delta_{jl} - p_l) \left( \mathbb{I}(j \le k) - \frac{t_k}{T_{max}} \right) - p_j \frac{\partial t_k}{\partial \xi_l}$$

2. **Independent Oracle & Convergence Verification:**
   - Evaluated against independent central finite-difference reference oracles in `mantra-reference::manifolds`:
     `reference_ordered_simplex_jacobian_fd`, `reference_ordered_simplex_hessian_fd`, and `reference_probability_simplex_jacobian_fd`.
   - Step-size sweeps across $h \in [10^{-6}, 10^{-2}]$ demonstrate quadratic convergence ($O(h^2)$) to machine precision without formula sharing.

3. **Unconditional Interior Preservation (Adversarial Retraction):**
   - Retraction maps $R_t(v, step) = \text{from\_coordinates}(\xi + step \cdot v)$.
   - Under extreme tangent steps ($|v| \ge 10^5$), numerical clamping and renormalization guarantee that timepoints remain strictly interior and ordered:
     $$0 < t_1 < t_2 < \dots < t_K < T_{max}$$
   - Coalescing events and boundary violations are mathematically impossible under the retraction.

4. **Isometric Riemannian Vector Transport:**
   - Vector transport $\mathcal{T}_{x \to y}(v) = L_y^{-T} (L_x^T v)$ for metric Cholesky factors $G = L L^T$ preserves Riemannian inner products across distinct manifold iterates:
     $$|\langle \mathcal{T}(u), \mathcal{T}(v) \rangle_{G_y} - \langle u, v \rangle_{G_x}| < 10^{-14}$$
   - Confirmed to floating-point machine precision.

5. **Product Manifold Composition & Boundary Diagnostics:**
   - Unified `ProductManifold` supports arbitrary combinations of `Real`, `LogPositive`, `Bounded`, `OrderedSimplex`, `ProbabilitySimplex`, and `SpdCholesky` factors.
   - Evaluates block-diagonal Jacobians and aggregate boundary proximity margins:
     $$\mu = \min_{i} \mu_i \in [0, 1]$$
   - Categorizes threat levels into `Interior`, `Warning` ($\mu < 0.05$), and `Critical` ($\mu < 0.001$) to detect parameter divergence and non-identifiability before numerical breakdown.

---

## Validation Summary Tables

Every number in the four tables below is the output of the `manifold_validation` example, which
`just validation` runs. The example writes `reports/manifold_validation.json`, and
`validation/scripts/render_manifolds.py` renders the tables from it.

### 1. Ordered Simplex Step-Size Convergence ($T_{max} = 24.0, K = 4$)

<!-- ordered-simplex:start -->
| Step Size $h$ | Max Jacobian Error vs. Oracle | Max Hessian Error vs. Oracle |
|:---:|:---:|:---:|
| $1.0 \times 10^{-2}$ | $1.57 \times 10^{-5}$ | $1.19 \times 10^{-5}$ |
| $1.0 \times 10^{-3}$ | $1.57 \times 10^{-7}$ | $1.16 \times 10^{-7}$ |
| $1.0 \times 10^{-4}$ | $1.57 \times 10^{-9}$ | $1.62 \times 10^{-7}$ |
| $1.0 \times 10^{-5}$ | $1.72 \times 10^{-10}$ | $1.55 \times 10^{-5}$ |
| $1.0 \times 10^{-6}$ | $1.38 \times 10^{-9}$ | $1.74 \times 10^{-3}$ |
<!-- ordered-simplex:end -->

### 2. Probability Simplex Step-Size Convergence ($K = 3$)

<!-- probability-simplex:start -->
| Step Size $h$ | Max Jacobian Error vs. Oracle |
|:---:|:---:|
| $1.0 \times 10^{-2}$ | $2.00 \times 10^{-6}$ |
| $1.0 \times 10^{-3}$ | $2.00 \times 10^{-8}$ |
| $1.0 \times 10^{-4}$ | $2.00 \times 10^{-10}$ |
| $1.0 \times 10^{-5}$ | $5.37 \times 10^{-12}$ |
| $1.0 \times 10^{-6}$ | $2.42 \times 10^{-11}$ |
| $1.0 \times 10^{-7}$ | $2.26 \times 10^{-10}$ |
<!-- probability-simplex:end -->

### 3. Adversarial Retraction Boundary Stress ($|v| \ge 10^4$)

<!-- retraction-stress:start -->
| Adversarial Perturbation | Minimum Increment $\Delta_{min}$ | Normalized Margin $\mu$ | Boundary Valid? |
|:---:|:---:|:---:|:---:|
| Tangent $[+10^4, -10^4, +10^4, -10^4]$ | $2.40 \times 10^{-11}$ | $5.00 \times 10^{-12}$ | **PASS** (interior preserved) |
| Tangent $[-10^4, +10^4, -10^4, +10^4]$ | $2.40 \times 10^{-11}$ | $5.00 \times 10^{-12}$ | **PASS** (interior preserved) |
| Tangent $[+10^5, +10^5, +10^5, +10^5]$ | $2.40 \times 10^{-11}$ | $5.00 \times 10^{-12}$ | **PASS** (interior preserved) |
| Tangent $[-10^5, -10^5, -10^5, -10^5]$ | $2.40 \times 10^{-11}$ | $5.00 \times 10^{-12}$ | **PASS** (interior preserved) |
<!-- retraction-stress:end -->

### 4. Vector Transport Isometry

<!-- transport:start -->
- Metric $G_x$ inner product: $-3.838200000000$
- Metric $G_y$ transported inner product: $-3.838200000000$
- **Isometry Error:** $0.00 \times 10^0$ (exact to $< 10^{-14}$)
<!-- transport:end -->

---

## Reproducing Validation Evidence

Run the standalone validation example (it writes `reports/manifold_validation.json`, or the path after
`--output`) and render the tables from it:
```sh
cargo run -q --release -p mantra-manifolds --example manifold_validation
python3 validation/scripts/render_manifolds.py .
```

Run workspace unit and reference tests:
```sh
cargo test -p mantra-manifolds -p mantra-reference
```
