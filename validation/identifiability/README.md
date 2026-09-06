# Unidentifiable Subject Random Effects & Prior Projection Validation (Issue #77)

This validation layer documents and verifies MANTRA's handling of unidentifiable subject random effects and non-converged conditional modes via identifiability screening and conditional prior projection, resolving **[Issue #77](https://github.com/jprybylski/mantra/issues/77)**:
> *"Handle unidentifiable subject random effects and non-converged conditional modes via prior projection or zero-clamping policy"*

---

## 1. Problem Statement & Motivation

In heterogeneous clinical cohorts combining rich PK studies with sparse observational or trough-only sampling designs (e.g. Study 2 and Study 3 in `validation/large_scale`), individual subjects often lack observations during specific kinetic phases (such as the oral absorption phase $t \le 4\,\text{h}$ or rapid distribution phase).

For such subjects:
1. **Unidentifiable Random Effects**: The observational data provides virtually zero sensitivity to parameters like absorption rate ($\nabla_{\eta_{Ka}} \hat{y}_i \approx 0$). The individual data Fisher Information Matrix (FIM) $F_i = J_i^T \Sigma_i^{-1} J_i$ has diagonal entries $F_{i, Ka, Ka} \approx 0$ and eigenvalues $\lambda \approx 0$.
2. **Prior Dominance & Line-Search Stagnation**: The conditional mode objective:
   $$Q_i(\theta, \eta) = -\ell_i(y_i \mid \theta, \eta) + \frac{1}{2} \eta^T \Omega^{-1} \eta$$
   along $\eta_{Ka}$ is governed solely by the shrinkage prior. While the true theoretical MAP mode along this unobservable subspace is governed purely by the prior mean conditioned on the identified parameters ($\eta_{Ka}^* = \mathbb{E}[\eta_{Ka} \mid \eta_A] = \Omega_{Ka, A} \Omega_{AA}^{-1} \eta_A$, or $0$ when uncorrelated), unconstrained gradient-based line searches frequently stagnate before reaching tight tolerances (`eta_tolerance = 1e-6`) due to flat likelihood valleys, floating-point roundoff, or step-size underflow.
3. **Engine Status**: In unconstrained mode (`Ignore`), line searches terminate with non-zero gradient norms (e.g. $10^{-4}$), leaving subjects marked `converged: false` and triggering `PopulationStatus::Unconverged` or boundary diagnostic warnings in `mantra-fit`.

---

## 2. Mathematical Foundations

### 2.1. Individual Identifiability Screening

At the start of subject evaluation (at $\eta = \mathbf{0}$), MANTRA computes the individual data Fisher Information Matrix:
$$F_i(\mathbf{0}) = \sum_{j=1}^{n_i} w_{ij} \left( \left.\frac{\partial \hat{y}_{ij}}{\partial \eta}\right|_{\eta=\mathbf{0}} \right) \left( \left.\frac{\partial \hat{y}_{ij}}{\partial \eta}\right|_{\eta=\mathbf{0}} \right)^T$$
where $w_{ij} = 1/\sigma_{ij}^2$.
For each coordinate $k \in \{0, \dots, q-1\}$, data sensitivity is assessed against `RuntimePolicy.identifiability_threshold` ($\epsilon_{\text{identifiable}}$, default $0.01$):
- If $F_{i, kk} \ge \epsilon_{\text{identifiable}}$: coordinate $k$ is **identified** ($k \in A$, dimension $q_A$).
- If $F_{i, kk} < \epsilon_{\text{identifiable}}$: coordinate $k$ is **unidentifiable** ($k \in U$, dimension $q_U$).

Sensitivities for well-observed phases are typically $\mathcal{O}(10^1)$ to $\mathcal{O}(10^3)$, whereas unobserved kinetic phases have $F_{kk} \approx 10^{-3}$ to $10^{-16}$, providing a clear numerical separation.

### 2.2. Subspace Partitioning & Prior Projection

Partition $\eta$ and the prior covariance $\Omega$:
$$\eta = \begin{bmatrix} \eta_A \\ \eta_U \end{bmatrix}, \quad \Omega = \begin{bmatrix} \Omega_{AA} & \Omega_{AU} \\ \Omega_{UA} & \Omega_{UU} \end{bmatrix}$$
Because data sensitivity along $\eta_U$ is negligible ($\nabla_{\eta_U} \ell_i \approx 0$), $-\ell_i(y_i \mid \theta, \eta) \approx -\ell_i(y_i \mid \theta, \eta_A)$. The prior quadratic form decomposes identically as:
$$\eta^T \Omega^{-1} \eta = \eta_A^T \Omega_{AA}^{-1} \eta_A + (\eta_U - \mu_{U|A})^T \Omega_{U|A}^{-1} (\eta_U - \mu_{U|A})$$
where:
$$\mu_{U|A} = \mathbb{E}[\eta_U \mid \eta_A] = \Omega_{UA} \Omega_{AA}^{-1} \eta_A$$
$$\Omega_{U|A} = \Omega_{UU} - \Omega_{UA} \Omega_{AA}^{-1} \Omega_{AU} \quad \text{(Schur complement)}$$

For any active $\eta_A$, the conditional objective $Q_i(\theta, \eta)$ is strictly minimized over $\eta_U$ when the second quadratic form vanishes:
$$\eta_U^*(\eta_A) = \mu_{U|A} = \Omega_{UA} \Omega_{AA}^{-1} \eta_A$$
When $\Omega$ is diagonal (uncorrelated random effects), $\Omega_{UA} = \mathbf{0}$, reducing to pure zero-clamping: $\eta_U^* = \mathbf{0}$.

### 2.3. Subspace-Constrained Optimization

Define the linear lifting operator $M \in \mathbb{R}^{q \times q_A}$ such that $\eta = M \eta_A$:
$$M_{A, :} = I_{q_A}, \quad M_{U, :} = \Omega_{UA} \Omega_{AA}^{-1}$$
The constrained objective $\widetilde{Q}_i(\eta_A) = Q_i(M \eta_A)$ on $\mathbb{R}^{q_A}$ satisfies:
$$\nabla_{\eta_A} \widetilde{Q}_i = M^T \nabla_\eta Q_i(M \eta_A)$$
$$\nabla_{\eta_A}^2 \widetilde{Q}_i = M^T \nabla_\eta^2 Q_i(M \eta_A) M$$

Optimization (Damped Newton or Fisher scoring) proceeds exclusively on $\eta_A \in \mathbb{R}^{q_A}$, where curvature is strictly positive definite and well-conditioned. At the subspace mode $\hat{\eta}_A$, the full gradient along $U$ vanishes automatically:
$$[\nabla_\eta Q_i]_U \approx [\Omega^{-1} \hat{\eta}]_U = \Lambda_{UA} \hat{\eta}_A + \Lambda_{UU} \hat{\eta}_U = \Lambda_{UA} \hat{\eta}_A - \Lambda_{UU} (\Lambda_{UU}^{-1} \Lambda_{UA} \hat{\eta}_A) \equiv \mathbf{0}$$
ensuring both $\|\nabla_{\eta_A} \widetilde{Q}_i\| \le \epsilon$ and $\|\nabla_\eta Q_i\| \le \epsilon$.

### 2.4. Laplace Determinant & Marginal Invariance

At the conditional mode $\hat{\eta} = M \hat{\eta}_A$, the full posterior Hessian $H_i = \nabla_\eta^2 Q_i$ partitions into:
$$H_i = \begin{bmatrix} \nabla_{\eta_A}^2 (-\ell_i) + \Lambda_{AA} & \Lambda_{AU} \\ \Lambda_{UA} & \Lambda_{UU} \end{bmatrix}$$
where $\Lambda = \Omega^{-1}$. By the Schur complement determinant identity:
$$\det(H_i) = \det(\Lambda_{UU}) \cdot \det\left( (\nabla_{\eta_A}^2 (-\ell_i) + \Lambda_{AA}) - \Lambda_{AU} \Lambda_{UU}^{-1} \Lambda_{UA} \right)$$
Because $\Lambda_{AA} - \Lambda_{AU} \Lambda_{UU}^{-1} \Lambda_{UA} = \Omega_{AA}^{-1}$ and $\det(\Lambda_{UU}) = \det(\Omega_{U|A})^{-1}$:
$$\det(H_i) = \det(H_{i, AA}^{\text{eff}}) \cdot \det(\Omega_{U|A})^{-1}$$

In the Laplace marginal log-likelihood:
$$\frac{1}{2} \log \det(H_i) - \frac{q}{2} \log(2\pi) = \left[ \frac{1}{2} \log \det(H_{i, AA}^{\text{eff}}) - \frac{q_A}{2} \log(2\pi) \right] + \left[ -\frac{1}{2} \log \det(\Omega_{U|A}) - \frac{q_U}{2} \log(2\pi) \right]$$
The integral over the unidentifiable coordinates $\eta_U$ integrates out analytically to unity under the conditional Gaussian prior:
$$\int_{\mathbb{R}^{q_U}} \frac{1}{(2\pi)^{q_U/2} |\det \Omega_{U|A}|^{1/2}} \exp\left(-\frac{1}{2} (\eta_U - \mu_{U|A})^T \Omega_{U|A}^{-1} (\eta_U - \mu_{U|A})\right) \mathrm{d}\eta_U \equiv 1$$
The full Laplace objective evaluated at the projected mode matches the analytical marginalization over $\eta_U$ bit-for-bit.

### 2.5. Implicit Function Theorem (IFT) Sensitivity

Parameter sensitivities $\frac{\mathrm{d}\hat{\eta}_i}{\mathrm{d}\theta} = -H_i^{-1} \nabla_{\eta \theta}^2 Q_i$ remain stable because $H_i$ is regularized along $U$ by $\Lambda_{UU} = \Omega_{U|A}^{-1} \succ 0$.
For parameters $\theta$ affecting only the active kinetic phases (e.g. $CL, V$), $[\nabla_{\eta \theta}^2 Q_i]_U \approx 0$, yielding:
$$\frac{\mathrm{d}\hat{\eta}_A}{\mathrm{d}\theta} = -[H_{i, AA}^{\text{eff}}]^{-1} \nabla_{\eta_A \theta}^2 Q_i, \quad \frac{\mathrm{d}\hat{\eta}_U}{\mathrm{d}\theta} = \Omega_{UA} \Omega_{AA}^{-1} \frac{\mathrm{d}\hat{\eta}_A}{\mathrm{d}\theta}$$
Derivative closure is exact and verified against finite differences with subspace re-optimization.

---

## 3. Declarative Policies in `RuntimePolicy`

| Policy (`unidentifiable_eta_policy`) | Behavior | Target Use Case |
|---|---|---|
| **`ignore`** (default) | Optimizes all $q$ coordinates unconstrained without identifiability screening. | Full legacy backward compatibility; rich cohorts where all parameters are identifiable. |
| **`shrink-to-prior-mean`** | Screens $F_{i, kk} < \epsilon$; optimizes identified subspace $\eta_A$; projects $\hat{\eta}_U = \Omega_{UA} \Omega_{AA}^{-1} \hat{\eta}_A$; reports provenance. | Heterogeneous/sparse cohorts, trough monitoring studies, real-world observational designs. |
| **`strict-error`** | Screens $F_{i, kk} < \epsilon$; if any coordinate is unidentifiable, fails immediately with `SubjectErrorKind::UnidentifiableRandomEffect`. | Rigorous clinical trial screening where missing kinetic phase data is a protocol violation. |

---

## 4. Scientific Invariants & Provenance (AGENTS.md)

In strict accordance with **AGENTS.md Invariants 1 & 2**:
- `SubjectEvaluation` reports explicit identifiability provenance:
  - `identified_dimensions: usize` (e.g. `2` out of $3$).
  - `clamped_etas: Vec<String>` (e.g. `["ETA_KA"]`).
- No quantity is reported without declared treatment: unidentifiable random effects are declared as clamped/projected to the conditional prior mean.
- Unobserved subjects (zero observation records) evaluate cleanly with `identified_dimensions: 0`, $\hat{\eta} = \mathbf{0}$, and contribution $\Delta \mathcal{L} \equiv 0.0$ to the population objective.

---

## 5. Verification Commands

```bash
# 1. Evaluate population under shrink-to-prior-mean
cargo run -q --release -p mantra-cli -- evaluate-population \
    validation/identifiability/fixtures/sparse_trough_population.model.json \
    validation/identifiability/fixtures/sparse_trough_population.events.json \
    --unidentifiable-eta-policy shrink-to-prior-mean \
    --output validation/identifiability/reports/shrink_to_prior_mean_evaluation.json

# 2. Evaluate population under strict-error (with failure capture)
cargo run -q --release -p mantra-cli -- evaluate-population \
    validation/identifiability/fixtures/sparse_trough_population.model.json \
    validation/identifiability/fixtures/sparse_trough_population.events.json \
    --unidentifiable-eta-policy strict-error \
    --capture-failures \
    --output validation/identifiability/reports/strict_error_evaluation.json

# 3. Evaluate population under ignore (legacy unconditional optimization)
cargo run -q --release -p mantra-cli -- evaluate-population \
    validation/identifiability/fixtures/sparse_trough_population.model.json \
    validation/identifiability/fixtures/sparse_trough_population.events.json \
    --unidentifiable-eta-policy ignore \
    --output validation/identifiability/reports/ignore_policy_evaluation.json

# 4. Run independent mathematical oracle validation
cargo run -q --release -p mantra-engine --example identifiability_oracle_validation

# 5. Generate visual diagnostics
python3 validation/scripts/plot_identifiability_diagnostics.py .
```

---

## 6. Visual Diagnostics

![Identifiability Diagnostics](assets/identifiability_diagnostics.png)

