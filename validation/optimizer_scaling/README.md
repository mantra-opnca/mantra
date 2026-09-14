# Population Optimizer Parameter Dimension Scaling Benchmark (Issue #75)

This validation layer documents the empirical and asymptotic scaling of population parameter optimizers in `mantra-fit` as parameter dimensionality grows, fulfilling **[Issue #75](https://github.com/jprybylski/mantra/issues/75)** and Roadmap G0 optimizer coverage requirements:
> *"Benchmark optimizer scaling with number of fixed, random and residual effect parameter: Currently there is no evidence how each optimizer performance changes as number of parameters increase. It may be reasonable to use a large dataset and similar complex structural model for this assessment so each parameter is known to be identifiable and there is enough computational need to distinguish the difference in runtimes and resource usage."*

---

## 1. Multi-Tier Parameter Hierarchy

The benchmark evaluates all seven population optimizers across four nested, structurally identifiable extravascular pharmacokinetic tiers designed to systematically isolate and measure scaling with respect to population fixed effects ($p_\theta$), each individual's random-effect vector ($q_\eta$), and residual variance/error-model parameters ($r_\sigma$).

On the unconstrained population product manifold $\mathcal{M} = \mathbb{R}^{p_\theta} \times \operatorname{SPD}(q_\eta) \times \mathbb{R}_+^{r_\sigma}$, parameter coordinates decompose into:
$$\theta_{\mathrm{population}} = \begin{bmatrix} \theta_{\text{fixed}} \\ \theta_{\Omega} \\ \theta_{\sigma} \end{bmatrix} \in \mathbb{R}^D, \quad D = p_\theta + \frac{q_\eta(q_\eta+1)}{2} + r_\sigma$$

For $N$ subjects there are $Nq_\eta$ realized individual eta values in the dataset, but they are
not one population optimization block. Each subject mode is solved and differentiated separately,
so its exact higher-order carrier has $n=p_\theta+r_\sigma+q_\eta$ coordinates. Patient count
scales total work and concurrency-dependent memory, not $n$. The same $q_\eta$ is the row/column
dimension of the shared population covariance $\Omega$: a diagonal $\Omega$ has $q_\eta$ fitted
variance terms, whereas the dense chart has $q_\eta(q_\eta+1)/2$ fitted covariance coordinates.

| Tier | Structural Model | Population Fixed Effects ($p_\theta$) | Per-Subject $\eta_i$ Dimension ($q_\eta$) | $\dim(\Omega) = \frac{q_\eta(q_\eta+1)}{2}$ | Residual $\sigma$ Parameters ($r_\sigma$) | Per-Subject AD Dimension ($n=p_\theta+r_\sigma+q_\eta$) | Total Manifold Dimension ($D$) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1** | 1-compartment additive | 3 (`CL`, `V`, `Ka`) | 1 (`ETA_CL`) | 1 | 1 (Additive) | **5** | **5** |
| **Tier 2** | 1-compartment combined | 3 (`CL`, `V`, `Ka`) | 2 (`ETA_CL`, `ETA_V`) | 3 | 2 (Add + Prop) | **7** | **8** |
| **Tier 3** | 1-compartment full IIV | 3 (`CL`, `V`, `Ka`) | 3 (`ETA_CL`, `ETA_V`, `ETA_KA`) | 6 | 2 (Add + Prop) | **8** | **11** |
| **Tier 4** | 2-compartment mammillary | 5 (`CL`, `V`, `Q1`, `V2`, `Ka`) | 3 (`ETA_CL`, `ETA_V`, `ETA_KA`) | 6 | 2 (Add + Prop) | **10** | **13** |

### Parameter Scaling Dimensions:
1. **Tier 1 $\to$ Tier 2**: Scales residual $\sigma$ parameters ($r_\sigma = 1 \to 2$) and the individual eta/covariance model ($q_\eta = 1 \to 2, \dim(\Omega) = 1 \to 3$).
2. **Tier 2 $\to$ Tier 3**: Scales to three individual eta coordinates and their full population covariance ($q_\eta = 2 \to 3, \dim(\Omega) = 3 \to 6$).
3. **Tier 3 $\to$ Tier 4**: Scales structural population fixed effects ($p_\theta = 3 \to 5$) via peripheral clearance $Q_1$ and volume $V_2$.

Overall manifold dimension nearly triples ($D=5 \to 13$), and metric tensor entries increase by nearly a factor of 7 ($5^2 = 25 \to 13^2 = 169$). All four tiers utilize closed-form analytical kernels (Tiers 1–3: scalar exponential; Tier 4: $2 \times 2$ quadratic roots), eliminating transcendental numerical ODE overhead and isolating pure population optimizer geometry.

---

## 2. Theoretical Complexity Comparison

| Optimizer | Memory Footprint | Metric Assembly / Inversion | Step Direction Solve | Tangent Transport / Secant Update |
|:---|:---:|:---:|:---:|:---:|
| **Natural Gradient** | $O(D)$ | $O(p^3 + q^3 + r^3)$ blockwise | $O(p^2 + q^2 + r^2)$ | None |
| **Full Fisher Scoring** | $O(D^2)$ | $O(D^3)$ dense REML Cholesky | $O(D^2)$ triangular solve | None |
| **Euclidean BFGS** | $O(D^2)$ | None ($H_0 = I$) | $O(D^2)$ matrix-vector | $O(D^2)$ rank-2 Sherman-Morrison |
| **Limited-Memory L-BFGS** ($m=10$) | $\mathbf{O(m D)}$ | **None** | $\mathbf{O(m D)}$ two-loop recursion | $\mathbf{O(m D)}$ vector push |
| **Riemannian BFGS** | $O(D^2)$ | $O(D^3)$ metric Cholesky | $O(D^2)$ solve | $O(D^2)$ isometric transport |
| **Riemannian Trust-Region** | $O(D^2)$ | $O(D^2 \cdot N_{\text{subj}})$ Hessian | $O(k_{\text{CG}} \cdot D^2)$ Steihaug | None |
| **Euclidean Steepest Descent** | $O(D)$ | None | $O(D)$ scaling | None |

### Key Theoretical Insights:
1. **L-BFGS eliminates $O(D^2)$ storage and $O(D^3)$ inversions**: By retaining only $m=10$ displacement pairs, per-step complexity is strictly linear in $D$, making it asymptotically superior for high-dimensional models ($D \gg 50$).
2. **Block-diagonal Natural Gradient vs Dense Fisher**: Natural Gradient exploits the zero cross-block expected curvature between fixed effects, covariance coordinates, and residual errors. Inverting three uncoupled diagonal blocks costs $O(p^3) + O(q^3) + O(r^3)$ rather than $O(D^3)$, providing a substantial speedup as fixed effect dimension $p$ scales.
3. **Riemannian Trust-Region Curvature Guidance**: RTR solves a Steihaug-Toint truncated CG subproblem on the Fisher tangent space. While each iteration computes the exact implicit-function-theorem population Hessian, its quadratic model subproblem ensures robust Cauchy decrease even in ill-conditioned or negative-curvature directions.

---

## 3. Dataset Design & Identifiability

To ensure fair benchmarks where optimizers converge rather than stalling in unidentifiable parameter manifolds:
- **Cohort**: 16 adult subjects receiving repeated extravascular doses (100 mg at $t = 0.0$ h and $t = 24.0$ h).
- **Sampling Schedule**: 10 observation samples per subject across 3 days (72 hours):
  - Absorption and early distribution: $t = 0.5, 1.0, 2.0, 4.0$ h
  - Distribution and intermediate disposition: $t = 8.0, 12.0$ h
  - Predose trough: $t = 23.9$ h (strictly avoiding simultaneous-event ambiguity with the 24.0 h dose)
  - Post-second-dose peak: $t = 25.0$ h
  - Terminal elimination phases: $t = 48.0, 72.0$ h
- **Total Records**: 192 canonical events per tier (32 dosing events + 160 observations).
- **Data Generation**: Simulated via MANTRA's native stochastic simulation engine (`mantra simulate --seed ... --with-variability`) with ChaCha8 RNG, exact Cholesky matrix factorizations, and combined additive/proportional residual noise.

---

## 4. Empirical Benchmark Visualizations

Issue #168: the full 4-tier ($D=5,8,11,13$) sweep and peak-heap memory pass below are the
on-demand study (`just optimizer-scaling`), not what runs every commit. `just validation` runs a
reduced `--tiers 1,2` ($D=5,8$) smoke slice inline instead, verified by
`verify_optimizer_scaling.py --mode smoke` against `reports/optimizer_scaling_benchmark_smoke.json`
— the dashboard/observations below describe the full study only.

![Optimizer Scaling Dashboard](assets/optimizer_scaling_dashboard.png)

### Key Observations:

1. **Universal Monotonic Convergence ($\Delta\text{NLL} > 0$)**:
   - Across all 4 dimension tiers ($D = 5, 8, 11, 13$), all 7 population optimizers (Natural Gradient, Fisher Scoring, Euclidean Steepest Descent, BFGS, L-BFGS, Riemannian BFGS, and Riemannian Trust-Region) achieve strictly positive objective reduction without any numerical divergence, NaN failures, or line-search collapse.
   - Initial likelihood improvements are largest in Tier 1 ($\Delta\text{NLL} \approx 150–197$) and remain consistent across Tiers 2–4 ($\Delta\text{NLL} \approx 14–25$).

2. **Per-Step Time Clustering & Evaluator Dominance**:
   - For parameter dimensions $D \le 13$, the linear-algebra step update (matrix inversion, two-loop recursion, or vector transport) takes $< 0.1$ ms.
   - Over 99.9% of wall-clock time per iteration is consumed by individual conditional-mode solves ($\hat{\eta}_i$) and the exact implicit-function-theorem (IFT) gradient and Hessian evaluations across the cohort.
   - Consequently, all 7 optimizers exhibit closely clustered per-step runtimes within each structural class:
     - **Tier 1 ($D=5$, $n=5$, 1-cmt)**: 5.0–9.3 ms/step
     - **Tier 2 ($D=8$, $n=7$, 1-cmt)**: 12.3–25.5 ms/step
     - **Tier 3 ($D=11$, $n=8$, 1-cmt)**: 23.2–79.1 ms/step
     - **Tier 4 ($D=13$, $n=10$, 2-cmt)**: 0.235–1.311 s/step

3. **Line-Search Overhead vs Preconditioned Direct Steps**:
   - Natural Gradient and Fisher Scoring require fewer trial evaluations per step because their metric-guided directions are well-scaled along principal curvature axes, resulting in ~10–15% lower per-step wall-clock time than quasi-Newton methods (BFGS, L-BFGS, RBFGS), which evaluate additional back-tracking test points during Armijo line search.
   - Euclidean steepest descent is computationally fast per step (6.1 ms at $D=5$, 12.3 ms at $D=8$, 28.2 ms at $D=11$), but lacks curvature preconditioning.

4. **Structural State Complexity vs Parameter Dimension Scaling**:
   - In Tiers 1–3, the structural model remains a 1-compartment analytical kernel while parameter dimensions scale from $D=5 \to 8 \to 11$ and joint AD dimensions from $n=5 \to 7 \to 8$. Per-step ranges are 5.0–9.3 ms, 12.3–25.5 ms, and 23.2–79.1 ms.
   - Tier 4 adds intercompartmental clearance and volume ($Q_1, V_2$), moving to a $2 \times 2$ mammillary spectral kernel and $n=10$ exact joint derivatives. After issue #96's symmetric packing and buffer reuse, its range is 0.235–1.311 s/step. The remaining dominant work is exact higher-order contraction and packed indexing; storage grows as $O(n^4)$, not $O(D^4)$ because Omega coordinates are handled separately by the IFT closure (see `validation/profiling/README.md`).

5. **Parameter Recovery Across Dimensions**:
   - Mean relative parameter estimation error against ground truth across all identifiable parameters remained tightly bounded between 4.5% and 22.0% across all tiers within just 4 iterations.
   - Fisher Scoring successfully converged within tolerance on Tier 4 within 4 iterations.

6. **Measured Peak Rust Heap**:
   - Memory is collected in a separate allocator-instrumented pass, so its overhead does not affect timing evidence. Incremental peak live Rust heap across all seven optimizers was **0.26–0.54 MiB** at $D=5$, **0.46–0.67 MiB** at $D=8$, **0.45–0.92 MiB** at $D=11$, and **1.23–2.68 MiB** at $D=13$.
   - At $D=13$, the measurements were 1.72 MiB (Natural Gradient), 2.53 MiB (Fisher), 1.54 MiB (BFGS), 1.31 MiB (L-BFGS), 2.68 MiB (R-BFGS), 2.41 MiB (RTR), and 1.23 MiB (Euclidean). These are whole-fit heap peaks above the loaded-fixture baseline, not just optimizer state size.
   - The metric excludes thread stacks, native-library allocations, allocator bookkeeping, and process RSS. Raw byte counts are stored per optimizer/tier in `reports/optimizer_scaling_benchmark.json`.

## 5. Issue #152: RTR's matrix-free `HessianAction` row (`rtr-matrix-free`)

Added an 8th row, `rtr-matrix-free` (`OptimizerKind::Rtr` with `laplace_gradient_backend =
ImplicitAdjoint`), alongside the existing dense `rtr` row, to confirm the matrix-free joint
Hessian-vector operator wired into `fit_rtr` (issue #152, building on #153's
`HessianVectorScope::JointRtrOrder`) produces the same optimization trajectory as the dense
`HessianAction` at every tier here — all of which have `p_fixed` in `{3, 3, 3, 5}`, well under the
measured `p <= 9` crossover threshold (`validation/laplace_joint_hessian_vector_spike/README.md`'s
decision gate), so dense is expected to win on wall time and does:

| Tier | $D$ | `rtr` wall time | `rtr-matrix-free` wall time | slowdown | max abs `ΔNLL` diff across 4 iterations |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 34.1 ms | 209.5 ms | 6.1x | 0.0 (exact) |
| 2 | 8 | 61.5 ms | 754.1 ms | 12.3x | 2.9e-13 |
| 3 | 11 | 85.2 ms | 1,479.8 ms | 17.4x | 5.0e-14 |
| 4 | 13 | 889.2 ms | 14,388.1 ms | 16.2x | 4.0e-12 |

Every per-iteration `gradient_norm`/`objective`/`step` value in the raw report
(`reports/optimizer_scaling_benchmark.json`) agrees between the two rows to floating-point noise
(1e-9–1e-14 relative), not just the final `ΔNLL` shown above — confirming the wiring is exact, not
merely close. The slowdown itself is expected and has two compounding causes, both disclosed in
the implementation: (1) the crossover analysis's own header finding (matrix-free assembly is
asymptotically cheaper in `p` than the dense closure, but only pays off past `p ~ 12-16`, never at
these tiers' `p <= 5`), and (2) issue #152's own known, deliberate scope boundary — the
`ImplicitAdjoint` branch pays for two independent per-subject third-order-jet sweeps per outer
iterate (one for the gradient via the existing adjoint path, one for the Hessian-vector operator's
setup) where every other optimizer's `ImplicitAdjoint` path pays for only one, so this row's
slowdown is not a clean read of the operator's own crossover in isolation. **This does not change
this validation layer's checked-in defaults**: `RuntimePolicy::default()`'s
`laplace_gradient_backend` remains `FullImplicitClosure`, and `rtr` (not `rtr-matrix-free`) is
still the row exercised by every other check in this README. The `rtr-matrix-free` row was not run
through the separate `--features memory-benchmark` pass this round, so it has no peak-heap entry in
§4.6 above; a follow-up regenerating `just optimizer-scaling` in full would fill that in.
