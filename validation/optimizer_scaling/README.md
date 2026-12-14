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

<!-- hierarchy:start -->
| Tier | Structural Model | Population Fixed Effects ($p_\theta$) | Per-Subject $\eta_i$ Dimension ($q_\eta$) | $\dim(\Omega) = \frac{q_\eta(q_\eta+1)}{2}$ | Residual $\sigma$ Parameters ($r_\sigma$) | Per-Subject AD Dimension ($n=p_\theta+r_\sigma+q_\eta$) | Total Manifold Dimension ($D$) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Tier 1** | 1-compartment additive error | 3 | 1 | 1 | 1 | **5** | **5** |
| **Tier 2** | 1-compartment combined error | 3 | 2 | 3 | 2 | **7** | **8** |
| **Tier 3** | 1-compartment full IIV | 3 | 3 | 6 | 2 | **8** | **11** |
| **Tier 4** | 2-compartment mammillary | 5 | 3 | 6 | 2 | **10** | **13** |
<!-- hierarchy:end -->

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

<!-- observations:start -->
1. **Every optimizer reduces the objective on every tier ($\Delta\text{NLL} > 0$)**:
   - Across all 4 dimension tiers ($D = 5, 8, 11, 13$), all 9 population optimizer rows (`bfgs`, `euclidean`, `fisher`, `lbfgs`, `natural-gradient`, `rbfgs`, `rtr`, `rtr-conventional-trust-region`, `rtr-matrix-free`) reduce the objective within a budget of 4 iterations, without numerical divergence, NaN failures, or line-search collapse.
   - Initial likelihood improvements are largest in Tier 1 ($\Delta\text{NLL} = 149.8$ to $197.2$) and smaller across Tiers 2-4 ($11.7$ to $27.9$).

2. **Per-step time**:
   - Average step time is the wall clock of the whole fit over its iterations, so it contains the conditional-mode solves and the exact implicit-function-theorem gradient and Hessian evaluations across the cohort as well as the optimizer's own linear algebra. Where that time goes is attributed in `validation/execution/README.md` (section 3), not measured by this report.
   - Per-step ranges across the optimizer rows:
     - **Tier 1 ($D=5$, $n=5$, 1-compartment additive error)**: 2.4-12.0 ms/step
     - **Tier 2 ($D=8$, $n=7$, 1-compartment combined error)**: 2.7-8.8 ms/step
     - **Tier 3 ($D=11$, $n=8$, 1-compartment full IIV)**: 3.5-9.8 ms/step
     - **Tier 4 ($D=13$, $n=10$, 2-compartment mammillary)**: 10.0-24.9 ms/step

3. **Line-search overhead against preconditioned direct steps**:
   - The mean step time of natural gradient and Fisher scoring, as a fraction of the mean of the three quasi-Newton rows (BFGS, L-BFGS, RBFGS), is 3.04 at Tier 1, 1.24 at Tier 2, 1.41 at Tier 3, 1.05 at Tier 4 (below 1, the preconditioned rows are cheaper per step). The quasi-Newton rows evaluate extra back-tracking points in the Armijo line search.
   - Fastest per step: Tier 1 `lbfgs` (2.4 ms); Tier 2 `rtr-conventional-trust-region` (2.7 ms); Tier 3 `rtr-conventional-trust-region` (3.5 ms); Tier 4 `rtr-conventional-trust-region` (10.0 ms). Slowest: Tier 1 `natural-gradient` (12.0 ms); Tier 2 `rtr-matrix-free` (8.8 ms); Tier 3 `rtr-matrix-free` (9.8 ms); Tier 4 `rtr-matrix-free` (24.9 ms).
   - Euclidean steepest descent takes 6.3 ms at $D=5$, 4.4 ms at $D=8$, 4.7 ms at $D=11$, 11.8 ms at $D=13$, and lacks curvature preconditioning.

4. **Structural state complexity against parameter dimension**:
   - In Tiers 1-3, the structural model remains a 1-compartment analytical kernel while parameter dimensions scale from $D=5 \to 8 \to 11$. Per-step ranges are 2.4-12.0 ms, 2.7-8.8 ms, 3.5-9.8 ms.
   - Tier 4 adds intercompartmental clearance and volume ($Q_1, V_2$), moving to a $2 \times 2$ mammillary spectral kernel and $n=10$ exact joint derivatives; its range is 10.0-24.9 ms/step, against 2.4-12.0 ms/step across the 1-compartment tiers. The dominant work is exact higher-order contraction and packed indexing; storage grows as $O(n^4)$, not $O(D^4)$ because Omega coordinates are handled separately by the IFT closure (see `validation/profiling/README.md`).

5. **Parameter recovery across dimensions**:
   - Mean relative parameter estimation error against ground truth across all identifiable parameters is between 3.6% and 22.0% across all tiers within 4 iterations.
   - The budget is a snapshot, not a convergence study: no fit of the 36 meets its gradient and objective tolerances within 4 iterations, on any tier.

6. **Measured peak Rust heap**:
   - Memory is collected in a separate allocator-instrumented pass, so its overhead does not affect timing evidence. Incremental peak live Rust heap across all optimizer rows was **0.33-0.65 MiB** at $D=5$, **0.44-0.82 MiB** at $D=8$, **0.76-1.63 MiB** at $D=11$, **1.26-2.77 MiB** at $D=13$.
   - At $D=13$, the measurements were 1.81 MiB (natural-gradient), 1.26 MiB (fisher), 1.43 MiB (bfgs), 1.40 MiB (lbfgs), 1.42 MiB (rbfgs), 1.39 MiB (rtr), 2.77 MiB (rtr-matrix-free), 1.64 MiB (rtr-conventional-trust-region), 1.38 MiB (euclidean). These are whole-fit heap peaks above the loaded-fixture baseline, not just optimizer state size.
   - The metric excludes thread stacks, native-library allocations, allocator bookkeeping, and process RSS. Raw byte counts are stored per optimizer/tier in `reports/optimizer_scaling_benchmark.json`.
<!-- observations:end -->

## 5. Issue #152: RTR's matrix-free `HessianAction` row (`rtr-matrix-free`)

Added an 8th row, `rtr-matrix-free` (`OptimizerKind::Rtr` with `laplace_gradient_backend =
ImplicitAdjoint`), alongside the existing dense `rtr` row, to confirm the matrix-free joint
Hessian-vector operator wired into `fit_rtr` (issue #152, building on #153's
`HessianVectorScope::JointRtrOrder`) produces the same optimization trajectory as the dense
`HessianAction` at every tier here — all of which have `p_fixed` in `{3, 3, 3, 5}`, well under the
measured `p <= 9` crossover threshold (`validation/laplace_joint_hessian_vector_spike/README.md`'s
decision gate), so dense is expected to win on wall time and does:

<!-- matrix-free:start -->
| Tier | $D$ | `rtr` wall time | `rtr-matrix-free` wall time | slowdown | max abs objective difference across the iterations |
|---|---:|---:|---:|---:|---:|
| 1 | 5 | 10.4 ms | 16.2 ms | 1.55x | 7.1e-14 |
| 2 | 8 | 23.6 ms | 35.1 ms | 1.49x | 4.2e-13 |
| 3 | 11 | 16.2 ms | 39.4 ms | 2.43x | 2.2e-13 |
| 4 | 13 | 46.3 ms | 99.6 ms | 2.15x | 8.5e-12 |

Every per-iteration `gradient_norm`/`objective`/`step` value in the raw report (`reports/optimizer_scaling_benchmark.json`) agrees between the two rows to a relative 2e-12 at most (37 of 47 compared values differ at all), not just the final `ΔNLL` shown above.
<!-- matrix-free:end -->

The slowdown is expected: matrix-free assembly is asymptotically cheaper in `p` than the dense
closure but only pays off past `p ~ 12-16` (`validation/laplace_joint_hessian_vector_spike/README.md`),
never at these tiers' `p <= 5`. <!-- matrix-free-slowdown:start -->
The slowdown on these tiers is 1.49x to 2.43x.
<!-- matrix-free-slowdown:end --> **This does not change this validation layer's checked-in
defaults**: `RuntimePolicy::default()`'s `laplace_gradient_backend` remains `FullImplicitClosure`,
and `rtr` (not `rtr-matrix-free`) is still the row exercised by every other check in this README.
The `rtr-matrix-free` row has its own peak-heap entry in the last item of the observations above.

## 5b. Issue #413: `rtr`'s conventional trust-region step (`rtr-conventional-trust-region`)

The row is `OptimizerKind::Rtr` with `trust_region_step = conventional`
(`docs/conventional-trust-region.md`): Coleman and Li's interior step over a box of three chart
units either side of the tier's start on every coordinate, from the same dense Hessian as the
`rtr` row and under the same four-iteration budget; the option is off by default, so the `rtr` row
is the configuration it always was. The step changes, not the objective, so the two rows start from the same objective and
leave it along different paths:

<!-- conventional:start -->
| Tier | $D$ | `rtr` step | conventional step | ratio | `rtr` ΔNLL | conventional ΔNLL | `rtr` mean parameter error | conventional mean parameter error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 2.6 ms | 4.2 ms | 1.60x | 153.45 | 180.43 | 18.3% | 6.7% |
| 2 | 8 | 5.9 ms | 2.7 ms | 0.46x | 21.20 | 27.92 | 5.5% | 3.6% |
| 3 | 11 | 4.1 ms | 3.5 ms | 0.85x | 11.66 | 20.52 | 12.5% | 10.3% |
| 4 | 13 | 11.6 ms | 10.0 ms | 0.86x | 18.04 | 26.61 | 7.5% | 7.2% |

Per step, the conventional row takes 0.46x to 1.60x the dense `rtr` row's time on these tiers. Both rows stop at the same four-iteration budget, so ΔNLL is how far each got from the same start, not a converged comparison.
<!-- conventional:end -->

The conventional step solves a two-dimensional subproblem from the dense Hessian, where `rtr`
runs truncated conjugate gradients, so at these dimensions neither costs much beside the
objective's own evaluation. Its other measurements (the peak heap at the end of the observations
above, and the large-scale cohort's thread scaling and bitwise invariance in
`validation/parallel/`) are recorded with the other rows.

## 6. Segmented IOV: the cost by the number of segmentations (issue #293)

The dimension that grows for `SegmentedIovMixtureLaplace` is not the chart but the number of
segmentations each subject sums: every admissible cut set among the candidates, up to `Kmax`
cuts. On the 300-subject cohort of `validation/large_scale/README.md` section 4b, one exact closure
(value, gradient and Hessian) is timed at every thread for `Kmax` from 1 to 3. The candidates are
the doses, then every record. The count grows 61-fold, from 1200 to 73 500, and the time per segmentation rises
less than threefold, from 0.026 to 0.071 ms: a segmentation with more cuts has a wider latent
vector. The cost is otherwise linear in the number of segmentations, which is what the request's
`max_configurations` cap bounds.

<!-- segmented-iov-cost:start -->
| Candidates | Kmax | Segmentations | Closure (s) | Per segmentation (ms) |
|---|---:|---:|---:|---:|
| doses | 1 | 1200 | 0.03 | 0.024 |
| doses | 2 | 2100 | 0.08 | 0.036 |
| doses | 3 | 2400 | 0.11 | 0.046 |
| every record | 1 | 4200 | 0.11 | 0.026 |
| every record | 2 | 24000 | 1.02 | 0.043 |
| every record | 3 | 73500 | 4.80 | 0.065 |
<!-- segmented-iov-cost:end -->

## History

- 2026-09-13 (`ef3b2c18`, issue #152): the `rtr-matrix-free` row was added. Its first table read a
  slowdown of 6.1x, 12.3x, 17.4x and 16.2x at Tiers 1-4 (34.1 ms against 209.5 ms at Tier 1,
  889.2 ms against 14,388.1 ms at Tier 4), which the page attributed to two compounding causes: the
  crossover and the `ImplicitAdjoint` branch's two independent per-subject third-order-jet sweeps
  per outer iterate. It had no peak-heap entry until `47937abd` (issue #163).
- 2026-10-03 (`b5521b37`, issue #254): the third-order jet is shared between the adjoint gradient
  and the Hessian-vector operator, and the products are reused across the curvature check, tCG and
  predicted reduction (`8c115a27`); the report regenerated at `1773f843` (2026-10-05, issue #231)
  carries the current slowdown and per-step times. The page's earlier Tier 4 range was
  0.235-1.311 s/step (after issue #96); the reports at `47937abd` and `bbe3bc28` read 149-505
  ms/step there.
- 2026-09-14 and earlier: the page's earlier observations (Tier 1 5.0-9.3 ms, Tier 2 12.3-25.5 ms,
  Tier 3 23.2-79.1 ms per step; "natural gradient and Fisher scoring take about 10-15% less time per
  step than the quasi-Newton rows"; "Fisher scoring converged on Tier 4 within 4 iterations";
  Euclidean 6.1, 12.3 and 28.2 ms at D = 5, 8 and 11; peak heap 0.26-0.54 MiB at D = 5 and
  1.23-2.68 MiB at D = 13) were written against reports since regenerated; superseded by the
  observations above.
