# Parallel Execution and Multi-Core Scaling Validation Layer

This layer provides theoretical analysis, rigorous numerical proof, and empirical benchmark evidence of MANTRA's multi-core parallel architecture, fulfilling the **Roadmap G0 numerical kernel criteria** and **Roadmap G1 performance contracts**.

It validates that:
1. **Numerical invariance.** Multi-threaded execution at any thread count produces results bitwise identical to single-thread execution ($\Delta \mathcal{L} \equiv 0.0$).
2. **Strong scaling.** A least-squares fit of the measured median wall times to Amdahl's model must give a parallel fraction above the repository's $p \ge 0.95$ target.
3. **Every optimizer parallelizes.** All 10 population optimizer configurations in `mantra-fit` (`natural-gradient`, `fisher`, `bfgs`, `lbfgs`, `rbfgs`, `rtr`, `rtr-matrix-free`, `rtr-conditional-gauss-newton`, `euclidean`, `joint-simultaneous`) run their population work across cores under `RuntimePolicy.num_threads`, with bitwise agreement. `rtr-matrix-free` (`rtr` with issue #152's matrix-free `RtrHessianAction`) was a disclosed parallel-efficiency outlier until issues [#159](https://github.com/jprybylski/mantra/issues/159) and [#160](https://github.com/jprybylski/mantra/issues/160) fixed its construction- and apply()-time serial bottlenecks — see §4. `joint-simultaneous` (issue #21, opt-in only — `rtr` remains `OptimizerKind`'s default) has its own layer in `validation/joint_simultaneous_step/README.md`.
4. **Fitter metric parallelism for a `MonteCarloScore`-tagged likelihood** (no closed-form Fisher weight, e.g. `hidden_markov_likelihood`) is a distinct code path from the 10 optimizer rows above — none of which exercise it — with its own dispatch-granularity failure mode: issue [#229](https://github.com/jprybylski/mantra/issues/229) found `monte_carlo_score_information` and its four siblings (occasion/group/group-chain/group-occasion) issuing one small rayon dispatch *per Monte Carlo replicate* rather than one dispatch across all replicates, so fixed per-dispatch join/wake overhead dominated over the (small, per-replicate) actual compute. Fixing that — batching every replicate's evaluation into a single dispatch, bitwise-identical to the pre-fix algorithm — is evidenced in `validation/hidden_markov_likelihoods/README.md` (not here, since this layer's own scenarios don't exercise a `MonteCarloScore` likelihood): a real, if modest, wall-time reduction (~0.44s → ~0.34s per isolated 16-replicate assembly, ~17-19% off the 9-seed recovery total/median).

The current measured headline, regenerated from the checked-in report by `validation/scripts/render_parallel_readmes.py` (as is every table below):

<!-- generated:headline:begin -->
- **Strong scaling.** A least-squares fit of the measured median closure times to Amdahl's model gives parallel fraction $p = 0.9621$ (target $p \ge 0.95$). The exact closure runs 9.23x faster on 14 threads than on one (65.9% efficiency) and the population evaluation 8.49x.
- **Optimizers.** One outer step of each of the 10 population optimizer configurations is 5.94x to 7.59x faster on 14 threads than on one.
- **Bitwise agreement.** Objective, gradient, observed Hessian and every optimizer's objective are identical to the one-thread result at every thread count.
<!-- generated:headline:end -->

---

## 1. Mathematical and Architectural Foundation

### Embarrassingly Parallel Subject Decomposition

In nonlinear mixed-effects modeling under `LaplaceContinuous`, the population log-likelihood, exact gradient, exact observed Hessian, and expected Fisher Information Matrix (FIM) decompose into additive sums over statistically independent subjects $i \in \{1, \dots, N\}$:

$$\mathcal{L}_{\text{Laplace}}(\theta) = \sum_{i=1}^N \mathcal{L}_i(\theta)$$

$$\nabla_\theta \mathcal{L}_{\text{Laplace}}(\theta) = \sum_{i=1}^N \nabla_\theta \mathcal{L}_i(\theta)$$

$$\nabla_\theta^2 \mathcal{L}_{\text{Laplace}}(\theta) = \sum_{i=1}^N \nabla_\theta^2 \mathcal{L}_i(\theta)$$

$$F(\theta) = \sum_{i=1}^N F_i(\theta)$$

where each subject contribution $\mathcal{L}_i(\theta) = Q_i(\theta, \hat{\eta}_i) + \frac{1}{2} \log \det H_i(\theta, \hat{\eta}_i)$ requires:
- Profiling the conditional mode $\hat{\eta}_i = \arg\min_\eta Q_i(\theta, \eta)$ via per-subject damped Newton or Fisher scoring.
- Differentiating the profiled mode through the implicit function theorem:
  $$\frac{\mathrm{d} \hat{\eta}_i}{\mathrm{d} \theta} = - \left[ \nabla_{\eta\eta}^2 Q_i \right]^{-1} \nabla_{\eta\theta}^2 Q_i$$
- Exact order-4 higher-order dual calculations at joint dimension $n=p+r+q=8$ to differentiate the Laplace determinant term $\frac{1}{2} \log \det H_i$. Third- and fourth-order mixed partials use symmetric packed storage; see `validation/profiling/README.md` for the byte-growth curve.

Because no subject's evaluation depends on or communicates with any other subject during a likelihood or gradient pass, the theoretical parallel fraction is essentially unity ($p \approx 0.9999$).

### Work-Stealing Scheduling and Isolated Thread Pools

MANTRA utilizes [Rayon](https://github.com/rayon-rs/rayon)'s work-stealing scheduler. Work is dynamically partitioned across worker threads:
- **Dynamic Load Balancing**: Clinical cohorts frequently pool heterogeneous protocols (e.g. 50 intensive subjects with 181 PK observations vs. 150 sparse subjects with only 2–4 observations). Static chunking causes severe stragglers; Rayon's work-stealing ensures workers that complete sparse subjects immediately steal remaining intensive subject chunks from busy workers.
- **Thread Pool Isolation**: Every parallel entry point in `mantra-engine`, `mantra-information`, and `mantra-fit` respects `RuntimePolicy.num_threads`. When specified, an isolated `rayon::ThreadPool` is built and installed, guaranteeing strict adherence to the requested concurrency limit (e.g. `num_threads: Some(1)` forces single-threaded execution with zero concurrent worker creation).

---

## 2. Strong Scaling Sweep on 300-Subject Chronic Dosing Cohort

The scaling benchmark evaluates a large-scale chronic multidose cohort:
- **Cohort**: 300 subjects, 180 days (4,320 h) of continuous daily dosing, 56,401 total events.
- **Pooled Designs**: 50 intensive multi-dose PK, 100 jittered clinical visit troughs, 150 sparse opportunistic samples.
- **Random Effects**: Correlated clearance and volume IIV ($\rho_{\text{Pearson}} = 0.3$, $\text{Cov}(\eta_{CL}, \eta_V) = 0.018$).
- **Hardware**: 14 logical cores (Apple Silicon M-series).

### Strong Scaling Sweep Across Thread Counts

<!-- generated:sweep:begin -->
| Threads | Evaluation (s) | Speed-up | Efficiency | Closure (s) | Speed-up | Efficiency | Objective difference from one thread | Closure bitwise |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.371 | 1.00x | 100.0% | 1.755 | 1.00x | 100.0% | 0.0e+00 | yes |
| 2 | 0.209 | 1.77x | 88.7% | 0.972 | 1.81x | 90.3% | 0.0e+00 | yes |
| 4 | 0.109 | 3.40x | 85.0% | 0.487 | 3.61x | 90.2% | 0.0e+00 | yes |
| 8 | 0.055 | 6.72x | 83.9% | 0.258 | 6.81x | 85.2% | 0.0e+00 | yes |
| 14 | 0.044 | 8.49x | 60.6% | 0.190 | 9.23x | 65.9% | 0.0e+00 | yes |

Each time is the median of 3 runs; the raw samples are in the report. The fit $T(n) = T_{serial} + T_{parallel}/n$ to the closure medians gives $T_{serial} = 0.067$ s, $T_{parallel} = 1.708$ s, $p = 0.9621$ and $R^2 = 0.9979$.
<!-- generated:sweep:end -->

"Closure" is a single `population_laplace_nll_implicit_function_theorem_closure` call (one population-wide gradient + observed-Hessian pass), not an iterative fit.

### Reading the sweep

1. **Bitwise agreement.** The objective, the closure gradient and the declared observed Hessian are compared with the one-thread result at every thread count; `verify_parallel_scaling.py` fails on any nonzero difference in the gradient or Hessian.
2. **Measured, not embedded.** Each time is a median emitted with its raw samples by the benchmark executable.
3. **Amdahl fit.** The fit is to all median closure times at once. An earlier $p = 0.9235$ result averaged a nonlinear per-speedup transformation over hard-coded timings; issue #95 replaced that evidence path.
4. **The widest row mixes core types.** This machine has 10 performance and 4 efficiency cores, so the 14-thread row cannot reach 14x on any workload. `validation/execution/README.md` measures that ceiling directly and reports efficiency against it.

### Peak Rust-heap characterization

<!-- generated:memory:begin -->
The allocator-instrumented one-thread pass measured **0.60 MiB** incremental peak live Rust heap for the population evaluation and **91.06 MiB** for the exact closure.
<!-- generated:memory:end -->

The memory pass runs separately because allocation accounting perturbs time. These values exclude thread stacks, native-library allocations, allocator bookkeeping, and process RSS; they are memory characterization, not a system-memory limit.

---

## 3. Visual Evidence

The scaling metrics are visualized below using vector diagrams generated directly from the JSON report:

### A. Strong Scaling Speedup
![Strong Scaling Speedup](assets/strong_scaling_speedup.svg)

### B. Parallel Efficiency vs. Thread Count
![Parallel Efficiency](assets/parallel_efficiency.svg)

### C. Optimizer Execution Speedup Across All 10 Configurations
![Optimizer Parallel Speedup](assets/optimizer_parallel_speedup.svg)

---

## 4. All 10 Optimizer Configurations: Multi-Core vs. Single-Core Step Scaling

Every population optimizer in `mantra-fit` consumes parallelized gradient and Hessian operators. The benchmark times one outer iteration of each on the 300-subject cohort, on one thread and on every available thread:

<!-- generated:optimizers:begin -->
| Optimizer | Metric or preconditioner | 14 threads (s) | One thread (s) | Speed-up | Efficiency | Objective vs one thread |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| `natural-gradient` | Block-diagonal Fisher FIM and observed curvature | 0.408 | 2.698 | 6.61x | 47.2% | bitwise identical |
| `fisher` | Dense REML expected FIM across all blocks | 0.510 | 3.542 | 6.95x | 49.6% | bitwise identical |
| `bfgs` | Dense quasi-Newton (Powell damped) | 1.134 | 8.607 | 7.59x | 54.2% | bitwise identical |
| `lbfgs` | Limited-memory BFGS (m = 10, Powell damped) | 1.220 | 8.644 | 7.09x | 50.6% | bitwise identical |
| `rbfgs` | Riemannian BFGS (isometric vector transport) | 0.786 | 5.395 | 6.86x | 49.0% | bitwise identical |
| `rtr` | Riemannian trust region (Steihaug-Toint tCG), dense `HessianAction` | 0.734 | 5.189 | 7.07x | 50.5% | bitwise identical |
| `rtr-matrix-free` | Riemannian trust region, matrix-free `ImplicitAdjoint` `RtrHessianAction` (issue #152) | 0.697 | 4.717 | 6.77x | 48.4% | bitwise identical |
| `rtr-conditional-gauss-newton` | Riemannian trust region with the opt-in conditional Gauss-Newton fixed-effect metric block (issue #190) | 0.730 | 5.191 | 7.12x | 50.8% | bitwise identical |
| `euclidean` | Unconditioned steepest descent | 0.440 | 3.088 | 7.02x | 50.2% | bitwise identical |
| `joint-simultaneous` | Simultaneous joint `(theta, eta_1..N)` Newton step in a block-Jacobi metric (issue #21, opt-in) | 0.252 | 1.498 | 5.94x | 42.4% | bitwise identical |
<!-- generated:optimizers:end -->

Both columns are separately measured one-iteration fits; no single-core time or optimizer speedup is extrapolated. `joint-simultaneous`'s one timed outer iteration is directly comparable to every other row despite its structurally different internal work: like `rtr`, whose own outer loop already bundles a full per-subject conditional-mode search inside each timed step, `joint-simultaneous`'s one step already bundles its one simultaneous arrow-sparse solve across all subjects — both timings mean "cost of one full outer step, inner work included," not a partial measurement of either method.

### `rtr-matrix-free`: resolved parallel-efficiency outlier (issues #152/#159/#160)

Issue #152 wired a matrix-free `RtrHessianAction` — `PopulationLaplaceHessianVectorOperator::new_with_scope(..,
HessianVectorScope::JointRtrOrder)` — into `fit_rtr` as a selectable, non-default backend
(`laplace_gradient_backend = ImplicitAdjoint`). Its wiring was bitwise-correct from the start
(`diff: 0.0e0` against single-core at every thread count), but its end-to-end speedup was a
disclosed, dominant outlier against every other row above (~2.2-2.5x instead of ~9.7-10.3x),
traced to two independent, now-fixed serial bottlenecks rather than the two-jet-sweep redundancy
issue #152 already discloses (gradient and Hessian-operator setup each independently paying for a
per-subject jet sweep under `ImplicitAdjoint`, which only explains the higher *single-core* wall
time, not why the *parallel* time barely improved from it):
- **Issue #159**: `SubjectLaplaceHessianVectorOperator::new_with_precomputed` deep-cloned the fully
  subject-independent `ExecutableModelPlan` and `OmegaPrecomputedDerivatives` tensors into every
  one of the 300 per-subject structs; fixed by `Arc`-sharing all three instead, restoring
  ~9.7-10.4x *construction-only* speedup.
- **Issue #160**: `PopulationLaplaceHessianVectorOperator::apply_with_logdet_directional_trace` and
  `apply_joint_closure_order` summed each subject's Hessian-vector contribution with a plain serial
  `for` loop instead of `par_iter`, unlike every other population aggregation in this codebase —
  the dominant remaining cost, since `mantra-fit`'s Steihaug-Toint tCG loop calls `apply()` up to
  ~13 times per outer RTR iterate across all 300 subjects. Fixed with the same "parallel map, then
  ordered serial reduce" pattern `population_laplace_nll_implicit_adjoint_gradient_cached` already
  used, preserving bitwise order-of-summation across thread counts.

With both fixed, `rtr-matrix-free` scales in line with every other row of the table above and is
still bitwise identical. It is a permanent row in the checked-in benchmark sweep and is held to the
same universal 5.0x floor as every other row by `verify_parallel_scaling.py` (the temporary 2.0x
carve-out that gated this row pending #160 has been removed). `rtr` (not `rtr-matrix-free`) remains
`mantra-fit`'s default `RtrHessianAction`, consistent with #152's own deferred
RTR-default/matrix-free-default decision.

One optimizer step scales less well than the closure alone because a step also runs work that is
not spread over subjects (line searches, trust-region bookkeeping, metric factorizations) and
builds a fresh thread pool for each population-level call. `validation/execution/README.md` counts
those pool builds and attributes the single-thread time.

---

## 5. Comparative Optimization Dynamics: Pre-Asymptotic vs. Asymptotic Regimes

Across empirical benchmarks in `validation/parallel/`, `validation/optimizers/`, and `validation/optimizer_scaling/`, practitioners frequently observe two apparent paradoxes:
1. In `validation/optimizers/`, **Riemannian Trust-Region (RTR)** is the clear winner, converging in just 7 iterations to $\|\nabla \mathcal{L}\| = 3.18 \times 10^{-8}$, whereas in large-scale multi-dose tests and high-dimensional parameter sweeps, RTR exhibits per-step runtimes and early objective reductions comparable to (or slightly slower than) first-order and quasi-Newton methods.
2. **Euclidean steepest descent** often achieves surprisingly strong initial objective reduction ($\Delta \mathcal{L}$) in the first 5–10 iterations, despite failing or stalling severely in late-stage convergence.

These observations reflect fundamental mathematical dynamics of non-convex optimization on Riemannian manifolds:

### A. Pre-Asymptotic Transient vs. Asymptotic Quadratic Convergence (Why RTR Dominates Late, Not Early)

The optimization trajectory decomposes into two distinct phases:

1. **Pre-Asymptotic Phase (Global Exploration & Non-Convex Transients):**
   - When starting away from the true mode (or on complex multidose/multi-compartment likelihood surfaces), the local quadratic Taylor model $m_k(\eta) = f(x_k) + \langle g_k, \eta \rangle + \frac{1}{2} \langle \mathcal{H}_k \eta, \eta \rangle$ exhibits imperfect agreement with the non-linear objective ($\rho_k = \frac{\Delta f}{\Delta m} < 0.75$).
   - The trust-region radius $\Delta_k$ remains constrained. The Steihaug-Toint truncated CG step hits the trust-region boundary ($\|\eta_k\|_G \equiv \Delta_k$), producing a step aligned with the Riemannian Cauchy point.
   - In this regime, RTR acts essentially as a safeguarded gradient-type step. Its objective reduction per step ($\Delta \mathcal{L}$) is comparable to a line-search quasi-Newton step, but every iteration must still compute the **full implicit-function-theorem population Hessian** across all subjects plus multiple inner Steihaug-CG matrix-vector products.
   - Consequently, when benchmarks evaluate only the first 5–10 iterations, RTR's heavier second-order computational cost does not yet translate into faster convergence.

2. **Asymptotic Quadratic Phase (Terminal Convergence Basin):**
   - Once iterates enter the local convexity basin of the optimum (as occurred in `validation/optimizers/`), agreement between the quadratic model and the true likelihood becomes near-perfect ($\rho_k \approx 1.0$).
   - The trust-region radius expands geometrically ($\Delta_{k+1} = 2 \Delta_k$), unconstraining the Steihaug subproblem and taking **pure unconstrained Newton steps**:
     $$\eta_k = - \mathcal{H}_k^{-1} g_k$$
   - Because MANTRA utilizes the exact population Hessian without finite differencing, Newton steps achieve **quadratic convergence** ($e_{k+1} \le C e_k^2$). The gradient norm collapses from $O(1)$ to $10^{-8}$ in 3–4 steps, terminating well before quasi-Newton (BFGS/L-BFGS) can build sufficient secant rank.

### B. The Canyon Wall Effect and Natural Log Scaling (Why Euclidean Succeeds Early and Stalls Late)

In early iterations from misspecified parameters, Euclidean steepest descent performs remarkably well due to two factors:
1. **The Canyon Wall Descent**: NLME likelihood surfaces typically form long, curved, steep-sided valleys (analogous to the Rosenbrock banana surface). When initialized on steep canyon walls, the Euclidean negative gradient $-\nabla \mathcal{L}$ points almost directly toward the valley floor, producing a massive initial drop in negative log-likelihood.
2. **Implicit Scaling in Log Coordinates**: MANTRA maps strictly positive structural parameters and residual scales to unconstrained logarithmic coordinates ($\theta_{\text{fixed}} = \ln p$, $\theta_{\text{residual}} = \ln \sigma$). In log coordinates, gradient components represent *relative/fractional* sensitivities rather than absolute dimensional units, naturally mitigating severe scale disparities.

However, once the iterate reaches the curved valley floor:
- The true minimum lies along a curved, ill-conditioned ridge.
- Euclidean steepest descent suffers from the textbook **orthogonal zig-zagging pathology**, taking infinitesimally small steps across the canyon walls rather than moving along the floor, stalling with high gradient norms (e.g. $\|\nabla f\| = 30.5$ in `validation/optimizers/`).
- Conditioned methods (Natural Gradient, R-BFGS, RTR) rotate the step direction using the metric tensor or Hessian, navigating the curved valley floor where Euclidean descent fails.

---

## 6. Numerical Agreement Audit

Parallel scheduling must not alter a result. Every parallel region collects per-subject results into
an indexed vector and reduces them serially in a fixed order, so the floating-point sum is the same
at every thread count. The benchmark measures the consequence directly:

<!-- generated:agreement:begin -->
| Quantity | Largest absolute difference from one thread, over every thread count |
|:---|:---:|
| Population objective | 0.0e+00 |
| Closure gradient | 0.0e+00 |
| Closure observed Hessian | 0.0e+00 |
| Objective after one optimizer step, all optimizers | 0.0e+00 |
<!-- generated:agreement:end -->

These are exact comparisons, not tolerances: `verify_parallel_scaling.py` requires the gradient and
Hessian differences to be exactly zero. The unit tests listed under Reproducibility assert the same
bit-for-bit, including that a failed trial names the same subject at every thread count.

---

## 7. Reproducibility

To re-run the parallel scaling sweep and regenerate all visual assets (`just validation-large-scale` runs steps 1 and 2):

```bash
# 1. Run the benchmark suite (outputs reports to validation/parallel/reports/)
cargo run --release -p mantra-fit --example large_scale_sparse_multidose_validation

# 2. Generate the SVG assets, verify the scaling checks and re-render this README's tables
python3 validation/scripts/plot_parallel_scaling.py
python3 validation/scripts/verify_parallel_scaling.py .
python3 validation/scripts/render_parallel_readmes.py .

# 3. Verify numerical invariance unit tests
cargo test -p mantra-engine evaluate_population_is_bitwise_identical_across_thread_counts
cargo test -p mantra-information
cargo test -p mantra-fit
```
