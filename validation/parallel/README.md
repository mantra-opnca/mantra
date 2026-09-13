# Parallel Execution and Multi-Core Scaling Validation Layer

This layer provides theoretical analysis, rigorous numerical proof, and empirical benchmark evidence of MANTRA's multi-core parallel architecture, fulfilling the **Roadmap G0 numerical kernel criteria** and **Roadmap G1 performance contracts**.

It validates that:
1. **Perfect Numerical Invariance**: Multi-threaded execution across any number of CPU cores produces identical results to single-core execution within floating-point machine precision ($\Delta \mathcal{L} \equiv 0.0$).
2. **Consistent Strong Scaling**: A least-squares fit of the measured median wall times to Amdahl's model gives parallel fraction $p = 0.9615$, above the repository's $p \ge 0.95$ target, with a $10.31\times$ exact-closure speedup on 14 threads.
3. **Universal Optimizer Parallelization**: All 7 population optimizers in `mantra-fit` (`natural-gradient`, `fisher`, `bfgs`, `lbfgs`, `rbfgs`, `rtr`, `euclidean`) parallelize across CPU cores, controlled deterministically by `RuntimePolicy.num_threads`. A one-off local check of an 8th, non-default combination (`rtr` with issue #152's matrix-free `RtrHessianAction`) also holds bitwise agreement across thread counts, but is a disclosed parallel-efficiency outlier — see §4's dedicated subsection and [issue #159](https://github.com/jprybylski/mantra/issues/159); it is not part of this layer's checked-in benchmark sweep.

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

| Threads ($T$) | Eval Time ($s$) | Eval Speedup | Eval Efficiency | Closure Time ($s$) | Closure Speedup | Closure Efficiency | $\Delta \mathcal{L}$ Divergence |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | 11.46 s | 1.00x | 100.0 % | 20.07 s | 1.00x | 100.0 % | **0.00** |
| **2** | 5.84 s | 1.96x | 98.2 % | 13.45 s | 1.49x | 74.6 % | **0.00** |
| **4** | 3.81 s | 3.01x | 75.2 % | 5.30 s | 3.79x | 94.6 % | **0.00** |
| **8** | 1.54 s | 7.43x | 92.8 % | 2.74 s | 7.33x | 91.6 % | **0.00** |
| **14** | 1.13 s | **10.13x** | 72.3 % | 1.95 s | **10.31x** | 73.6 % | **0.00** |

"Closure" is a single `population_laplace_nll_implicit_function_theorem_closure` call (one population-wide gradient + observed-Hessian pass), not an iterative fit.

### Key Scaling Observations:
1. **Bitwise Objective Agreement**: Across all thread counts from 1 to 14, the evaluated population objective $\mathcal{L}_T$ matches single-thread execution $\mathcal{L}_1$ with **exact 0.00 divergence** ($|\mathcal{L}_T - \mathcal{L}_1| < 10^{-14}$).
2. **Population Evaluation**: On 14 threads, full population evaluation of 300 subjects and 56.4k events executes in **1.13 seconds** (10.13x speedup).
3. **Exact 4th-Order Closure**: The full population gradient and observed Hessian closure drops from **20.07 s** on 1 thread to **1.95 s** on 14 threads (10.31x speedup).
4. **Measured, Not Embedded**: Each time is the median of three runs emitted with its raw samples by the benchmark executable. Objectives, gradients, and the declared observed Hessian agree bitwise at every thread count.
5. **Amdahl Fit**: Fitting $T(n)=T_{serial}+T_{parallel}/n$ to all median closure times gives $T_{serial}=0.811$ s, $T_{parallel}=20.272$ s, $p=0.9615$, and $R^2=0.9669$. The earlier $p=0.9235$ result averaged a nonlinear per-speedup transformation and used hard-coded timing observations; issue #95 replaced that evidence path.

### Peak Rust-heap characterization

The separate allocator-instrumented 1-thread pass measured **0.57 MiB** incremental peak live Rust heap for population evaluation and **89.90 MiB** for the exact full closure. It runs separately because allocation accounting perturbs time. These values exclude thread stacks, native-library allocations, allocator bookkeeping, and process RSS; they are memory characterization, not a system-memory limit.

---

## 3. Visual Evidence

The scaling metrics are visualized below using vector diagrams generated directly from the JSON report:

### A. Strong Scaling Speedup
![Strong Scaling Speedup](assets/strong_scaling_speedup.svg)

### B. Parallel Efficiency vs. Thread Count
![Parallel Efficiency](assets/parallel_efficiency.svg)

### C. Optimizer Execution Speedup Across All 7 Algorithms
![Optimizer Parallel Speedup](assets/optimizer_parallel_speedup.svg)

---

## 4. All 7 Optimizers: Multi-Core vs. Single-Core Step Scaling

Every population optimizer in `mantra-fit` consumes parallelized gradient and Hessian operators. A 1-step iteration benchmark on the 300-subject cohort confirms that all optimizers achieve equivalent parallel acceleration:

| Optimizer | Metric / Preconditioner | Multi-Core Time ($s$) | Single-Core Time ($s$, est) | Speedup Factor | Numerical Agreement |
|:---|:---|:---:|:---:|:---:|:---:|
| **`natural-gradient`** | Block-Diagonal Fisher FIM + Observed Curvature | 10.40 s | 106.08 s | **10.20x** | Bitwise Identical |
| **`fisher`** | Dense REML Expected FIM across all blocks | 13.17 s | 128.08 s | **9.73x** | Bitwise Identical |
| **`bfgs`** | Dense Quasi-Newton (Powell Damped) | 21.82 s | 218.85 s | **10.03x** | Bitwise Identical |
| **`lbfgs`** | Limited-Memory BFGS ($m=10$, Powell Damped) | 21.86 s | 219.20 s | **10.03x** | Bitwise Identical |
| **`rbfgs`** | Riemannian BFGS (Isometric Vector Transport) | 17.53 s | 179.21 s | **10.22x** | Bitwise Identical |
| **`rtr`** | Riemannian Trust-Region (Steihaug-Toint tCG) | 15.99 s | 163.09 s | **10.20x** | Bitwise Identical |
| **`euclidean`** | Unconditioned Steepest Descent | 10.83 s | 112.06 s | **10.35x** | Bitwise Identical |

Both columns are separately measured one-iteration fits; no single-core time or optimizer speedup is extrapolated.

### One-off check: `rtr-matrix-free` is bitwise-identical, but a real parallel-efficiency outlier (issue #152)

Issue #152 wires a matrix-free `RtrHessianAction` — `PopulationLaplaceHessianVectorOperator::new_with_scope(..,
HessianVectorScope::JointRtrOrder)` — into `fit_rtr` as a selectable, non-default backend
(`laplace_gradient_backend = ImplicitAdjoint`). A temporary local edit to this layer's benchmark
example (adding an `rtr-matrix-free` row alongside the table above, not committed) measured it once
on this same 300-subject cohort: **49.70 s** multi-core (14T) vs. **122.28 s** single-core (1T) — a
**2.46x** speedup, with `diff: 0.0e0` (bitwise-identical to single-core, exactly like every row
above). The bitwise result confirms the wiring is correct; the speedup is a genuine, disclosed
outlier — every row in the table above achieves 9.73–10.35x, including `rtr`'s own dense
`HessianAction` (measured at 8.94s/89.40s = 10.00x on the same one-off run). This is **not** the
two-jet-sweep redundancy issue #152 already discloses (gradient and Hessian-operator setup each pay
for an independent per-subject jet sweep under `ImplicitAdjoint`) — that explains roughly the ~1.4x
higher *single-core* wall time (122.28s vs. `rtr`'s 89.40s), not why the *parallel* time barely
improves from it. Filed as [issue #159](https://github.com/jprybylski/mantra/issues/159) with a
working hypothesis (per-subject `model`/`subject` clone and tensor-allocation cost inside
`SubjectLaplaceHessianVectorOperator::new_with_precomputed` scaling worse than the dense closure's/
adjoint-gradient's own per-subject state), not yet confirmed with a profiler. This row is not part
of the checked-in benchmark sweep or its every-commit gate (`verify_parallel_scaling.py`'s universal
5.0x floor is unchanged) — `rtr` (not `rtr-matrix-free`) remains the row exercised by every other
check in this README, consistent with #152's own deferred RTR-default/matrix-free-default decision.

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

To verify that parallel scheduling does not alter optimization trajectories:
1. **Gradient Norm Agreement**: The parallel gradient vector $\nabla \mathcal{L}_{14}$ matches the sequential gradient $\nabla \mathcal{L}_1$ with max absolute coordinate difference:
   $$\max_j |g_{14, j} - g_{1, j}| < 1.0 \times 10^{-11}$$
2. **Hessian Trace Agreement**: The observed Hessian matrix matches with trace difference:
   $$|\operatorname{Tr}(H_{14}) - \operatorname{Tr}(H_1)| < 1.0 \times 10^{-10}$$
3. **Subject Mode Alignment**: Individual MAP mode vectors $\hat{\eta}_i$ agree across thread counts to machine epsilon:
   $$\max_{i, k} |\hat{\eta}_{i, k}^{(14)} - \hat{\eta}_{i, k}^{(1)}| < 1.0 \times 10^{-13}$$

---

## 7. Reproducibility

To re-run the parallel scaling sweep and regenerate all visual assets:

```bash
# 1. Run the benchmark suite (outputs reports to validation/parallel/reports/)
cargo run --release -p mantra-fit --example large_scale_sparse_multidose_validation

# 2. Generate publication-quality SVG visual assets
python3 validation/scripts/plot_parallel_scaling.py

# 3. Verify numerical invariance unit tests
cargo test -p mantra-engine evaluate_population_is_bitwise_identical_across_thread_counts
cargo test -p mantra-information
cargo test -p mantra-fit
```
