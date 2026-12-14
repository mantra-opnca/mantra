# Parallel Execution and Multi-Core Scaling Validation Layer

This layer provides theoretical analysis, rigorous numerical proof, and empirical benchmark evidence of MANTRA's multi-core parallel architecture, fulfilling the **Roadmap G0 numerical kernel criteria** and **Roadmap G1 performance contracts**.

It validates that:
1. **Numerical invariance.** Multi-threaded execution at any thread count produces results bitwise identical to single-thread execution ($\Delta \mathcal{L} \equiv 0.0$).
2. **Strong scaling.** A least-squares fit of the measured median wall times to Amdahl's model must give a serial time under a fixed bound in seconds; the parallel fraction is reported beside it (see "Reading the sweep" for why the criterion is seconds and not a fraction).
3. **Every optimizer parallelizes.** All 12 population optimizer configurations in `mantra-fit` (`natural-gradient`, `fisher`, `bfgs`, `lbfgs`, `rbfgs`, `rtr`, `rtr-matrix-free`, `rtr-conditional-gauss-newton`, `euclidean`, `joint-simultaneous`, `joint-simultaneous-non-centered`, and `rtr-saddle-audit`, issue #286's saddle audit of the whole cohort) run their population work across cores under `RuntimePolicy.num_threads`, with bitwise agreement. `rtr-matrix-free` (`rtr` with issue #152's matrix-free `RtrHessianAction`) was a disclosed parallel-efficiency outlier until issues [#159](https://github.com/jprybylski/mantra/issues/159) and [#160](https://github.com/jprybylski/mantra/issues/160) fixed its construction- and apply()-time serial bottlenecks — see §4. `joint-simultaneous` (issue #21, opt-in only — `rtr` remains `OptimizerKind`'s default) has its own layer in `validation/joint_simultaneous_step/README.md`.
4. **Fitter metric parallelism for a `MonteCarloScore`-tagged likelihood** (no closed-form Fisher weight, e.g. `hidden_markov_likelihood`) is a distinct code path from the 12 optimizer rows above — none of which exercise it — with its own dispatch-granularity failure mode: issue [#229](https://github.com/jprybylski/mantra/issues/229) found `monte_carlo_score_information` and its four siblings (occasion/group/group-chain/group-occasion) issuing one small rayon dispatch *per Monte Carlo replicate* rather than one dispatch across all replicates, so fixed per-dispatch join/wake overhead dominated over the (small, per-replicate) actual compute. Fixing that — batching every replicate's evaluation into a single dispatch, bitwise-identical to the pre-fix algorithm — is evidenced in [`validation/hidden_markov_likelihoods/README.md`](../hidden_markov_likelihoods/README.md) (not here, since this layer's own scenarios don't exercise a `MonteCarloScore` likelihood), with its measured wall-time reduction.

The current measured headline, regenerated from the checked-in report by `validation/scripts/render_parallel_readmes.py` (as is every table below):

<!-- generated:headline:begin -->
- **Strong scaling.** A least-squares fit of the measured median closure times to Amdahl's model gives a serial time of 0.026 s (bound 0.089 s) and a parallel fraction $p = 0.9525$ (reported, not gated). The exact closure runs 8.49x faster on 14 threads than on one (60.7% efficiency) and the population evaluation 7.17x.
- **Optimizers.** One outer step of each of the 24 population optimizer configurations is 3.70x to 8.98x faster on 14 threads than on one, and the serial time those two timings imply is within its bound in every row.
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
<!-- generated:cohort:begin -->
- **Cohort**: 300 subjects, 180 days (4,320 h) of daily dosing (181 QD doses per subject), 56,401 total events.
- **Pooled Designs**: 50 Study 1 (intensive PK day 1 and 90 + monthly troughs), 100 Study 2 (jittered clinical visit troughs), 150 Study 3 (sparse opportunistic 2-4 random unscheduled samples).
- **Random Effects**: Correlated clearance and volume IIV ($\rho_{\text{Pearson}} = 0.3$, $\text{Cov}(\eta_{CL}, \eta_V) = 0.018$).
- **Hardware**: 14 logical cores (aarch64, macos); the benchmark ran on 14 threads.
<!-- generated:cohort:end -->

### Strong Scaling Sweep Across Thread Counts

<!-- generated:sweep:begin -->
| Threads | Evaluation (s) | Speed-up | Efficiency | Closure (s) | Speed-up | Efficiency | Closure with its report (s) | Objective difference from one thread | Closure bitwise |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.066 | 1.00x | 100.0% | 0.534 | 1.00x | 100.0% | 0.538 | 0.0e+00 | yes |
| 2 | 0.040 | 1.64x | 81.8% | 0.306 | 1.75x | 87.3% | 0.316 | 0.0e+00 | yes |
| 4 | 0.019 | 3.48x | 87.0% | 0.152 | 3.52x | 88.0% | 0.158 | 0.0e+00 | yes |
| 8 | 0.010 | 6.42x | 80.2% | 0.081 | 6.61x | 82.6% | 0.089 | 0.0e+00 | yes |
| 14 | 0.009 | 7.17x | 51.2% | 0.063 | 8.49x | 60.7% | 0.067 | 0.0e+00 | yes |

Each time is the median of 3 runs; the raw samples are in the report. The fit $T(n) = T_{serial} + T_{parallel}/n$ to the closure medians gives $T_{serial} = 0.026$ s, $T_{parallel} = 0.517$ s, $p = 0.9525$ and $R^2 = 0.9958$. The same fit to the closure with its report gives $T_{serial} = 0.033$ s and $p = 0.9405$: its 56,401 record entries are built on the calling thread.
<!-- generated:sweep:end -->

"Closure" is a single `population_laplace_nll_implicit_function_theorem_closure_subject_level_cached` call (one population-wide gradient + observed-Hessian pass with each subject's contribution), not an iterative fit. It is the call a fit makes. "Closure with its report" is `population_laplace_nll_implicit_function_theorem_closure`, which returns the same gradient and matrix (checked bit for bit at every thread count) plus one report entry per source record.

### Reading the sweep

1. **Bitwise agreement.** The objective, the closure gradient and the declared observed Hessian are compared with the one-thread result at every thread count; `verify_parallel_scaling.py` fails on any nonzero difference in the gradient or Hessian.
2. **Measured, not embedded.** Each time is a median emitted with its raw samples by the benchmark executable.
3. **Amdahl fit.** The fit is to all median closure times at once, from the measured medians, not from a per-speedup transformation of hard-coded timings (issue #95).
4. **The criterion is serial seconds.** Until issue #17 the gate was a floor on the fitted parallel fraction, $p \ge 0.95$. A fraction is a ratio: making the per-subject work of the closure cheaper leaves the fitted serial time as it was and lowers $p$, to within run-to-run noise of the floor, for that reason alone. What the gate exists to catch is a new serial section or new contention, and either shows as serial seconds. The bound (stated in the headline above) is what the old floor allowed at the last benchmark recorded under it, in seconds, for this cohort on this machine, as every time in this layer is. `test_verify_parallel_scaling.py` holds the criterion to both sides: the same serial time around parallel work made twice as cheap passes although its $p$ is under 0.95, and 40 ms of added serial work fails.
5. **The report is timed beside the numbers and gates nothing.** Its record entries are built on the calling thread, so its serial time is higher by construction; `validation/execution/README.md` (section 7, "An operator's numbers apart from its report") has the measurement that separated the two.
6. **The widest row mixes core types.** This machine has 10 performance and 4 efficiency cores, so the 14-thread row cannot reach 14x on any workload. `validation/execution/README.md` measures that ceiling directly and reports efficiency against it.

### Peak Rust-heap characterization

<!-- generated:memory:begin -->
The allocator-instrumented one-thread pass measured **13.76 MiB** incremental peak live Rust heap for the population evaluation and **13.46 MiB** for the exact closure (**83.14 MiB** with its report).
<!-- generated:memory:end -->

The memory pass runs separately because allocation accounting perturbs time. These values exclude thread stacks, native-library allocations, allocator bookkeeping, and process RSS; they are memory characterization, not a system-memory limit.

---

## 3. Visual Evidence

The scaling metrics are visualized below using vector diagrams generated directly from the JSON report:

### A. Strong Scaling Speedup
![Strong Scaling Speedup](assets/strong_scaling_speedup.svg)

### B. Parallel Efficiency vs. Thread Count
![Parallel Efficiency](assets/parallel_efficiency.svg)

### C. Optimizer Execution Speedup Across All 12 Configurations
![Optimizer Parallel Speedup](assets/optimizer_parallel_speedup.svg)

---

## 4. All 12 Optimizer Configurations: Multi-Core vs. Single-Core Step Scaling

Every population optimizer in `mantra-fit` consumes parallelized gradient and Hessian operators. The benchmark times one outer iteration of each on the 300-subject cohort, on one thread and on every available thread:

<!-- generated:optimizers:begin -->
| Optimizer | Metric or preconditioner | 14 threads (s) | One thread (s) | Speed-up | Serial time implied (s) | Its bound (s) | Objective vs one thread |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `natural-gradient` | Block-diagonal Fisher FIM and observed curvature | 0.126 | 0.815 | 6.47x | 0.073 | 0.212 | bitwise identical |
| `fisher` | Dense REML expected FIM across all blocks | 0.132 | 0.912 | 6.91x | 0.072 | 0.249 | bitwise identical |
| `bfgs` | Dense quasi-Newton (Powell damped) | 0.195 | 1.308 | 6.72x | 0.109 | 0.560 | bitwise identical |
| `lbfgs` | Limited-memory BFGS (m = 10, Powell damped) | 0.189 | 1.314 | 6.95x | 0.103 | 0.546 | bitwise identical |
| `rbfgs` | Riemannian BFGS (isometric vector transport) | 0.196 | 1.402 | 7.16x | 0.103 | 0.335 | bitwise identical |
| `rtr` | Riemannian trust region (Steihaug-Toint tCG), dense `HessianAction` | 0.196 | 1.397 | 7.11x | 0.104 | 0.331 | bitwise identical |
| `rtr-matrix-free` | Riemannian trust region, matrix-free `ImplicitAdjoint` `RtrHessianAction` (issue #152) | 0.197 | 1.250 | 6.33x | 0.116 | 0.465 | bitwise identical |
| `rtr-conditional-gauss-newton` | Riemannian trust region with the opt-in conditional Gauss-Newton fixed-effect metric block (issue #190) | 0.206 | 1.407 | 6.84x | 0.113 | 0.343 | bitwise identical |
| `euclidean` | Unconditioned steepest descent | 0.131 | 0.849 | 6.49x | 0.076 | 0.233 | bitwise identical |
| `joint-simultaneous` | Simultaneous joint `(theta, eta_1..N)` Newton step in a block-Jacobi metric (issue #21, opt-in) | 0.103 | 0.563 | 5.49x | 0.067 | 0.186 | bitwise identical |
| `joint-simultaneous-non-centered` | The same step with the random effects carried as `w`, `eta = B(theta) w` (issue #282, `--latent-coordinates non-centered`) | 0.117 | 0.565 | 4.83x | 0.083 | 0.101 | bitwise identical |
| `rtr-saddle-audit` | One saddle audit of the cohort at the start, declared converged (issue #286, `--saddle-policy audit --saddle-metric unit-reference`): the observed Hessian and its stationary reference, cold evaluations | 0.337 | 2.641 | 7.84x | 0.159 | 0.211 | bitwise identical |
| `rtr-conventional-trust-region` | One `rtr` iteration under the declared conventional (Coleman-Li) trust-region step (issue #413, `--trust-region-step conventional`), every coordinate in a box of one chart unit about the start: the dense Hessian and the two-dimensional subproblem | 0.143 | 0.973 | 6.82x | 0.079 | 0.100 | bitwise identical |
| `gage-generation` | One generation of the `gage` population search (issue #306, 28 candidates in a box of one chart unit about the start, unpolished): cold marginal evaluations over `Axis::Candidate` | 0.355 | 2.652 | 7.47x | 0.178 | 0.269 | bitwise identical |
| `cma-es-generation` | One generation of the `cma-es` population search (issue #306, 28 candidates in the same box, unpolished): cold marginal evaluations over `Axis::Candidate` | 0.341 | 2.299 | 6.75x | 0.190 | 0.347 | bitwise identical |
| `multistart-starts` | Sobol' multistart (issue #306): the package start and 27 Sobol' points in the same box scored cold over `Axis::Candidate`, then one `rtr` iteration from the best | 0.494 | 3.781 | 7.65x | 0.241 | 0.355 | bitwise identical |
| `full-fisher-rao-trust-region` |  | 0.101 | 0.465 | 4.62x | 0.073 | 0.090 | bitwise identical |
| `iterative-two-stage` |  | 0.626 | 4.594 | 7.34x | 0.321 | 0.537 | bitwise identical |
| `saem` |  | 0.087 | 0.658 | 7.57x | 0.043 | 0.051 | bitwise identical |
| `importance-sampling` |  | 0.065 | 0.538 | 8.31x | 0.028 | 0.036 | bitwise identical |
| `importance-em` |  | 1.396 | 12.531 | 8.98x | 0.539 | 0.721 | bitwise identical |
| `nuts` |  | 7.025 | 60.706 | 8.64x | 2.896 | 5.204 | bitwise identical |
| `metropolis-gibbs` |  | 0.196 | 1.473 | 7.52x | 0.098 | 0.103 | bitwise identical |
| `npag` |  | 0.114 | 0.421 | 3.70x | 0.090 | 0.117 | bitwise identical |
<!-- generated:optimizers:end -->

**A row is judged by serial seconds, as the closure is.** Until issue #17 every row had to reach
a 5.0x speed-up. A speed-up is a ratio: making every optimizer's step cheaper on one thread and
on every thread can lower it while the serial time the timings imply holds or falls (stage 3 of
issue #17 did, at `3a203992`; History). With one step
taking $T(n) = a + b/n$ on $n$ threads, the two timings of a row give
$a = (n\,T(n) - T(1))/(n - 1)$, and a row passes while its $a$ is at most 1.25 times what it was
at the last benchmark recorded under the floor (commit `3a203992`). A row added since
(`joint-simultaneous-non-centered`, issue #282: the joint step with the random effects carried
as `w`, `eta = B(theta) w`) has no timing there and is held to the same margin over its $a$ at
the benchmark that added it. The speed-up column is
reported, not gated. A row is one sample per thread count and $a$ multiplies the all-thread time
by $n/(n-1)$, so a slow all-thread run reads as serial time: a failure here is re-run on an idle
machine before it is read as a regression. `test_verify_parallel_scaling.py` holds the rule to
both sides: a step made cheaper passes where the floor failed it, and 30% more serial time fails.

Both columns are separately measured one-iteration fits; no single-core time or optimizer speedup is extrapolated. `joint-simultaneous`'s one timed outer iteration is directly comparable to every other row despite its structurally different internal work: like `rtr`, whose own outer loop already bundles a full per-subject conditional-mode search inside each timed step, `joint-simultaneous`'s one step already bundles its one simultaneous arrow-sparse solve across all subjects — both timings mean "cost of one full outer step, inner work included," not a partial measurement of either method.

### `rtr-matrix-free`: resolved parallel-efficiency outlier (issues #152/#159/#160)

Issue #152 wired a matrix-free `RtrHessianAction` — `PopulationLaplaceHessianVectorOperator::new_with_scope(..,
HessianVectorScope::JointRtrOrder)` — into `fit_rtr` as a selectable, non-default backend
(`laplace_gradient_backend = ImplicitAdjoint`). Its wiring was bitwise-correct from the start
(`diff: 0.0e0` against single-core at every thread count), but its end-to-end speedup was a
disclosed, dominant outlier against every other row above,
traced to two independent, now-fixed serial bottlenecks rather than the two-jet-sweep redundancy
issue #152 already discloses (gradient and Hessian-operator setup each independently paying for a
per-subject jet sweep under `ImplicitAdjoint`, which only explains the higher *single-core* wall
time, not why the *parallel* time barely improved from it):
- **Issue #159**: `SubjectLaplaceHessianVectorOperator::new_with_precomputed` deep-cloned the fully
  subject-independent `ExecutableModelPlan` and `OmegaPrecomputedDerivatives` tensors into every
  one of the 300 per-subject structs; fixed by `Arc`-sharing all three instead, restoring the
  *construction-only* speedup.
- **Issue #160**: `PopulationLaplaceHessianVectorOperator::apply_with_logdet_directional_trace` and
  `apply_joint_closure_order` summed each subject's Hessian-vector contribution with a plain serial
  `for` loop instead of `par_iter`, unlike every other population aggregation in this codebase —
  the dominant remaining cost, since `mantra-fit`'s Steihaug-Toint tCG loop calls `apply()` many
  times per outer RTR iterate across all 300 subjects. Fixed with the same "parallel map, then
  ordered serial reduce" pattern `population_laplace_nll_implicit_adjoint_gradient_cached` already
  used, preserving bitwise order-of-summation across thread counts.

With both fixed, `rtr-matrix-free` scales in line with every other row of the table above and is
still bitwise identical. It is a permanent row in the checked-in benchmark sweep and is held to
its serial-time bound like every other row by `verify_parallel_scaling.py` (the temporary 2.0x
speed-up carve-out that gated this row pending #160 has been removed). `rtr` (not `rtr-matrix-free`) remains
`mantra-fit`'s default `RtrHessianAction`, consistent with #152's own deferred
RTR-default/matrix-free-default decision.

One optimizer step scales less well than the closure alone because a step also runs work that is
not spread over subjects (line searches, trust-region bookkeeping, metric factorizations).
`validation/execution/README.md` attributes the single-thread time.

---

## 5. Comparative Optimization Dynamics: Pre-Asymptotic vs. Asymptotic Regimes

Across empirical benchmarks in `validation/parallel/`, `validation/optimizers/`, and `validation/optimizer_scaling/`, practitioners frequently observe two apparent paradoxes:
1. In `validation/optimizers/`, **Riemannian Trust-Region (RTR)** is the clear winner, converging in few iterations to a gradient norm of the order of $10^{-8}$ (its table: [`validation/optimizers/README.md`](../optimizers/README.md#summary-table)), whereas in large-scale multi-dose tests and high-dimensional parameter sweeps, RTR exhibits per-step runtimes and early objective reductions comparable to (or slightly slower than) first-order and quasi-Newton methods.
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
- Euclidean steepest descent suffers from the textbook **orthogonal zig-zagging pathology**, taking infinitesimally small steps across the canyon walls rather than moving along the floor, stalling with high gradient norms (its figures: [`validation/optimizers/README.md`](../optimizers/README.md#summary-table)).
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

## 6b. Segmented IOV (issue #293)

`SegmentedIovMixtureLaplace` sums every admissible segmentation of every subject: the occasion
Laplace term of each, with its exact log-determinant, gradient and Hessian, then a log-sum-exp
within the subject. Subjects run in parallel on the subject axis. A subject's segmentations are a
left fold inside it, so the sum's order never depends on the thread count. The cohort is the one
in `validation/large_scale/README.md` section 6. The closure timed is one exact evaluation (value,
gradient and Hessian), the trust region's per-iteration work. Every number is compared with the
one-thread result. `just segmented-iov-scaling` (on demand,
`crates/mantra-fit/examples/segmented_iov_scaling.rs`) writes this section.

<!-- segmented-iov:start -->
| Threads | Median closure (s) | Speed-up | Efficiency | Largest difference from one thread |
|---:|---:|---:|---:|---:|
| 1 | 0.740 | 1.00x | 100.0% | 0.0e+00 |
| 2 | 0.383 | 1.93x | 96.6% | 0.0e+00 |
| 4 | 0.202 | 3.67x | 91.7% | 0.0e+00 |
| 8 | 0.111 | 6.67x | 83.4% | 0.0e+00 |
| 14 | 0.081 | 9.11x | 65.0% | 0.0e+00 |

- **Amdahl fit.** Serial time 0.025 s, parallel fraction 0.9657.
- **The fit.** 7.7 s on one thread, 0.9 s on 14 (8.89x), 10 iterations; the two results are bitwise identical.
- **Peak live Rust heap, one thread.** 1.93 MiB for one closure, 3.73 MiB for the fit.
<!-- segmented-iov:end -->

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

---

## History

- 2026-09-07 (`93df5f59`, issue #95): the Amdahl evidence path replaced; an earlier $p = 0.9235$ had
  averaged a nonlinear per-speedup transformation over hard-coded timings.
- 2026-09-13 (`ef3b2c18`, `893f6e76`, `42b4564f`, issues #152, #159, #160): `rtr-matrix-free` was a
  parallel-efficiency outlier at about 2.2-2.5x against about 9.7-10.3x for every other row;
  sharing the plan and Omega tensors by `Arc` restored about 9.7-10.4x on construction alone, and
  summing each subject's Hessian-vector contribution in a parallel map and an ordered serial
  reduce removed the `apply()` bottleneck (about 13 calls per outer iterate).
- 2026-10-07 (`6af003dc`, issue #17 stage 3): optimizer rows judged by implied serial time instead
  of a 5.0x speed-up; at that benchmark every step was about 1.8x cheaper on one thread and two rows
  read 4.99x and 4.86x while the implied serial time had held or fallen in every row. The closure's
  gate moved the same way: stage 2 made the closure's per-subject work 30% cheaper, the fitted serial
  time fell from 0.067 s to 0.061 s and $p$ from 0.962 to 0.951; the bound of 0.089 s is 5% of that
  benchmark's fitted one-thread closure time of 1.776 s.
