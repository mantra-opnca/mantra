# MANTRA validation

Validation is a shipped artifact, not an afterthought. This directory mirrors the
layered structure used successfully in `opnca` while targeting MANTRA's different
scientific invariants.

| Layer | Evidence | Commit gate |
|---|---|---|
| [`model/`](model/) | Typed model grammar, lossless v1alpha migration, and explicit unsupported composition | Every commit |
| [`basic/`](basic/) | End-to-end one-compartment profiles, DV/IPRED/PRED diagnostics, parameter recovery and RSE | Every commit |
| `analytical/` | Closed-form IV/oral predictions and independent reference formulas | Every commit |
| [`ode/`](ode/) | `GenericOde` (diffsol) state/sensitivities vs. independent matrix-exponential/Lambert-W oracles, linear and nonlinear fixtures | Every commit |
| [`mammillary/`](mammillary/) | `mammillary_linear` (1-3 peripheral compartments) state/sensitivities vs. independent matrix-exponential oracle, arbitrary multi-dose fixtures | Every commit — higher-order's exhaustive joint-tensor-index check runs at 1 timepoint (smoke, inline in `just validation`) vs. all pre-second-dose timepoints (full, `just mammillary-higher-order-full`), same full index coverage either way, issue #168 |
| [`derivatives/`](derivatives/) | Exact conditional-mode gradient/Hessian vs. independent finite-difference oracle step-size error grid and Gauss-Newton decomposition identities | Every commit |
| [`adjoint_laplace/`](adjoint_laplace/) | Exact gradient-only implicit adjoint vs. full IFT closure, solve residual, STOP correction geometry, and derivative-storage/timing evidence | Every commit |
| `events/` | Simultaneous-event, infusion, missing, and censoring semantics | Every commit |
| `likelihood/` | Continuous densities, BLQ CDF contributions, eta prior normalization | Every commit |
| [`information/`](information/) | Five declared information operators, Monte Carlo expected FIM, matrix-free operators | Every commit |
| [`population/`](population/) | Eta modes, Hessian status, Laplace decomposition, reduction invariance | Every commit/nightly |
| [`diagnostics/`](diagnostics/) | Empirical Bayes shrinkage, exact CWRES linearization, decorrelated simulation NPDE, and Fisher-Rao geometry | Every commit |
| [`bounded_variability/`](bounded_variability/) | Bounded-domain dispersion/IOV decomposition and SHASH Rao-gated product-manifold diagnostics with exact-derivative fitting and interval coverage | Every commit |
| [`iov/`](iov/) | Event-triggered inter-occasion variability (issue #52): occasion schedules from dose/series rules with independent vs pooled sharing and explicit pre-boundary policy, structural informativeness, independent Python oracle with mutation sensitivity over 1,988 cases; Stage 2 inner-problem research: five latent treatments (`joint_laplace`, `structural_marginalization`, `shrink_to_prior_mean`, `block_elimination`, `linearized_kappa` FO/FOCE) for the one-compartment and `generic_ode` kernels, compared against 2D/3D quadrature oracles on carry-over, spacing, π, and cost designs, and composed (trim → relative-information screening → block with a nats-calibrated lookahead carry-over check and full-width fallback) on an every-dose oral Ka regimen up to K=60 and on all 300 subjects of the #16 cohort at K=181 (block 120–150× faster than joint; composed keeps the block result on 271–283 of 300 subjects; check estimates within 5% median); RQ2–RQ4 recovery/identifiability and Stage 3 shrinkage pending | Every commit (K=181 smoke slice); full cohort on demand (`just iov-large-scale-ka-full`) |
| [`iov_fitting/`](iov_fitting/) | Population fitting under IOV (issue #52 Stage 4): the theta-aware occasion carrier, the occasion-aware implicit-function-theorem closure over (θ, Ω, Π, σ) with a declared log-determinant gradient candidate, the `(eta, kappa)` mode cache, and the experimental occasion-aware trust-region fitter with its four inner treatments (cold/warm/predictor/inexact-inner latent modes) | Unit tests every commit; the inner-treatment study on demand (`just iov-fitting-spike`) |
| [`joint_simultaneous_step/`](joint_simultaneous_step/) | Issue #21: a genuinely simultaneous joint (θ, η) step through the arrow structure, scored without re-converging η, with the merit function (joint penalized vs. Laplace at the carried η) as the experimental variable, against `fit_rtr` and its cross-block-masked comparator on six fixtures including nonlinear `generic_ode`; the joint-MAP bias as a number | Unit tests every commit; the study on demand (`just joint-simultaneous-step-spike`) |
| [`simulation/`](simulation/) | Bitwise reproducible keyed ChaCha8 stochastic simulation and empirical moment recovery | Every commit |
| [`geometry/`](geometry/) | Declared information spectra/rank, record contributions, weak-direction probes, chart pullbacks, SPD retractions | Every commit |
| [`error-handling/`](error-handling/) | Opt-in per-subject failure capture, adversarial subject rejection, partial population recovery, and total-failure reporting | Every commit |
| [`parameter_domains/`](parameter_domains/) | Bounded parameter domains, smooth bijective charts, edge-case derivative recovery, and bound enforcement | Every commit |
| [`geometric_uncertainty/`](geometric_uncertainty/) | Geometry-first single-pass dOFV/uncertainty metrics and matched SIR initialization, including validated full-observed ESS gains | Every commit (smoke, 32 draws / (250,50)+(250,100) SIR schedule, inline in `just validation`); full (128 draws / (1000,200)+(1000,400) SIR schedule, `just geometric-uncertainty-full`) on demand — split from a full-schedule every-commit run, issue #168 |
| [`identifiability/`](identifiability/) | Unidentifiable random effect screening ($F_i(0)$), conditional prior projection ($\Omega_{UA}\Omega_{AA}^{-1}$), Schur complement invariance, and strict/ignore policies | Every commit |
| [`optimizers/`](optimizers/) | Multi-optimizer ablation (Natural Gradient, Fisher scoring, Euclidean steepest descent, BFGS, L-BFGS) convergence benchmarks and phase-space diagnostics | Every commit (smoke, 8 max iterations, inline in `just validation`); full (30 max iterations, `just optimizer-ablation`) on demand — split from a full-budget every-commit run, issue #168 |
| [`optimizer_scaling/`](optimizer_scaling/) | Parameter dimension scaling ($D=5, 8, 11, 13$) across 8 population optimizers, asymptotic $O(D^k)$ step complexity, and high-dimensional NLME convergence | Every commit (smoke, $D=5,8$, inline in `just validation`); full ($D=5,8,11,13$ + peak-heap memory profile, `just optimizer-scaling`) on demand — split from a full-scale every-commit run, issue #168 |
| [`parallel/`](parallel/) | Strong scaling across core counts (1-14 cores), bitwise numerical agreement, Amdahl efficiency, and optimizer parallelization | Every commit |
| [`large_scale/`](large_scale/) | 300 subjects, 180 days (4,320 h), 56.4k events, correlated IIV ($r=0.3$), and optimizer robustness from 5 wrong initial regimes | Every commit/nightly |
| [`profiling/`](profiling/) | pprof/flamegraph sampling plus exact packed higher-order storage/allocation scaling at $n=5,10,13,20,32,56$ and projected capacity through $n=1024$ | Profiles on demand; deterministic representation benchmark every commit (`just higher-order-dual-scaling`) |
| [`run-bundle/`](run-bundle/) | Portable result artifacts, atomic staging/commit guarantees, and cryptographic SHA-256 verification | Every commit |
| `interop/` | Package serialization, rebinding hashes, PharmPy certificates | Every commit/nightly |
| [`calibration_ladder/`](calibration_ladder/) | Deterministic Tier 0/1/2/6 simulation-refit-recovery ladder: bias, RMSE, coverage with Monte Carlo CI, false convergence, boundary/singular-covariance frequency, and Laplace-vs-quadrature error | On demand (smoke, `just calibration-ladder-smoke`; full, `just calibration-ladder`) — pulled out of every-commit `just validation` pending #133 and threshold recalibration |
Regenerate the basic fixtures, reports, fit, and visual with `just validation`.

Tests must fail under the plausible wrong implementation they target. Finite-only
assertions are not sufficient evidence for scientific kernels.
