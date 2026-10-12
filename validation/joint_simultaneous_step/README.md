# Issue #21: the genuinely simultaneous joint (θ, η) step

[Issue #21](https://github.com/jprybylski/mantra/issues/21) asked whether one simultaneous step
across the full joint space — every subject's `eta_i` together with the population parameters —
beats the nested structure every existing optimizer shares: re-converge each subject's conditional
mode, then step the population parameters. `fit_rtr` already takes its population step on the
Schur complement of the arrow-sparse joint Hessian (issue #21's path (a): the *direction* is the
joint one), so the direction was never the open question. What no existing optimizer does is treat
`eta` as a state of the outer iteration and **score a step without re-converging it**. That is what
`mantra_fit::joint_simultaneous::fit_joint_simultaneous_experimental` does, and because the
marginal objective is only defined at converged modes, the merit function it scores against is the
experimental variable.

**Header findings.**

- **The simultaneous step with the Laplace-at-current-η merit reaches RTR's marginal optimum
  (gap ≤ 4e-5 nats, fixed effects within 0.1%) on every fixture where both converge, with no mode
  search after its initialization** — and on the nonlinear `generic_ode` fixture it does so in
  **11 outer iterations against RTR's 65, 28× less wall time** (343 ms vs. 9650 ms). The carried
  `eta` ends within 1e-4–5e-3 of the conditional modes.
- **Round 1's weakness was the convergence tail; round 2 step 1 removes it.** With the
  log-determinant's curvature excluded from the model, two fixtures (`tier4_moderate`,
  `near_singular_omega`) reached their basin in ~10 steps and then crept linearly for 60–190
  more — near the fixed point the Newton model was wrong by exactly that term. With its exact
  fourth-order curvature in the model (`LogDetCurvature::Exact`,
  `mantra_information::subject_half_logdet_jet_at`), terminal convergence is quadratic on both
  (gradient 3.7 → 0.41 → 0.015 → 1.7e-4 over the last four steps on `near_singular_omega`):
  **136 → 26 and 189 → 72 iterations**, the same fixed points, and no change on the four fixtures
  that had no tail. What remains on Tier 4 is the scalar Levenberg–Marquardt damping fighting an
  indefinite model (23 rejected trials, damping ending at 47) — a step-control question, not a
  model one (§3, "where it drags"). The price is one Hessian-graded fourth-order pass per subject
  per trial: **2.4× wall per fit on the nonlinear `generic_ode` fixture (still 10× under RTR)
  and 3.4× on Tier 4** (155 ms per trial at `D = 13`).
- **Step 2 decides it: a per-subject SR1 secant model of the same curvature
  (`LogDetCurvature::Secant`) matches the exact model's iteration counts on every fixture
  (26 vs. 26, 66 vs. 72, 11 vs. 11, 10 vs. 10, 13 vs. 12, 4 vs. 3) at the curvature-free arm's
  cost** — third-order derivatives only: Tier 6 380 ms per fit against 804 ms exact, Tier 4
  1.0 s against 10.7 s (and against 2.5 s curvature-free, because it also cuts the rejected
  trials from 27 to 6). The secant is the default for the trust-region and Monte Carlo steps;
  the exact model stays reachable as the reference.
- **Step 3: a Steihaug–Toint trust region on the joint space converges to the same fixed points**
  as Levenberg–Marquardt on every fixture but Tier 4 from the conditional modes (below), at the
  cost of more iterations everywhere (tCG is more conservative than a scalar damping raised by a
  fixed factor on rejection) — and it turns Tier 6's zero-initialization divergence, round 1's
  worst failure mode, into an honest `TrustRegionCollapsed` after 60 iterations instead of a
  200-iteration run to a gradient norm of 7e11.
- **Step 4, confirmed at full scale (n = 500/500/500/30): the calibration ladder validates the
  method on three of four tiers and finds a real, non-noise gap on the fourth.** Tiers 0, 1, 6
  match RTR bit-for-bit on bias and coverage on every replicate (identical mean-absolute-bias and
  Wilson-interval numbers to the digits reported; Tier 6 wall time 4.2× faster, 1016 vs. 6272
  ms/replicate mean). **Tier 2 does not confirm convergence on 72/500 replicates (85.6% vs. RTR's
  97.8%), at 47.9 mean outer iterations against RTR's 14.6, and coverage is systematically lower
  across every parameter** (e.g. `CL` 446/500 vs. RTR's 464/500, `omega_covariance[ETA_V,ETA_CL]`
  443/500 vs. 468/500) — the smoke run's 3/20-replicate, edge-of-CI signal was real, not Monte
  Carlo noise (§6).
- **The joint-penalized merit (joint MAP) converges fastest and is biased everywhere:** marginal
  objective 0.4–13.6 nats worse, fixed effects 5–80% off, Omega diagonals shrunk 0.4–1.0× —
  issue #21 Q1 as a number. Acceptance must be on a marginal-consistent merit.
- **Initializing `eta` at zero works on the closed-form fixtures and diverges on the stiff
  nonlinear one** (objective 1266 vs. 0.50, gradient 7e11): the one conditional-mode search at
  the initial `theta` is the method's cheapest insurance.
- **Cross-block coupling (Q2): real at the start, immaterial to the optimum.** The exact IFT
  Hessian's off-diagonal blocks are 0.86 of the block-diagonal norm at issue #21's fixture's start
  and 0.003 at its optimum; masking them costs RTR one iteration on the closed-form fixtures and,
  on the two hard fixtures, changes which stationary point RTR stops at (§4).
- **Side discovery, filed and fixed as [#178](https://github.com/jprybylski/mantra/issues/178):**
  round 1's `fit_rtr` reported `converged` on `tier4_moderate` with a gradient norm of 2.5 (its
  cross-block-masked twin with 44) because its plateau rule accepted a sub-1e-5 step after a run
  of rejected trust-region steps with no gradient gate — the false-plateau pattern issue #114
  fixed for the descent optimizers. With the gate (`rtr_plateau_converged`), both RTR arms now
  stop honestly (`converged = false`, `TrustRegionCollapsed`) at points whose marginal Hessian is
  indefinite; the point the simultaneous arms reach, 1.08 nats lower, lies in a basin of
  `LaplaceContinuous` whose floor is flat in one direction (§3a; the earlier statement that it is
  a strict local minimum did not survive the issue #275 re-audit).

Generated by `crates/mantra-fit/examples/joint_simultaneous_step_spike.rs` via
`just joint-simultaneous-step-spike` (64 s in release, Tier 6's `generic_ode` fits dominate),
checked by `validation/scripts/verify_joint_simultaneous_step.py`, plotted by
`validation/scripts/plot_joint_simultaneous_step.py`. Report:
[`reports/joint_simultaneous_step_spike_b264b1da.json`](reports/joint_simultaneous_step_spike_b264b1da.json),
the run of 2026-09-16 that every table in §§1-5 was written from. The study no longer reproduces
it (issue #279); the run at the current tree and the tables rendered from it replace these.
Unit tests (`crates/mantra-fit/src/joint_simultaneous.rs`, `crates/mantra-information`) run every
commit. The IOV fitting substrate this issue was briefly routed through has its own layer,
[`validation/iov_fitting/`](../iov_fitting/README.md) (issue #52 Stage 4).

---

## 1. Method

**Step control.** Round 1 (and steps 1–2 above) control the step by a scalar
Levenberg–Marquardt damping `lambda`, raised ×4 on a rejected trial (and ×10 more if a damped
block still fails to factor) and lowered ÷3 on a well-predicted one — `JointStepControl::LevenbergMarquardt`.
Round 2 step 3 adds `JointStepControl::TrustRegion`: a Steihaug–Toint truncated-CG solve on the
full joint space `[theta; eta_1; ...; eta_N]` against a matrix-free arrow operator
(`JointArrowOperator`, block products only — `y_theta = Σ_i(H_θθ,i v_theta + C_iᵀ v_ηi)`,
`y_ηi = C_i v_theta + H_ηη,i v_ηi`), preconditioned by the block-Jacobi metric of that same arrow
matrix (`BlockJacobiMetric`: the summed `theta`-`theta` block and each subject's `eta`-`eta`
block, each Cholesky-floored to positive definiteness — one `q x q` solve per subject, the `N q`
block never assembled), with `fit_rtr`'s own radius rule
(`update_trust_region_radius`: shrink on `rho < 0.25`, grow on `rho > 0.75` near the boundary,
bounded resets before a genuine `TrustRegionCollapsed` report). Both `steihaug_toint_tcg`
(dense) and the new metric-agnostic `steihaug_toint_tcg_with` (inner product and preconditioner
given as closures) are the same algorithm, checked equal at machine precision on `fit_rtr`'s own
existing reference-oracle tests. `crates/mantra-fit/src/joint_simultaneous.rs`'s own tests check
the arrow operator and preconditioner against a dense assembly of the model's blocks, and check
that an unconstrained trust-region step (radius `1e6`) at a positive-definite point matches the
undamped Newton step (`lambda = 1e-12`) both directly and via a machine-tolerance tCG solve.

State: `theta = [fixed_log; residual_log; omega_log_cholesky]` and every subject's `eta_i`. Each
outer iteration evaluates, per subject at the *carried* `eta_i`,
`mantra_information::subject_joint_blocks_at` — the joint conditional-mode objective's gradient
and Hessian blocks `(g_theta, g_eta_i, H_thth, H_theta_i, H_etaeta_i)`, i.e. one row/column band of
the arrow matrix, the same assembly the implicit-function-theorem closures eliminate at `eta_hat`
— and solves the damped joint Newton system

$$\begin{pmatrix} H_{\theta\theta} + \lambda I & H_{\theta\eta} \\ H_{\eta\theta} & \mathrm{diag}_i(H_{\eta\eta,i} + \lambda I)\end{pmatrix}\begin{pmatrix}\Delta\theta \\ \Delta\eta\end{pmatrix} = -\begin{pmatrix} g_\theta \\ g_\eta\end{pmatrix}$$

through its Schur complement, one `q × q` factorization per subject; the `N q` block is never
assembled. The trial `(theta + Δθ, eta + Δη)` is scored on the merit and accepted when the
actual/predicted reduction ratio exceeds 1e-4; `λ` is a Levenberg–Marquardt damping adapted from
that ratio. Nothing re-converges `eta`.

| merit | definition | what its fixed point estimates |
|---|---|---|
| `joint_penalized_map` | `Σ_i Q_i(eta_i; theta)` (data term + eta prior, `½ log det Ω` included) | the joint posterior mode over `(theta, eta)`: the textbook-biased variance components |
| `laplace_at_current_eta` | `Σ_i [Q_i(eta_i; theta) + ½ log det H_etaeta,i(eta_i, theta)] − N q/2 · log 2π` | equals `LaplaceContinuous` when `eta` sits at the modes; its joint stationary point has `eta_i` displaced from the mode of `Q_i` by the log-determinant's pull — a distinct, declared estimator whose distance from the marginal optimum is measured below |

The Laplace merit's gradient is exact: the log-determinant's `theta`- and `eta`-derivatives come
from third-order joint derivatives at the carried `eta`
(`subject_half_logdet_and_gradient_at`). Its curvature enters the model according to
`LogDetCurvature`: `excluded` (round 1's baseline, the source of the linear tail in §3) or
`exact` — the partial Hessian of `½ log det H_etaeta,i` over `(theta, eta_i)`,
`½[tr(H⁻¹ ∂²H/∂x∂y) − tr(H⁻¹∂H/∂x · H⁻¹∂H/∂y)]`, from one `GradingPolicy::Hessian` fourth-order
pass per subject per trial (`subject_half_logdet_jet_at`; the same jet the dense RTR closure
consumes, contracted at the carried `eta` with no implicit `eta_hat(theta)` chain), checked
against central differences of the exact gradient in `mantra-information`'s tests; or `secant`
— per subject, a symmetric-rank-one model `B_i` of that same `(theta_dim + q)²` Hessian, started
at zero and updated from the difference of the exact log-determinant gradients between the
current and every finite trial point (accepted or rejected; `B_i += r rᵀ/(rᵀs)`, `r = y − B_i s`,
skipped when `|rᵀs| < 1e-8‖r‖‖s‖`), so its only higher-order cost is `excluded`'s third-order
pass. `J`'s Hessian is exact under every setting. Every simultaneous arm reports, post hoc, the marginal
`LaplaceContinuous` at its final `theta` with the modes re-converged, the gap to RTR's objective,
the fixed-effect and Omega distance to RTR's estimate, and how far the carried `eta` ended from the
modes. Not reachable from `OptimizerKind`/the CLI (same status as `fit_rtr_intrinsic_experimental`).

## 2. Arms and fixtures

| arm | what it is |
|---|---|
| `rtr` | `fit_rtr`: nested profiling, exact cross-block IFT Hessian, trust region on the marginal objective |
| `rtr_cross_blocks_masked` | `fit_rtr` with every cross block of its Hessian model zeroed, nothing else changed (Q2 in isolation) |
| `simultaneous/laplace_at_eta/modes` | the joint step, Laplace merit, `eta` initialized at the conditional modes of the initial `theta` (the only mode search it runs), log-determinant curvature excluded (round 1's baseline) |
| `simultaneous/laplace_at_eta/modes/exact_curvature` | the same with the log-determinant's exact fourth-order curvature in the model (round 2, step 1) |
| `simultaneous/laplace_at_eta/modes/secant_curvature` | the same with the per-subject SR1 secant model of that curvature (round 2, step 2) |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | the secant-curvature arm under the joint trust region instead of Levenberg-Marquardt (round 2, step 3) |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | the same, `eta` initialized at zero |
| `simultaneous/laplace_at_eta/zero` | the same, `eta` initialized at zero (no mode search anywhere) |
| `simultaneous/joint_penalized/modes` | the joint step on the joint penalized merit |

Fixtures (same starts and tolerances for every arm; outer gradient tolerance 1e-4 for the
simultaneous arms, `FitConfig::default()`'s 1e-5 metric-gradient tolerance for RTR; 200 outer
iterations): issue #21's own 6-subject IV-bolus fixture (`D = 6`), `optimizer_scaling` Tier 1
(`D = 5`) and Tier 4 (2-compartment mammillary, `D = 13`), the mixed real/positive/bounded chart,
`simple_population` with Omega perturbed to correlation 0.999, and the calibration ladder's Tier 6
Michaelis–Menten oral sparse `generic_ode` fixture freshly simulated at seed 21 — the last three
being where the conditional modes move nonlinearly with `theta`.

## 3. Results

`gap` is the arm's marginal objective at re-converged modes minus RTR's; `fixed` the largest
relative fixed-effect distance to RTR's estimate; `Ω ratio` the diagonal ratios to RTR's Omega;
`|η−η̂|` the carried eta's final distance to the modes; `g` the arm's own final gradient norm.

**Closed-form fixtures**

| fixture | arm | conv. | outer | marginal | gap | fixed | Ω ratio | \|η−η̂\| | wall |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| issue21_six_subject_iv | `rtr` | yes | 15 | −20.9097 | | | | | 27 ms |
| | `rtr_cross_blocks_masked` | yes | 16 | −20.9097 | +8e-14 | 0.00% | | | 19 ms |
| | `simultaneous/laplace_at_eta/modes` | yes | 12 | −20.9097 | +1.7e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 4 ms |
| | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 12 | −20.9097 | +1.6e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 10 ms |
| | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 13 | −20.9097 | +1.8e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 4 ms |
| | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | −20.9097 | +7.6e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5 ms |
| | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 20 | −20.9097 | +4.8e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 6 ms |
| | `simultaneous/laplace_at_eta/zero` | yes | 13 | −20.9097 | +2.5e-6 | 0.01% | 1.001, 1.001 | 3.8e-4 | 4 ms |
| | `simultaneous/joint_penalized/modes` | yes | 12 | −19.5297 | **+1.38** | 22.4% | 0.995, 0.998 | 1e-8 | 2 ms |
| tier1_well_conditioned | `rtr` | yes | 10 | −116.5725 | | | | | 28 ms |
| | `rtr_cross_blocks_masked` | yes | 11 | −116.5725 | −3e-10 | 0.00% | | | 28 ms |
| | `simultaneous/laplace_at_eta/modes` | yes | 10 | −116.5725 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 6 ms |
| | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 10 | −116.5725 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 18 ms |
| | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 10 | −116.5725 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 5 ms |
| | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | −116.5725 | +8.4e-9 | 0.01% | 1.000 | 2.7e-4 | 8 ms |
| | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 21 | −116.5725 | +8.5e-9 | 0.01% | 1.000 | 2.7e-4 | 11 ms |
| | `simultaneous/laplace_at_eta/zero` | yes | 10 | −116.5725 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 5 ms |
| | `simultaneous/joint_penalized/modes` | yes | 10 | −116.1621 | **+0.41** | 5.1% | 0.996 | 7e-7 | 3 ms |
| mixed_domain_chart | `rtr` | yes | 6 | 18.1781 | | | | | 131 ms |
| | `rtr_cross_blocks_masked` | yes | 7 | 18.1781 | −5e-8 | 0.00% | | | 140 ms |
| | `simultaneous/laplace_at_eta/modes` | yes | 4 | 18.1781 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 12 ms |
| | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 3 | 18.1781 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 69 ms |
| | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 4 | 18.1781 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 16 ms |
| | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 10 | 18.1781 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 31 ms |
| | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 18 | 18.1781 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 51 ms |
| | `simultaneous/laplace_at_eta/zero` | yes | 13 | 18.1781 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 30 ms |
| | `simultaneous/joint_penalized/modes` | yes | 3 | 22.2373 | **+4.06** | 10.2% | 0.993, 0.974 | 4e-8 | 4 ms |

**Fixtures whose modes move nonlinearly with θ**

| fixture | arm | conv. | outer | marginal | gap | fixed | Ω ratio | \|η−η̂\| | wall | g |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| tier4_moderate | `rtr` | **no** (collapsed) | 40 | −9.7916 | | | | | 2302 ms | 2.5 |
| | `rtr_cross_blocks_masked` | **no** (collapsed) | 50 | −10.7315 | −0.94 | 10.5% | | | 1627 ms | 49 |
| | `simultaneous/laplace_at_eta/modes` | yes | 189 | −10.8753 | **−1.08** | 11.7% | 0.87, 1.06, 1.07 | 4.4e-3 | 2486 ms | 9.9e-3 |
| | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | **72** | −10.8806 | **−1.09** | 11.7% | 0.87, 1.06, 1.06 | 4.3e-3 | 11288 ms | 5.6e-3 |
| | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | **66** | −10.8806 | **−1.09** | 11.7% | 0.87, 1.06, 1.06 | 4.3e-3 | **1029 ms** | 3.7e-3 |
| | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | **no** (200 it. cap) | 200 | −10.8797 | −1.09 | 11.7% | 0.87, 1.06, 1.06 | 4.3e-3 | 2503 ms | osc. 0.9–5.4 |
| | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 128 | −10.8806 | **−1.09** | 11.7% | 0.87, 1.06, 1.06 | 4.3e-3 | 2021 ms | 1.0e-4 |
| | `simultaneous/laplace_at_eta/zero` | yes | 199 | −10.8756 | **−1.08** | 11.7% | 0.87, 1.06, 1.07 | 4.4e-3 | 2593 ms | 9.7e-3 |
| | `simultaneous/joint_penalized/modes` | error | | | | | | | | Cholesky failed at a trial |
| near_singular_omega | `rtr` | yes | 10 | −32.9843 | | | | | 60 ms | 1e-8 |
| | `rtr_cross_blocks_masked` | yes | 11 | −32.9843 | −6e-10 | 0.00% | | | 65 ms | 7e-6 |
| | `simultaneous/laplace_at_eta/modes` | yes | 136 | −32.9843 | +3.2e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 93 ms | 9.8e-3 |
| | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | **26** | −32.9843 | +3.6e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 156 ms | 1.7e-4 |
| | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | **26** | −32.9843 | +3.8e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | **25 ms** | 8.1e-3 |
| | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 37 | −32.9843 | +3.4e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 34 ms | 9.6e-3 |
| | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 49 | −32.9843 | +3.7e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 45 ms | 9.4e-3 |
| | `simultaneous/laplace_at_eta/zero` | yes | 74 | −32.9843 | +4.2e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 52 ms | 9.7e-3 |
| | `simultaneous/joint_penalized/modes` | no | 200 | −19.3995 | **+13.6** | 80.8% | 0.91, 0.40, 15.0 | 1.2e-4 | 41 ms | 73 |
| tier6_generic_ode_nonlinear | `rtr` | yes | 65 | 0.50251 | | | | | 9650 ms | 2e-5 |
| | `rtr_cross_blocks_masked` | yes | 36 | 0.50251 | +8e-7 | 0.00% | | | 10196 ms | 1e-6 |
| | `simultaneous/laplace_at_eta/modes` | yes | **11** | 0.50251 | −4.9e-6 | 0.05% | 1.000 | 9.4e-5 | **343 ms** | 5e-4 |
| | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 11 | 0.50251 | −4.9e-6 | 0.05% | 1.000 | 9.4e-5 | 1005 ms | 4e-4 |
| | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 11 | 0.50251 | −4.9e-6 | 0.05% | 1.000 | 9.4e-5 | 380 ms | 4e-4 |
| | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 24 | 0.50251 | −4.9e-6 | 0.05% | 1.000 | 9.4e-5 | 636 ms | 9e-5 |
| | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | **no** (collapsed, 60 it.) | 60 | — | — | — | — | — | 715 ms | (radius collapsed) |
| | `simultaneous/laplace_at_eta/zero` | no | 200 | 1265.8 | +1.27e3 | 275% | 0.19 | 1.3 | 1941 ms | 7e11 |
| | `simultaneous/joint_penalized/modes` | yes | 12 | 1.25887 | **+0.76** | 18.4% | 1.000 | 2e-7 | 331 ms | 2e-4 |

![iterations and wall time](assets/arms_iterations_wall.png)
![gap and eta distance](assets/simultaneous_gap_and_eta_distance.png)
![nonlinear fixture traces](assets/nonlinear_fixture_traces.png)

Reading the tables:

- **Where it wins.** On the stiff nonlinear `generic_ode` fixture — the case issue #21 was
  written for — the Laplace-merit simultaneous step needs 11 outer iterations and 12 joint
  evaluations, against RTR's 65 iterations each paying a full population of mode searches plus
  the dense fourth-order closure; it lands 4.9e-6 nats *below* RTR's objective with the carried
  `eta` within 1e-4 of the modes. On the closed-form fixtures it matches RTR's iteration count
  and is 5–11× faster per fit because it never runs a mode search.
- **Where it dragged, and what the exact curvature does about it.** With the log-determinant
  curvature excluded, `tier4_moderate` and `near_singular_omega` take 74–199 iterations: the
  merit is within 1e-5 of its final value after ~10 and the gradient then decays ~1% per step,
  the signature of a Newton method with a wrong Hessian near its fixed point. With the exact
  curvature the terminal phase is quadratic on both — `near_singular_omega` needs 26 iterations
  (4 rejected), the last four with gradient norms 3.7, 0.41, 0.015, 1.7e-4; `tier4_moderate`
  needs 72 (23 rejected) and ends the same way (0.15, 0.066, 0.0056). Tier 4's remaining
  iterations are the scalar Levenberg–Marquardt damping's doing, not the model's: the exact
  model is indefinite away from the fixed point, `lambda` climbs by rejection (ending at 47) and
  decays by thirds, and the trace shows runs of nine rejected trials before a 1e-5 step is
  accepted. That is exactly the robustness question a trust region on the joint step (§5 item 3)
  is for. The fixed points are unchanged (merits agree to 1e-3, `|η−η̂|` unchanged), and the
  four fixtures that had no tail are unchanged at 3–12 iterations. **The SR1 secant model
  reproduces all of this** — 26 iterations on `near_singular_omega`, 66 on `tier4_moderate` with
  only 6 rejected trials (the secant's indefinite blocks are milder than the exact ones far from
  the fixed point, so the damping fights less), and identical counts to within one iteration
  elsewhere — with no fourth-order pass at all: its wall time is the curvature-free arm's
  (Tier 6 380 ms; Tier 4 1.0 s, under the curvature-free 2.5 s because of the fewer rejections).
- **Step 3's trust region trades iteration count for a better-controlled Tier 4 and an honest
  Tier 6 failure.** Against the SR1-secant Levenberg–Marquardt arm, the trust region needs more
  iterations on every fixture where both converge (14 vs. 13, 14 vs. 10, 10 vs. 4, 37 vs. 26,
  24 vs. 11) — tCG's forcing tolerance is a genuinely more conservative acceptance rule than a
  damping raised ×4 on rejection, so this is expected, not a regression. On `tier4_moderate` from
  the conditional modes it does not confirm convergence in 200 iterations: the objective settles
  to within 1e-3 of the secant/LM fixed point by iteration ~150, but the gradient norm oscillates
  between 0.9 and 5.4 rather than decaying, the radius cycling between 1.5e-3 and 1.2e-2 without
  ever collapsing — a real robustness gap, not a false plateau (`used_curvature_fallback` never
  fires; the objective trace is monotone). **From zero, the same fixture's trust region *does*
  converge, in 128 iterations**, to the identical fixed point (−10.8806, 1e-4 gradient) — the
  conditional-mode initialization's own curvature was a worse starting point for tCG than zero
  was, on this one fixture. **On Tier 6's zero-initialization failure — round 1's worst
  result — the trust region is the clear win**: instead of running to the 200-iteration cap at a
  gradient norm of 7e11, it reports `TrustRegionCollapsed` after 60 iterations, exactly the
  honest failure signal §5 item 3 asked for, at less than a third of the wall time. Every
  trust-region arm's radius is recorded per iteration; none reports `converged` on a collapsed
  radius (checked in `verify_joint_simultaneous_step.py`).
- **The merit is the whole question.** The joint penalized merit reaches its fixed point in 3–12
  iterations on every fixture where it does not fail, and that fixed point is never the marginal
  optimum: fixed effects off by 5–80%, Omega shrunk (0.40× on the near-singular fixture's
  second diagonal, with the third inflated 15× as the joint mode trades one direction for
  another). It is what issue #21's path (b) would have estimated.
- **Tier 4: RTR stalls, the simultaneous arms do not.** Exact RTR's trust region collapses at
  −9.79 and the masked RTR's at −10.73 (both `converged = false` since #178's gate; round 1's
  ungated rule had called both converged), while both simultaneous Laplace arms reach −10.88 with
  an 11.7% fixed-effect difference from RTR's stall point. §3a audits all of these points: the RTR
  stall points are not stationary at all, the simultaneous arms' point is in a basin with a flat
  floor.
  The gap column is therefore not an estimator bias on this fixture; it is RTR failing to get
  there from this start.

### 3a. Tier 4 stationarity audit (issue #178)

For every arm on `tier4_moderate` the spike re-converges the conditional modes at the arm's
final `theta` and records the exact implicit-function-theorem gradient norm and the spectrum of
the dense Laplace Hessian in the `[fixed_log; residual_log; omega_log_cholesky]` chart
(`stationarity` in the report). One extra arm, `rtr_restarted_from_laplace_at_eta_point`, runs
`fit_rtr` from the `simultaneous/laplace_at_eta/modes` arm's final point.

| arm | conv. | marginal | marginal ‖∇‖ | Hessian λ_min | Hessian λ_max | verdict |
|---|---|---:|---:|---:|---:|---|
| `rtr` | no (collapsed, 40 it.) | −9.7916 | 48.4 | −3.7e3 | 3.4e4 | not stationary; indefinite |
| `rtr_cross_blocks_masked` | no (collapsed, 50 it.) | −10.7315 | 1180 | −2.8e3 | 4.9e6 | not stationary; indefinite |
| `simultaneous/laplace_at_eta/modes` | yes (joint ‖∇‖ 9.9e-3) | −10.8753 | 0.17 | 2.1e-2 | 1.0e3 | inside a convex basin, 5e-3 nats above its floor |
| `simultaneous/laplace_at_eta/zero` | yes (joint ‖∇‖ 9.7e-3) | −10.8756 | 0.17 | 2.0e-2 | 1.0e3 | same basin |
| `rtr_restarted_from_laplace_at_eta_point` | yes (25 it., metric ‖∇‖ 5e-4) | **−10.8808** | 9.7e-3 | −6.1e-7 | 1.0e3 | stationary, on a flat ridge: twelve eigenvalues from 7.8 to 1.0e3, one zero to 6e-10 of the largest and slightly negative |

The restarted RTR converges from the simultaneous arms' point to a point 5e-3 nats lower with
the same parameters to three digits (`CL` 1.7227, `V` 13.790, `Q1` 2.5905, `V2` 24.167, `Ka`
0.9363) and a Hessian with twelve eigenvalues between 7.8 and 1.0e3 and a thirteenth of −6.1e-7:
a stationary point of `LaplaceContinuous` on a ridge that is flat to 6e-10 of the largest
curvature, not a chart artifact of the mammillary kernel. It is not shown to be a strict local
minimum: the curvature along the ridge comes out slightly negative, and stays at −6.1e-7 when the
conditional modes are converged 10⁴ times tighter. RTR's two stall points, by contrast, have marginal gradients
of 48 and 1180 and indefinite Hessians — they are places where the trust region shrank to its
floor on a negatively curved face, which the gated plateau rule now reports as
`TrustRegionCollapsed` instead of convergence. Whether RTR can be made to leave such a face is
not this study's question; that the simultaneous step walked through it is.

#### Re-audit of the spectra (issue #275)

The eigenvalues in this section were first computed with `mantra_manifolds::symmetric_eigenvalues`
as it then was: at most 100 Jacobi rotations, after which it returned the diagonal of a matrix it
had not finished diagonalizing. At 13x13 that is not the spectrum. This was the one committed
result in the repository computed past the size that routine could handle; the audit of the others
is in the table at the end of this subsection.

Re-running the spike does not isolate the correction, because the optimizers have changed since
its report was committed and its arms no longer stop at the same points. So
`just joint-simultaneous-stationarity-reaudit`
(`crates/mantra-fit/examples/joint_simultaneous_stationarity_reaudit.rs`) rebuilds each arm's
final model from the parameters and Omega the committed report records, recomputes the Hessian
there, and takes its spectrum with the old routine (kept in the example as a control) and with the
converged solver. The old routine at the rebuilt point returns the committed numbers bit for bit,
so the Hessian is the one the report was computed from. The converged spectrum satisfies the trace
and Frobenius-norm identities to 1e-15.

| arm | converged | marginal gradient norm | committed λ_min | committed λ_max | pre-#275 routine at the rebuilt point: λ_min | λ_max | converged λ_min | converged λ_max | negative eigenvalues | relative error of the committed λ_min | converged λ_min, modes 10^4 times tighter |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtr` | no | 4.841e1 | -3.709e3 | 3.363e4 | -3.709e3 | 3.363e4 | -3.709e3 | 3.363e4 | 2 | +0.0% | -1.427e3 |
| `rtr_cross_blocks_masked` | no | 1.180e3 | -2.841e3 | 4.926e6 | -2.841e3 | 4.926e6 | -2.841e3 | 4.926e6 | 2 | +0.0% | -1.547e4 |
| `simultaneous/laplace_at_eta/modes` | yes | 1.705e-1 | 2.147e-2 | 1.003e3 | 2.147e-2 | 1.003e3 | 2.147e-2 | 1.003e3 | 0 | +0.0% | 2.147e-2 |
| `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 1.679e-1 | 5.177e-7 | 1.003e3 | 5.177e-7 | 1.003e3 | 1.211e-7 | 1.003e3 | 0 | +327.3% | 1.204e-7 |
| `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 1.717e-1 | 2.654e-7 | 1.003e3 | 2.654e-7 | 1.003e3 | -8.862e-7 | 1.003e3 | 1 | +129.9% | -8.871e-7 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | no | 3.724e-1 | -3.352e-4 | 1.003e3 | -3.352e-4 | 1.003e3 | -3.368e-4 | 1.003e3 | 1 | +0.5% | -3.532e-4 |
| `simultaneous/laplace_at_eta/zero` | yes | 1.698e-1 | 2.046e-2 | 1.003e3 | 2.046e-2 | 1.003e3 | 2.046e-2 | 1.003e3 | 0 | +0.0% | 2.046e-2 |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 1.749e-1 | -2.405e-7 | 1.003e3 | -2.405e-7 | 1.003e3 | -2.054e-6 | 1.003e3 | 1 | +88.3% | -2.055e-6 |
| `rtr_restarted_from_laplace_at_eta_point` | yes | 9.709e-3 | 9.414e-8 | 1.003e3 | 9.414e-8 | 1.003e3 | -6.054e-7 | 1.003e3 | 1 | +115.6% | -6.117e-7 |

What changes and what does not:

- The well-separated eigenvalues were right. Every λ_max, the two RTR stall points' negative
  minima, and the 2.1e-2 and 2.0e-2 of the two round-1 simultaneous arms are unchanged at the
  precision printed: after 100 rotations this matrix was diagonal to about 1e-6.
- The eigenvalues near zero were not. An error of 1e-6 is larger than they are. The committed
  minimum was too high in every such arm, as an unconverged Jacobi diagonal must be (its entries
  are Rayleigh quotients), and in two arms the sign was wrong:
  `rtr_restarted_from_laplace_at_eta_point` (committed 9.4e-8, converged −6.1e-7) and
  `simultaneous/laplace_at_eta/modes/secant_curvature` (2.7e-7, converged −8.9e-7).
- The "positive-definite Hessian" and "genuine local minimum" of the restarted RTR point are
  therefore withdrawn. The last column shows the corrected value is not an artifact of how tightly
  the modes are converged.
- `verify_joint_simultaneous_step.py` allows a converged arm a smallest eigenvalue down to
  −1e-4 of the largest, so every arm still passes it; the corrected values are four orders of
  magnitude inside that allowance.
- The committed `joint_simultaneous_step_spike.json` is left as it was computed. Its
  `stationarity` eigenvalues for the arms above are superseded by
  `reports/stationarity_reaudit.json`.

Where else the old routine ran, and at what size (it was exact to rounding up to 8x8 and wrong
from about 10x10):

| study | matrix | largest dimension | affected |
|---|---|---:|---|
| this study, §3a | dense Laplace Hessian on `tier4_moderate` | 13 | yes, corrected above |
| `validation/curvature_geometry` (issue #48), `min_metric_eigenvalue` along geodesics | fixed-effect metric | 3 (oral, Michaelis-Menten), 5 (PKPD gate, weak-direction probes) | no |
| every fit's Omega and Pi boundary diagnostics | Omega, Pi | 6 (Omega), 2 (Pi) across all committed fixtures | no |
| `validation/random_effect_transforms/metric_degeneracy` | correlation of a fixed-effect metric | 7 | no: all 26 committed spectra agree with `numpy.linalg.eigvalsh` on the committed matrices to 7e-15 |
| `validation/damped_newton_exchangeable_decoys_spike`, `damped_newton_high_omega_spike`, `hidden_markov_eta_search_spike` | conditional eta Hessian | 4, 6, 2 | no |

## 4. Q2: cross-block curvature on and off

| fixture | `rtr` iterations | masked iterations | same point? |
|---|---:|---:|---|
| issue21_six_subject_iv | 15 | 16 | yes (8e-14) |
| tier1_well_conditioned | 10 | 11 | yes |
| mixed_domain_chart | 6 | 7 | yes |
| near_singular_omega | 10 | 11 | yes |
| tier4_moderate | 40 (collapsed) | 50 (collapsed) | no: masked stalls 0.94 nats lower; neither point is stationary (§3a) |
| tier6_generic_ode_nonlinear | 65 | 36 | yes (8e-7) |

| coupling of the exact IFT Hessian, issue #21's fixture | at the start | at the RTR optimum |
|---|---:|---:|
| `‖H_offdiag‖_F / ‖H_blockdiag‖_F` | 0.858 | 0.003 |
| cosine between full and block-diagonal Newton directions | 0.867 | 1.000 |

![cross-block coupling](assets/cross_block_coupling.png)

The coupling is genuinely large where a fit starts and vanishes at the optimum; on the
closed-form fixtures the trust region absorbs it for the price of one iteration, and on Tier 6
the *masked* model took fewer iterations (36 vs. 65; on Tier 4 both stall, §3a). Issue #21's
premise that block-diagonal curvature forces a zig-zag is not what these fixtures show; the
exact cross blocks are not what makes RTR slow on Tier 6 — the mode searches and the
fourth-order closure it pays per iteration are.

## 5. Scope limits, and the next round in order

Steps 1–4 above are done, step 4 now confirmed at full scale; what remains: step 5 (the
`OptimizerKind` production question, now unblocked but not started) and no occasion-level fixture
(the IOV substrate is `validation/iov_fitting/`). The next round, in the order the evidence argues
for:

1. **Done: the log-determinant curvature in the Laplace-merit model** (`LogDetCurvature::Exact`,
   `subject_half_logdet_jet_at`). Terminal convergence is quadratic on both tail fixtures
   (136 → 26, 189 → 72 iterations, same fixed points; unchanged elsewhere). Cost of the
   Hessian-graded fourth-order pass per subject per trial, measured: Tier 6 `generic_ode`
   418 → 1005 ms per fit (12 trials; still 10× under RTR's 10.1 s), Tier 4 (`D = 13`)
   3.3 → 11.3 s per fit (155 ms per trial against 17 ms). The remaining Tier 4 iterations are
   step control, not curvature (§3).
2. **Done, and it decides: the per-subject SR1 secant of the log-determinant blocks**
   (`LogDetCurvature::Secant`, `J`'s Hessian exact) matches the exact model's iteration count on
   all six fixtures at the curvature-free cost (Tier 6 380 vs. 804 ms; Tier 4 1.0 vs. 10.7 s).
   The secant is the default curvature for (3) and (4); `Exact` stays as the reference model.
3. **Done, and mixed: a Steihaug–Toint trust region on the joint step** (tCG against the arrow
   operator, one `q x q` solve per subject in the preconditioner, `fit_rtr`'s own radius rule)
   converges to the same fixed points as Levenberg–Marquardt everywhere it converges, at more
   iterations (tCG's forcing rule is genuinely more conservative). Its actual win is Tier 6's
   zero-initialization case: round 1's 200-iteration run to a gradient norm of 7e11 becomes an
   honest `TrustRegionCollapsed` after 60. Its actual loss is `tier4_moderate` from the
   conditional modes, where it does not confirm convergence in 200 iterations (gradient
   oscillating 0.9–5.4, not diverging) though the same fixture converges cleanly from zero. The
   robustness story is therefore initialization-dependent, not uniformly better than LM — worth
   knowing before (4), not blocking it, since LM/secant already reaches every fixed point.
4. **Done, at both smoke and full scale.** `--population-optimizer joint-simultaneous` (§6):
   Tiers 0/1/6 match RTR bit-for-bit on bias and coverage at n = 500/500/30. Tier 2's gap is
   confirmed real at n = 500 (72/500 non-converged, systematically low coverage across every
   parameter), not the smoke run's Monte Carlo noise. `TrustRegion` (not step 3's
   `LevenbergMarquardt`) is the harness default: measured 2/20 Tier 2 failures under
   Levenberg-Marquardt against 0/20 under the trust region at smoke scale, the reverse ranking
   from `tier4_moderate` above.
5. **The production question, now unblocked — not started.** Tier 2's gap answers (4)'s open
   question: it is a real convergence-budget property of the method on that fixture, not noise.
   An `OptimizerKind` variant with mode initialization built in should not become a default
   without first addressing Tier 2's convergence budget (a larger iteration cap, a better `eta`
   predictor, or accepting `Rtr` as the sole production path for that regime) — this is a decision
   for whoever picks up step 5, informed by the full-scale numbers in §6, not resolved here.
   (`fit_rtr`'s ungated plateau convergence, the side discovery, is fixed as #178.)
6. **Only after (1)–(4), the occasion-level version**: the joint row band already exists
   (`conditional_nll_occasion_aware_joint_gradient_hessian`), but the Laplace-at-η merit needs
   third-order occasion derivatives that do not yet exist — issue #52 Stage 4's Research
   Question A is the same gap seen from the other side.

## 6. Monte Carlo on the calibration ladder (issue #21 round 2, step 4)

**Method.** `crates/mantra-fit/examples/calibration_ladder.rs --population-optimizer
joint-simultaneous` routes `validation/calibration_ladder`'s own Tier 0/1/2/6 fixtures through
`fit_joint_simultaneous_experimental` instead of `Rtr`, at the ladder's own tolerances (250
iterations, `objective_tolerance = 1e-9`) and the same `--seed`, so replicate `i` of tier `t` is
fit to the *identical* simulated dataset as the paired `Rtr` run (the keyed-ChaCha8 stream is
salted by the per-tier `run_id`, not the population optimizer). The configuration is the
Laplace-at-current-eta merit, `eta` initialized at the conditional modes, and the SR1 secant
log-determinant curvature (step 2's winner). Its own re-evaluation as an ordinary `FitResult`
(`JointSimultaneousResult::fit`, built via `finalize_result` at the joint method's final theta)
lets `estimate_parameter_uncertainty` and the ladder's existing bias/coverage machinery run
unchanged. Paired analysis: `validation/scripts/compare_calibration_ladder_arms.py`. Both the
**smoke** slice (20 replicates/tier, 5 for Tier 6) and the **full** slice (500/500/500/30,
`just calibration-ladder-joint-simultaneous`, hours) have now been run, same seed (20260910) as
their paired `Rtr` arms.

**Step control default: `TrustRegion`, not step 3's `LevenbergMarquardt` — reversed by this
round's own evidence.** At smoke scale, Levenberg–Marquardt fails **2/20 Tier 2 replicates
outright** (`the damped joint Hessian is not numerically positive definite at any damping up to
1e12`); the trust region completes all 20. This is the opposite ranking from
`validation/optimizer_scaling`'s Tier 4 fixture (§5 item 3, `D = 13` mammillary, not a ladder
tier), where the trust region failed to confirm convergence while Levenberg–Marquardt reached the
fixed point cleanly. Neither control dominates the other in general; `TrustRegion` is the
harness's default because it is strictly better on *these* tiers, measured, not asserted.

**Results (smoke, n = 20/20/20/5).**

| tier | arm | converged | mean wall | mean outer it. |
|---|---|---:|---:|---:|
| 0 (`tier0_normal_intercept`) | `rtr` | 20/20 | 226 ms | 9.0 |
| | `joint_simultaneous` | 20/20 | 92 ms | 9.3 |
| 1 (`tier1_1cmt_iv_rich`) | `rtr` | 20/20 | 182 ms | 10.8 |
| | `joint_simultaneous` | 20/20 | 149 ms | 11.8 |
| 2 (`tier2_1cmt_oral_sparse`) | `rtr` | 20/20 | 226 ms | 12.7 |
| | `joint_simultaneous` | **17/20** | 196 ms | **41.1** |
| 6 (`tier6_mm_oral_sparse`) | `rtr` | 5/5 | 7089 ms | 32.4 |
| | `joint_simultaneous` | 5/5 | **949 ms** | 25.8 |

- **Tiers 0, 1, 6: the joint arm matches RTR to near machine precision, every replicate.**
  Estimates agree to `< 6e-4` absolute on every parameter of every paired replicate (Tier 0:
  `< 1e-6`), objective gaps `1e-6`–`1e-5` nats, identical mean-absolute-bias tables
  parameter-for-parameter (e.g. Tier 1: `omega_variance[ETA_CL]` 25.11% both arms). Tier 6's
  wall time drops **7.5×** at Monte Carlo scale (949 ms vs. 7089 ms/replicate), consistent with
  the single-fixture spike's 28× on the harder nonlinear fixture there.
- **Tier 2: a genuine convergence-budget gap, not an estimator-bias one.** The three replicates
  (0, 6, 8) where the joint arm's outer loop does not confirm convergence within 250 iterations
  are exactly the replicates with large disagreement — objective gaps of 23.8, 1.8, and 0.28 nats
  and `V` off by up to 4.6, against sub-0.1-nat gaps and sub-0.06 differences on every converged
  replicate. This is the tCG forcing rule needing far more outer iterations on some Tier 2
  datasets than others (27–159 against a converged replicate's 26–27), not a different fixed
  point: the two converged-on-both-arms rows in the table above (replicates 5, 10) agree with RTR
  as tightly as Tiers 0/1/6 do. The mean-absolute-bias table is inflated by exactly these three
  points (e.g. `omega_covariance[ETA_V,ETA_CL]` mean |bias| 26.3% → 33.1%); a bias claim from this
  smoke slice would be premature either way.
- **One coverage check fails, at the edge, at n = 20.** `CL`'s empirical 95% coverage on Tier 2 is
  17/20 (0.85) against RTR's own 18/20 (0.90) on the identical replicates; the Wilson interval
  `[0.640, 0.948]` just misses containing the nominal 0.95.
  `verify_calibration_ladder.py --report calibration_ladder_joint_simultaneous_smoke.json`
  reports this honestly as a failing check (`tier2_coverage_wilson_ci_contains_nominal_CL`) rather
  than being silently passed — n = 20 is exactly the regime this check is built to be permissive
  at, not immune to a single unlucky miss, and three of the twenty replicates are the
  non-converged points above. Whether this is Monte Carlo noise or a real coverage cost of the
  fixed point is the question the full 500-replicate run answers; this round does not resolve it.
- **`eta`-displacement from the conditional modes** on the converged Tier 2 replicates is
  `0.03`–`0.07` (`final_eta_distance_to_modes`), consistent with the single-fixture spike's
  1e-4–5e-3 on closed-form fixtures — an order of magnitude larger here, plausibly because these
  are the replicates nearest the non-converged ones' basin, not yet measured independently.

**Results (full scale, n = 500/500/500/30), settling the open question above.**

| tier | arm | converged | mean wall | mean outer it. |
|---|---|---:|---:|---:|
| 0 (`tier0_normal_intercept`) | `rtr` | 500/500 | 184 ms | 8.8 |
| | `joint_simultaneous` | 500/500 | 94 ms | 9.2 |
| 1 (`tier1_1cmt_iv_rich`) | `rtr` | 500/500 | 178 ms | 10.8 |
| | `joint_simultaneous` | 500/500 | 159 ms | 11.7 |
| 2 (`tier2_1cmt_oral_sparse`) | `rtr` | 489/500 | 222 ms | 14.6 |
| | `joint_simultaneous` | **428/500** | 215 ms | **47.9** |
| 6 (`tier6_mm_oral_sparse`) | `rtr` | 29/30 | 6272 ms | 32.5 |
| | `joint_simultaneous` | 29/30 | **1016 ms** | 30.1 |

- **Tiers 0, 1, 6 confirm the smoke result exactly.** Mean-absolute-relative-bias and 95%
  Wilson-interval coverage match RTR's own full-scale numbers to the digits reported on every
  parameter (e.g. Tier 1 `CL` bias 4.77% both arms, coverage 479/500 both arms) — including the
  handful of pre-existing Tier 0/Tier 1 coverage misses already present in RTR's own full-scale
  run (`calibration_ladder_verification_full.json`), which are a shared, paired-seed artifact of
  the ladder's own methodology, not new. Tier 6 wall time is 4.2× faster (1016 vs. 6272
  ms/replicate) — less than the smoke slice's 7.5×, consistent with the full run's 30 (not 5)
  Tier 6 replicates sampling the nonlinear fixture's cost distribution more completely.
- **Tier 2's gap is real, not Monte Carlo noise.** The joint arm confirms convergence on 428/500
  replicates against RTR's 489/500 (85.6% vs. 97.8%), at nearly 3.3× the mean outer-iteration
  count (47.9 vs. 14.6). Coverage is systematically lower across every one of Tier 2's eight
  parameters, not concentrated in one — e.g. `CL` 446/500 vs. RTR's 464/500, `V` 451/500 vs.
  469/500, `omega_covariance[ETA_V,ETA_CL]` 443/500 vs. 468/500 — and `verify_calibration_ladder.py
  --mode full` on the joint arm's report fails 6 of Tier 2's 8 coverage gates outright (RTR's own
  full-scale run fails 2). Mean-absolute-relative bias is also slightly worse on the joint arm for
  most Tier 2 parameters (e.g. `omega_covariance[ETA_V,ETA_CL]` 34.99% vs. RTR's 30.19%), though
  more of that lands inside the non-converged replicates than a converged-fixed-point difference.
  Full data: `validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_full.json`,
  `..._full_verification_full.json`, `joint_simultaneous_comparison_full.json`.

**What this settles, for issue #21's decision:** Tier 2's convergence-budget gap and coverage
miss are a real property of the method at the ladder's 250-iteration cap, not smoke-scale noise —
step 5's `OptimizerKind` variant should not become a default production path without first
addressing it (larger iteration budget for the joint arm, a better `eta` predictor to shorten the
tCG forcing-rule tail, or accepting `Rtr` as the sole production path for Tier 2's regime). The
`eta`-displacement question from round 1 (README top, "1e-4–5e-3 here") remains confirmed
negligible on three of four tiers and open on Tier 2's harder replicates.

## 7. Round 2's own coverage gap: closed

A same-day follow-up to step 4 flagged that every `generic_ode` fixture used in this study
(here and in `population_conditional_nll_closure.rs`'s `logdet_fixtures()`) has exactly one
random effect, so `subject_half_logdet_jet_at`'s cross-eta block (`eta_hessian[k][l]`, `k != l`)
was checked against finite differences only on closed-form kernels — never together with
adaptive-solver (ODE) sensitivities, the regime nonlinear PK models with correlated IIV actually
exercise. Closed by adding `fixtures/two_compartment_iv_bolus_correlated_etas.model.json` (the
same two-compartment IV bolus dynamics, with a second lognormal random effect on `V1` correlated
with `ETA_CL` at 0.4) to `logdet_fixtures()`. Both finite-difference oracles pass, including the
one that exercises the cross-eta block directly; the new fixture needed its own (still tight,
5e-5 vs. the existing single-eta fixture's 1e-5) tolerance in the gradient-vs-value-FD check,
justified by a step-size scaling probe showing the residual discrepancy is non-monotonic in `h` —
the signature of adaptive-solver noise, not FD truncation or a formula error.

Not yet wired into this file's `build_fixtures`: the new model's companion events file has only
one subject, and a 2x2 correlated Omega needs at least 3 free log-Cholesky coordinates' worth of
subjects to be population-identifiable (`fit_rtr` fails outright with exactly that validation
error against it). Adding it here needs a freshly simulated multi-subject dataset
(`build_tier6_fixture`'s pattern), not a reuse of the single-subject events file — left as a
follow-up, since the unit-test coverage above is the issue-tracked gap.

## 8. Exposing the joint optimizer's remaining knobs, and a smoke-scale sweep (issue #21 round 2, step 5 prep)

**Method.** §6 left step 5 (an `OptimizerKind` variant exposing this optimizer in production)
blocked on whether Tier 2's convergence-budget gap is intrinsic to the method or an artifact of
round 2's own hardcoded knob choices. Two of `JointSimultaneousConfig`'s four knobs were still
hardcoded in the calibration-ladder harness rather than exposed at the CLI: `logdet_curvature`
(fixed at `Secant`) and `eta_initialization` (fixed at `ConditionalModes`). Both are now flags —
`--logdet-curvature secant|exact` and `--eta-initialization conditional-modes|zero` — defaulting to
round 2's own choices, so every prior invocation still reproduces byte-for-byte. `merit` stays
hardcoded at `LaplaceAtCurrentEta` (`JointPenalized` is already established as biased everywhere).

This section sweeps all 2×2×2 = 8 combinations of `{step_control} × {logdet_curvature} ×
{eta_initialization}` at smoke scale (n = 20/20/20/5, seed 20260910, same RTR baseline as §6:
`calibration_ladder_smoke.json`, 20/20 converged, 12.7 mean outer iterations on Tier 2), to see
whether any combination closes Tier 2's gap before step 5 is picked up. Only Tier 2 is examined —
Tiers 0/1/6 already match RTR regardless of these knobs (§6). Promotion bar, fixed before running
the sweep: a combination is worth a full-scale (n = 500) confirmation if it reaches **convergence
≥ 19/20 or all 8 of Tier 2's coverage gates pass** at smoke scale.

**A correction to how `compare_calibration_ladder_arms.py`'s `coverage_95`/`convergence_rate`
fields read for an arm with `fit_error` records.** Levenberg–Marquardt's outright numerical
failures (`the damped joint Hessian is not positive definite at any damping up to 1e12`, §5 item 4)
produce `status: "fit_error"` replicate records with no `per_parameter` block at all. The compare
script excludes those records from `coverage_95`'s denominator entirely rather than counting them
as uncovered — so its own printed numbers for an LM arm look artificially clean (e.g.
`lm_secant_cm` reports all 8 of Tier 2's coverage gates passing on a reduced n = 18). That
contradicts AGENTS.md's invariant that estimator failures stay in denominators rather than being
filtered out: a replicate that produced no estimate at all cannot be credited as "covered." The
table below instead reports **honest** figures recomputed directly from each arm's raw
per-replicate report, treating every `fit_error` record as an uncovered miss on every parameter and
as a non-convergence in the overall count. (This denominator handling in
`compare_calibration_ladder_arms.py` itself is a separate, pre-existing gap in the comparison
tooling, not a joint-optimizer defect — worth its own fix, tracked separately from this sweep.)

**Results (smoke, n = 20/20/20/5), honest accounting.**

| step control | logdet curvature | eta init | fit errors | converged/20 | mean outer it.\* | coverage gates passing/8 |
|---|---|---|---:|---:|---:|---:|
| trust-region (default) | secant (default) | conditional-modes (default) | 0/20 | 17/20 | 41.1 | 6/8 |
| trust-region | secant | zero | 0/20 | 17/20 | 49.2 | 6/8 |
| trust-region | exact | conditional-modes | 0/20 | 17/20 | 42.1 | 6/8 |
| trust-region | exact | zero | 0/20 | **16/20** | **54.9** | **3/8** |
| levenberg-marquardt | secant | conditional-modes | **2/20** | 17/20 | 40.9 | 3/8 |
| levenberg-marquardt | secant | zero | **3/20** | 17/20 | 33.4 | **0/8** |
| levenberg-marquardt | exact | conditional-modes | **2/20** | 17/20 | 23.8 | 3/8 |
| levenberg-marquardt | exact | zero | **3/20** | 17/20 | 13.6 | **0/8** |

\*Mean outer iterations among replicates that actually completed (excludes `fit_error` records,
which have no iteration count).

- **No combination crosses the promotion bar.** The best overall convergence is 17/20 (seven of the
  eight combinations, including the default); the best honest coverage is 6/8 (three
  `trust-region` combinations). Neither reaches 19/20 converged or 8/8 coverage. Tier 2's
  convergence-budget gap is not an artifact of `logdet_curvature` or `eta_initialization` — it
  persists identically under every choice of either knob.
- **`Levenberg-Marquardt`'s hard-failure rate (2-3/20) is a property of step control, not curvature
  or eta initialization**, confirmed across all four `logdet_curvature`/`eta_initialization`
  pairings — consistent with §5 item 4's original finding. Once its `fit_error` replicates are
  honestly counted as uncovered rather than excluded, `Levenberg-Marquardt` has the *worst*
  coverage of all eight combinations (0/8 or 3/8), not the best — the opposite of what
  `compare_calibration_ladder_arms.py`'s own unadjusted output would suggest for this arm.
- **`trust-region` + `exact` + `zero` is measurably worse than the default on every axis** — fewest
  converged (16/20), most iterations (54.9), highest wall time (373 ms vs. the default's 199 ms),
  and worst `trust-region` coverage (3/8) — an interaction between zero-initialization and the
  exact curvature model's extra cost worth avoiding, not a candidate for anything.
- **`trust-region` + `secant` + `zero` and `trust-region` + `exact` + `conditional-modes` match the
  default's coverage (6/8) and overall convergence (17/20)** but at higher cost (49.2 and 42.1
  mean outer iterations vs. the default's 41.1, and `exact`'s per-trial Hessian pass raises wall
  time to 324 ms vs. 199 ms) — no improvement, just different failing parameters at the same rate.
- Mean-absolute-relative bias is similar across all eight combinations (worst parameter always
  `omega_covariance[ETA_V,ETA_CL]`, 25-35%, inflated by the same non-converged/failed replicates
  §6 already attributed this to) — bias is not a differentiator among these knobs either.

**What this settles, for issue #21's decision:** neither `logdet_curvature` nor `eta_initialization`
closes Tier 2's convergence-budget gap, at any of the four combinations tested against either step
control. The gap is a property of the joint-simultaneous method and/or its step control on this
fixture, not a hyperparameter artifact of round 2's specific choices — round 2's default
(`TrustRegion` + `Secant` + `ConditionalModes`) remains the best-supported configuration among the
eight tested, and no combination here crosses the promotion bar, so **no full-scale confirmation
run is warranted from this sweep** (unlike §6, where the smoke-scale signal was confirmed, not
ruled out, at n = 500). Step 5's `OptimizerKind` production decision (§5 item 5) remains exactly as
open as §6 left it — a larger iteration cap, a better `eta` predictor, or accepting `Rtr` as the
sole production path for Tier 2's regime are still the live options, now with two more ruled-out
avenues on record.

## 9. An information-geometry candidate for Tier 2: a Schur-corrected trust-region metric — measured, and it does not help

**Motivation.** §8 ruled out `logdet_curvature`/`eta_initialization`, leaving the trust-region
step's own preconditioner as the remaining unexamined piece. `BlockJacobiMetric`
(`crates/mantra-fit/src/joint_simultaneous.rs`), the metric `JointStepControl::TrustRegion`'s
Steihaug-Toint tCG solve is preconditioned with, sums each subject's `theta`-`theta` block and
factors each subject's `eta`-`eta` block completely independently — the `theta`-`eta` coupling
block (`cross`) is never read by this metric at all, even though the arrow operator it
preconditions uses it fully. Tier 2 has a real correlated `Omega` (`omega_covariance[ETA_V,ETA_CL]`
carries the worst bias of any Tier 2 parameter across every §8 combination, 25-35%), so a metric
blind to that coupling is a plausible, information-geometry-motivated culprit: `arrow_step`'s
`LevenbergMarquardt` path already computes the *exact* Schur complement of this coupling every
iteration (`schur = theta_hessian − cross · eta_hessian⁻¹ · crossᵀ`) — the marginal curvature in
`theta` after eliminating `eta`'s local curvature, the same object RTR computes exactly via a full
IFT mode re-solve. `BlockJacobiMetric` was simply missing the equivalent correction.

**Implementation.** A new `TrustRegionMetric` enum (`BlockJacobi` — round 2's default, unchanged;
`SchurCorrected` — the theta-theta block corrected to the block's Schur complement, mirroring
`arrow_step`'s exact correction, applied to the metric instead of the step) is now a
`JointSimultaneousConfig` field, exposed via `--trust-region-metric block-jacobi|schur-corrected`
in the calibration-ladder harness, defaulting to `block-jacobi` (every existing invocation still
reproduces byte-for-byte). Each subject's `eta`-`eta` block is left untouched — correcting it too
would need a block-triangular/constraint preconditioner (MINRES/GMRES), not Steihaug-Toint CG.

**Result: measured, and it does not help.** A targeted unit test
(`joint_simultaneous::tests::schur_corrected_trust_region_metric_on_tier2_known_slow_replicates`)
reproduces round 2's exact smoke-scale ChaCha8 stream (seed 20260910) and compares both metrics on
Tier 2's known-slow replicates (0, 6, 8 — did not confirm convergence within 250 iterations) and
known-converged controls (5, 10), before running anything at Monte Carlo scale:

| replicate | block_jacobi it. (converged) | schur_corrected it. (converged) |
|---|---:|---:|
| 0 | 86 (false) | 250 (false) |
| 6 | 142 (false) | 166 (false) |
| 8 | 158 (false) | 250 (false) |
| 5 | 26 (true) | 42 (true) |
| 10 | 25 (true) | 27 (true) |

`SchurCorrected` needs equal or *more* outer iterations than `BlockJacobi` on every single
replicate tested, including both known-converged controls — no case improves, and none of the
three known-slow replicates newly converges. Where both converge, the fixed point is confirmed
unchanged (merit values agree to within 1e-4), so the implementation itself is correct — it simply
doesn't help. Floor damping is not uniformly worse for `SchurCorrected` (lower on replicate 8,
higher on 0/5/10 — both metrics already need extreme damping, 1e12-1e31, at this fixture's hardest
points), so heavy-damping degradation alone doesn't explain the result.

**Why, plausibly (not confirmed further):** the Schur complement is exact marginal curvature only
when `eta` sits at its conditional mode — that's what makes it a true Schur complement in the first
place. `LaplaceAtCurrentEta`'s entire premise is that `eta` does *not* re-converge every trial, so
this correction is formed off-mode, where it is not the marginal curvature and can inject a
misleading preconditioning direction rather than a helpful one. `arrow_step` uses the identical
formula safely because it only ever uses it to solve for the exact step directly — a locally wrong
curvature estimate there is corrected by that direct solve itself, not compounded across many tCG
iterations the way an off-mode preconditioner's error can be.

**What this settles:** the information-geometry-first hypothesis for Tier 2 — that the trust-region
metric's missing coupling term is the cause — is ruled out by direct measurement, cheaply, before
any smoke-scale sweep was run (per §8's own promotion-bar discipline). `TrustRegionMetric` and its
`SchurCorrected` variant are kept in the codebase, tested, and documented as a negative result —
not promoted to a default or a production candidate. Step 5's `OptimizerKind` decision remains
exactly as open as §8 left it: a larger iteration cap, a better `eta` predictor, or accepting `Rtr`
as the sole production path for Tier 2's regime.

## 10. Why Tier 2 specifically: an eta runaway in a near-flat direction, found by comparing against RTR's own failures

**Motivation.** §§8-9 ruled out two candidate fixes without establishing *why* Tier 2 is the one
tier where the joint step's convergence budget breaks down. RTR itself is not 100% converged on
Tier 2 either (489/500 full-scale) — its own failures are a control worth comparing against, not
just a baseline to beat. Cross-referencing the full-scale (n=500) reports
(`calibration_ladder_full.json` for RTR, `calibration_ladder_joint_simultaneous_full.json` for the
joint step) replicate-by-replicate: RTR fails on 11/500, the joint step on 72/500, and **only 3
replicates (101, 375, 446) fail under both** — 69 of the joint step's 72 failures converge fine
under RTR, and 8 of RTR's 11 converge fine under the joint step. So the bulk of the gap is a
joint-specific mechanism, not "Tier 2 datasets are objectively hard for any optimizer." Separately,
Tier 2 is the only ladder tier combining two correlated random effects
(`omega_covariance[ETA_CL,ETA_V]` correlation 0.5) with sparse per-subject sampling (3
observations/subject); Tier 1 shares the identical two-eta structure and marginal variances but is
richly sampled (12 obs/subject) with zero correlation, and matches RTR bit-for-bit; Tier 6 is
sparse but has only one random effect. Neither factor is tested alone anywhere else in the ladder.

**Method.** A new diagnostic test
(`joint_simultaneous::tests::joint_specific_tier2_failures_show_whether_eta_stays_off_mode_through_rejected_steps`)
runs the joint step's actual default configuration (`BlockJacobi`/`TrustRegion`/`Secant`/
`ConditionalModes`) on the full-scale (n=500, seed 20260910) Tier 2 stream, on: five joint-only
failures (converge under RTR, fail under the joint step: 0, 6, 23, 40, 90), one RTR-shared failure
as a contrast case (101), and two known-converged controls (5, 10). No library code changed —
`JointSimultaneousResult` already returns `iterations: Vec<FitIteration>` (objective,
`trust_region_radius`, `rejection_reason` per outer step) and `eta_gradient_norms: Vec<f64>` (the
max per-subject eta gradient norm per outer step — a free proxy for distance from the conditional
mode, since the profile likelihood's eta-gradient is exactly zero at the mode).

**Result.** All six failures (five joint-only, plus the RTR-shared replicate 101) show the *same*
signature, absent from both converged controls:

1. The fit descends normally for the first ~10-15 outer iterations (accepted steps, `rejection:
   None`, objective dropping steadily) — no sign of trouble.
2. At one specific accepted step, `eta_gradient_norms` jumps by 1-2 orders of magnitude in a single
   iteration, while the objective itself barely moves. Replicate 0's iteration 11 is a clean
   example: an accepted step (`rejection: None`) takes the objective from 104.49 → 103.26 (a real,
   modest improvement — this step legitimately passes the `rho > 1e-4` acceptance test) while
   `eta_gradient_norms` jumps from 95.1 to 1443.6 in that same step. The step improves the merit
   in aggregate while simultaneously overshooting badly along some subject's near-flat eta
   direction.
3. From that point on, `eta_gradient_norms` climbs geometrically for dozens more iterations —
   replicate 6 reaches ~5e15 before saturating (float range, not a meaningful physical value) — all
   the while the objective is completely frozen (`103.260855`... unchanged for the rest of
   replicate 0's run) and every candidate is rejected (`PoorModelAgreement`).
4. The trust-region radius, having nothing else to do once every candidate fails the model-quality
   check, halves every iteration until it hits the floor (`delta_min ≈ 1e-12`), and the run ends in
   `TrustRegionCollapsed` — every one of the six failing replicates ends exactly this way.

The two converged controls (5, 10) show no such jump: `eta_gradient_norms` decays smoothly and
monotonically from single digits/tens down to `<0.001` as the fit converges.

**Why, as directly observed (not further confirmed beyond these seven replicates):** a single
accepted step drives some subject's eta far along a direction the local quadratic model treats as
still improving the merit, but which is a near-flat/poorly-curved direction of that subject's true
conditional likelihood — consistent with Tier 2's structural combination of correlated omega and
only 3 observations/subject, which together can leave a particular linear combination of
`(eta_CL, eta_V)` weakly identified for an unlucky subject. Once that subject's eta has overshot
into that badly-scaled regime, the local quadratic model built there is so poor that essentially no
further candidate passes the aggregate, scalar `rho > 1e-4` test — the acceptance rule looks only
at total merit change, not at whether an individual block's step size is sane, so it cannot catch
the bad step at the moment it happens; it can only watch every subsequent trial fail. The trust
region then has no way to *undo* the accepted overshoot, only to shrink around it, which is
mechanically why it collapses rather than recovers. RTR does not share this exact fragility because
it fully re-solves each subject's eta to its own conditional mode every trial (bounded by its own
Newton/line-search machinery) rather than carrying a single joint iterate across trials; RTR's own
Tier 2 failures (the 3-way overlap: 101, 375, 446) are a different, rarer phenomenon — datasets hard
enough that even a from-scratch per-trial mode re-solve struggles.

**What this settles:** this identifies a specific, verifiable mechanism — an unchecked
per-subject eta overshoot into a near-flat curvature direction, permitted because step acceptance
is judged only in aggregate — rather than a generic "off-mode quadratic models are imprecise"
story. It is consistent with, and sharper than, §9's correlated-omega motivation: the failure isn't
that the trust-region metric ignores the `theta`-`eta` coupling (§9's hypothesis, measured and
ruled out), but that nothing checks whether an *accepted* step is sane at the per-subject level
before committing to it. This was confirmed-or-denied only, per scope — no fix is designed or
implemented here. It does narrow the field for step 5's `OptimizerKind` decision: a fix would need
to guard step acceptance (or the step itself) at the per-subject/per-block level, not just refine
the aggregate trust-region metric or curvature model, which is a different kind of change than
anything tried in §§8-9.

## 11. A per-subject step-sanity safeguard: prevents the runaway, does not by itself recover convergence

**Motivation.** §10 diagnosed the mechanism but explicitly did not attempt a fix. The user asked for
a fix hypothesis built from that diagnosis, prioritizing a robust joint method over a merit- or
metric-only patch, and noted a preference for one that would generalize to the per-subject
conditional-mode search too if that came naturally. MANTRA had already solved almost exactly this
class of failure once before, in that single-subject setting: `crates/mantra-engine/src/lib.rs`'s
`trust_region_eta_search`/`damped_newton_eta_search` (used by `Rtr`'s own per-subject mode search)
compute their accept/reject `rho` from that *one subject's own* predicted-vs-actual reduction — never
a population aggregate — and independently cap the raw step length (`DAMPED_NEWTON_RADIUS_MIN/MAX =
1e-12/100.0`), added for issue #150's own single-subject version of this exact pathology ("a full,
undamped-enough Newton direction can still satisfy Armijo while jumping many units past the true
mode"). This is *why* RTR itself never exhibits the joint method's bug: it never carries `eta` as
shared iteration state to begin with.

**Implementation.** A new `PerSubjectSafeguard` (`Disabled`/`Enabled`, default `Disabled`,
`crates/mantra-fit/src/joint_simultaneous.rs`) adds two mechanisms to `JointStepControl::TrustRegion`
(and, since both live in code shared by both step-control arms, `LevenbergMarquardt` picks up the
step cap too, for free):

1. **A per-subject step-length cap** (`clip_subject_eta_step`, `PER_SUBJECT_ETA_STEP_CAP = 100.0`,
   the same bound as `mantra-engine`'s): after the joint step is solved (`trust_region_step`/
   `arrow_step`), any subject whose own raw Euclidean eta-step norm exceeds the cap is rescaled down
   to it, direction preserved, before the candidate is even evaluated.
2. **A per-subject acceptance backstop**: a candidate is rejected — via a new
   `IterationRejectionReason::SubjectStepDisagreement`, with `rho` left `None` so a step judged
   unsafe can never grow the trust-region radius — if any subject's own eta gradient norm at the
   candidate exceeds `ETA_GRADIENT_CEILING = 200.0` and is no smaller than it already was (a
   ratchet: escalation is blocked, but a step that reduces an already-large gradient toward the mode
   is always still allowed, so the safeguard cannot itself strand the fit at a point it has no legal
   move out of).

Two earlier, discarded designs are worth recording since they measurably didn't work, per this
project's own honesty discipline: (a) gating on a per-subject *merit* regression (rather than
gradient) misses the mechanism almost by construction — the runaway direction is near-flat, so the
subject's own merit barely changes even as its gradient explodes (measured: caught only 2/5 known
joint-only failures); (b) gating on a single-step *relative* gradient-growth factor (e.g. "5x larger
than last step") also fails, because on some replicates the divergence is a slow geometric walk
where each individual accepted step only grows by a modest 1.5-5x, compounding over dozens of
iterations into the same astronomical values without any single step ever tripping a relative
threshold (measured directly on replicates 6/23/90). Only a flat, absolute ceiling on the gradient
itself reliably catches both patterns.

**Result: it works as a safety property, not as a fix.** Two new tests
(`joint_simultaneous::tests::per_subject_safeguard_prevents_tier2_replicate_0_runaway` and
`per_subject_safeguard_bounds_joint_only_tier2_failures_without_regressing_controls`) check this on
the full-scale (n=500, seed 20260910) known joint-only failures (0, 6, 23, 40, 90 — converge under
RTR, fail under the joint step), the RTR-shared failure (101), and the known-converged controls (5,
10):

| replicate | disabled: max eta grad | disabled: outcome | enabled: max eta grad | enabled: outcome |
|---|---:|---|---:|---|
| 0 | 1443.6+ (grows to 1e14+ over the run) | fails, `TrustRegionCollapsed` | 139.1 (bounded) | fails, but **no longer collapses** — runs the full 250-iteration budget instead |
| 6 | grows to ~5e15 | fails, `TrustRegionCollapsed` | 200.0 (bounded, at the ceiling) | fails, `TrustRegionCollapsed` |
| 23 | grows to ~1e16 | fails, `TrustRegionCollapsed` | 200.0 (bounded) | fails, `TrustRegionCollapsed` |
| 40 | grows to ~1e14 | fails, `TrustRegionCollapsed` | 200.0 (bounded) | fails, `TrustRegionCollapsed` |
| 90 | grows to ~1e16 | fails, `TrustRegionCollapsed` | 200.0 (bounded) | fails, `TrustRegionCollapsed` |
| 5 (control) | decays to <0.001 | converges | decays to <0.001 | converges, same fixed point (within `1e-4`) |
| 10 (control) | decays to <0.001 | converges | decays to <0.001 | converges, same fixed point (within `1e-4`) |

Every tested replicate's `eta_gradient_norms` now stays bounded at or under the 200.0 ceiling —
**zero exceptions across every replicate tested, where the disabled baseline reached values up to
`~1e16`** — and the two known-converged controls are provably unaffected (identical fixed point).
That is the safeguard's actual, verified contribution: a joint fit that fails now fails with sane,
bounded internal state (no risk of propagating non-physical `eta` values of magnitude `1e14+` into
downstream consumers — uncertainty estimation, coverage calculations, reports), not a numerical
catastrophe. Only replicate 0 additionally avoids `TrustRegionCollapsed` outright; the other four
still end in collapse once a subject's own gradient reaches the ceiling and no further corrective
step can be found — the fit is stuck at a boundary, not making progress, but it no longer produces
nonsense while stuck.

**Why it doesn't recover full convergence:** once a subject's own gradient is at the ceiling, *any*
proposed correction that would reduce it apparently also fails the ordinary aggregate `rho` test (or
none is found before the trust-region radius exhausts its bounded reset budget) — the safeguard
prevents the fit from making the specific mistake that leads to numerical blowup, but it does not
supply an alternative, *good* direction out of the underlying near-singular curvature Tier 2's
sparse-plus-correlated geometry creates for that subject. That remains open.

**What this settles:** the diagnosis in §10 is now backed by a concrete, measured mitigation for its
worst consequence (unbounded numerical divergence), landed as `PerSubjectSafeguard::Enabled`
(opt-in, default `Disabled`, so every existing invocation reproduces byte-for-byte) — a genuine
robustness improvement for any caller of the joint method, independent of whether it is ever chosen
as a production default. It is not a fix for Tier 2's convergence gap itself: step 5's `OptimizerKind`
decision remains exactly where §8 left it — a larger iteration cap, a better `eta` predictor, or
accepting `Rtr` as the sole production path for Tier 2's regime — now informed by the fact that
whichever of those is pursued, the joint method's failure mode in the meantime is bounded and safe,
not catastrophic.

## 12. Ship as opt-in `OptimizerKind::JointSimultaneous`; deciding `PerSubjectSafeguard`'s default

**Motivation.** §11 left `PerSubjectSafeguard`'s production default undecided pending a
smoke-scale `{step_control} x {per_subject_safeguard}` sweep against §8's promotion bar
(convergence ≥19/20, or all 8 of Tier 2's coverage gates pass, at smoke scale). Asked directly
which of the three remaining paths for issue #21's step 5 to take — ship opt-in with `Rtr`
staying the default, keep trying to close Tier 2's gap first, or don't promote and close out
research — **the user chose to ship opt-in**, with Tier-2-like regimes (correlated multi-eta
Omega + sparse per-subject sampling) documented as a known caveat. This section runs the
deferred sweep to pick the shipped default before the `OptimizerKind` wiring lands.

**Method.** All 4 combinations of `{TrustRegion, LevenbergMarquardt} x {Disabled, Enabled}`, smoke
scale (n=20/20/20/5, seed 20260910), holding `logdet_curvature=Secant` and
`eta_initialization=ConditionalModes` fixed (§8's established best combo), against the same `Rtr`
baseline as §6/§8 (`calibration_ladder_smoke.json`). Unlike §8, this sweep checks **every** tier,
not just Tier 2 — round 5's own tests only exercised `PerSubjectSafeguard::Enabled` against known
Tier 2 replicates, never against the full ladder, so a regression on Tiers 0/1/6 was still an open
possibility.

**Results.**

| step control | per-subject safeguard | Tier 0 | Tier 1 | Tier 2 converged/20 | Tier 2 coverage gates/8 | Tier 6 |
|---|---|---|---|---:|---:|---|
| trust-region | disabled (round 2 default) | 20/20 | 20/20 | 17/20 | 7/8 (CL: 0.85) | 5/5 |
| trust-region | enabled | 20/20 | 20/20 | 17/20 | 7/8 (CL: 0.85) | 5/5 |
| levenberg-marquardt | disabled | 20/20 | 20/20 | 17/20\* | 7/8 (CL: 0.80) | 5/5 |
| levenberg-marquardt | enabled | 20/20 | 20/20 | 17/20 | **8/8** | **1/5** |

\*`levenberg-marquardt`/`disabled` only *completes* 18/20 Tier 2 replicates (2 `fit_error`s — the
Hessian never positive definite up to damping 1e12, §5 item 4) and converges 17 of those 18;
`per_subject_safeguard=enabled` on the same step control completes all 20 (the step-length cap
also prevents the runaway that drives the Hessian non-positive-definite), converging 17.

- **No combination cleanly crosses the promotion bar.** No combo reaches 19/20 Tier 2 convergence.
  `levenberg-marquardt` + `enabled` reaches all 8 Tier 2 coverage gates — technically crossing the
  bar's OR-clause — but at a severe, previously-unmeasured cost: **Tier 6 convergence collapses
  from 5/5 to 1/5** (`tier6_conditional_relative_bias_SIGMA_ADD` fails at 86.4% mean absolute
  relative bias vs. a 70% bound, driven by the 4 non-converged replicates' garbage estimates). This
  is a new finding this sweep exists specifically to catch: a knob that looks like a win on Tier 2
  alone is disqualifying once checked against the tiers it was never tested against.
- **`trust-region` + `enabled` is measurably identical to `trust-region` + `disabled` on every
  tier** (same convergence counts everywhere, same Tier 2 coverage gates, matching mean outer
  iterations within noise — 41.1 vs 42.9 — and matching Tier 6 iteration counts exactly, 25.8 vs
  25.8). Enabling the safeguard costs nothing measurable in `TrustRegion` mode at this scale.
- **`levenberg-marquardt` stays disqualified from any production role regardless of the
  safeguard**, now for two independent reasons: its own hard-failure rate (§8, 2-3/20 fit errors)
  and, newly, its Tier 6 regression when paired with the safeguard.

**Decision: ship `OptimizerKind::JointSimultaneous` with `step_control: TrustRegion`,
`per_subject_safeguard: PerSubjectSafeguard::Enabled`** (alongside round 2's already-established
`logdet_curvature: Secant`, `eta_initialization: ConditionalModes`, `trust_region_metric:
BlockJacobi`, `merit: LaplaceAtCurrentEta`). `TrustRegion` was already the best-supported step
control; `Enabled` adds round 5's numerical-safety property (bounded `eta`, no risk of propagating
non-physical values downstream) at zero measured cost, on every tier tested, in that step-control
mode. `Rtr` remains `OptimizerKind`'s default; `JointSimultaneous` ships opt-in with Tier-2-like
regimes (correlated multi-eta Omega + sparse per-subject sampling, ≤~3 observations/subject)
documented as a known limitation where `Rtr` should be preferred. `LevenbergMarquardt` stays
reachable only through the research harness (`calibration_ladder.rs`), never exposed at the
`mantra fit` CLI surface.

## 13. `population_mixture` support (issue #175)

**Motivation.** Issue #175 (mixture models / N-cohort) reached every other `OptimizerKind` before
this one; `JointSimultaneous` was the last holdout, previously written off as "structurally
incompatible" (it takes joint `(theta, eta)` Newton steps and never profiles `eta` out, unlike the
Louis'-identity combination `mixture_information.rs` builds for every other optimizer). Asked
directly, the user rejected leaving this deferred and asked for it done.

**The derivation.** `mixture_information.rs`'s combination — `sum_k P_ik*H_ik - sum_k
P_ik*(g_ik-ḡ)(g_ik-ḡ)ᵀ` — is exactly the second derivative of `-logsumexp_k(ln w_k - f_ik)`,
applied to *profiled* (theta-only, mode-converged) per-class quantities. The same identity applies
one level earlier, to each class's own *unprofiled* `[theta; eta_ik]` quadratic model (`f_ik =
conditional_nll_ik`, plus the Laplace merit's own logdet term), embedded in the enlarged per-subject
state `[theta; eta_i1; ...; eta_iK]`. Full derivation, and the resulting dense per-subject block
formulas (including the genuinely new `eta_ik`-`eta_il`, `k != l`, pure-responsibility-outer-product
coupling term with no counterpart in the profiled path), are in `combine_mixture_classes`'s own doc
comment (`crates/mantra-fit/src/joint_simultaneous.rs`). The arrow solver
(`arrow_step`/`JointArrowOperator`/`BlockJacobiMetric`) needed no structural change — it already
treated "this subject's own latent dimension" generically, so it accepts the enlarged `K*q` block
directly. The per-subject-per-class SR1 secant model (`LogDetCurvature::Secant`) needed its own
generalization: one `SecantLogDetModel` per class (each still `theta_dim + q`-dimensional, since
the logdet term is exactly block-diagonal in class), not one joint model over the full `theta_dim +
K*q` space — a single joint secant would introduce spurious cross-class curvature a generic SR1
update has no reason to keep at zero.

**Correctness evidence.** Two independent finite-difference oracle tests
(`crates/mantra-fit/src/joint_simultaneous.rs`):
`combine_mixture_classes_matches_finite_differences_off_mode` checks the combination formula in
isolation, against hand-constructed exact-quadratic toy classes, at a genuinely off-mode point (no
class at its own conditional mode) — both the gradient and the full Hessian, including the
cross-class terms, match finite differences to `1e-6`/`1e-4`.
`evaluate_mixture_matches_finite_differences_of_the_population_merit` and
`evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms` check the
same thing wired into a real PK model (`crates/mantra-fit/src/rtr.rs`'s own
`mixture_recovery_fixture`), confirming `bind_mixture_class`/`subject_joint_blocks_at`/the logdet
calls feed the formula the right per-class inputs. (One dead end on the way: an earlier version of
the Hessian test used `LogDetCurvature::Excluded` and found a ~5% mismatch — not a bug, but
`Excluded`'s own documented, intentional omission of the logdet term's curvature; switching the
test to `LogDetCurvature::Exact`, which bakes that curvature in, matched to 8 significant figures.)

**Recovery — a real, honest finding.** `fit_joint_simultaneous_recovers_separated_mixture_class_typical_clearances`
(`crates/mantra-fit/src/rtr.rs`) is the primary evidence, on the same 2-class
one-compartment-oral fixture `population_mixture_recovery.rs` uses. A `±0.2` start (this suite's
own offset for `Lbfgs`/`Euclidean`/`Rbfgs`'s analogous recovery tests) leaves it stuck: the trust
region collapses at a nonzero gradient (`~230-560`) well short of separating the two classes,
independent of `PerSubjectSafeguard`/`LogDetCurvature` choice — confirmed via the two FD oracle
tests above that this is not a derivation or wiring bug. This matches, rather than contradicts,
`JointSimultaneous`'s own already-documented Tier-2-style convergence-budget gap (§10-12 above):
mixture fitting's early-iteration class ambiguity (every subject's posterior responsibility near
0.5/0.5 before separation starts) is exactly the near-degenerate regime this method already
struggles with, non-mixture or not. A materially more informative `±2.5` start (still short of the
exact truth) recovers cleanly, in well under 60 iterations, through the shipped production config.
**The honest characterization is "works, but needs a better starting point than `Rtr`/`Lbfgs` do on
this fixture," not "broken."**

**`MixtureWeights::Fit` (a later session).** The weight-simplex hub block is now wired in:
`theta_order_to_coordinates` appends/extracts the `JointCoordinates` weight block (already shared
with the profiled optimizers, via `mantra_manifolds::ProbabilitySimplexPoint`'s additive-log-ratio
chart) after `[fixed; residual; omega]`, and `evaluate_mixture`/`assemble_model` build a
`(theta_dim + K - 1)`-sized `ModelBlocks` via `combine_mixture_classes_with_weight_block`. The
arrow solver again needed no structural change — extending `SubjectEvaluation.theta_gradient` and
`ModelBlocks.theta_hessian`/`.cross` to the hub-augmented size once, at construction, is enough:
`arrow_step`/`JointArrowOperator`/`BlockJacobiMetric` already derive their own working dimension
from those vectors' lengths rather than a hardcoded size.

The derivation itself found a genuine gap in how this was scoped in an earlier session: the
natural (pre-chart) weight gradient/Hessian/theta-cross terms are identical in form to
`mixture_information.rs`'s own profiled-path formulas (the weight derivative never touches `f_ik`
itself, so it doesn't matter whether `f_ik` is a profiled marginal NLL or, as here, an unprofiled
per-class joint objective) — but a previous session's claim that the weight block's derivatives
"don't involve `eta`" was not quite right. A new `d²(merit)/d(w_k)d(eta_ij) = dP_j/dw_k * g_ij^eta`
cross-block (`dP_j/dw_k = delta_{jk}*(P_j/w_j) - P_j*P_k/w_k`, the standard softmax-derivative
identity) is required for an exact joint Hessian — it has no counterpart in the profiled path,
which profiles `eta` out before this point. Verified both independently (a standalone numerical
check against a hand-built toy example, before any Rust code was written) and as a committed
FD oracle test end to end — natural formulas, ALR chart chaining, and hub embedding together —
against central finite differences of the merit taken directly over `[theta; eta_1..eta_K;
phi_1..phi_{K-1}]` (`combine_mixture_classes_with_weight_block_matches_finite_differences_off_mode`,
`crates/mantra-fit/src/joint_simultaneous.rs`; max relative error ~1.4e-6 against a `1e-4`
tolerance gate). Full formulas are in `combine_mixture_classes_with_weight_block`'s own doc
comment.

**Recovery.** `fit_joint_simultaneous_recovers_unbalanced_mixture_weights`
(`crates/mantra-fit/src/rtr.rs`) is the weight-block analogue of the recovery test above, mirroring
every other optimizer's own `MixtureWeights::Fit` recovery test: class-typical clearances start at
their true values (isolating weight recovery specifically), the mixing weight starts misspecified
at 0.5/0.5 against a true 0.3/0.7 split. Unlike the class-separation recovery test above, this one
needed **no** more-informative starting point — it converges cleanly within the same 60-iteration
budget the Fixed-weight class-separation test uses, through the unmodified production config. This
is consistent with, not in tension with, this optimizer's own convergence-budget characteristic:
that gap is specifically about early-iteration *class* ambiguity (every subject's posterior
responsibility near 0.5/0.5 before separation starts), not about the weight simplex itself, and
this test's classes are separated from the first iteration.
