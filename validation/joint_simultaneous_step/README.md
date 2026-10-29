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

**What this page records.** §§1-5 are the current run of the study, with the stop test and the
second random-effect state of [issue #282](https://github.com/jprybylski/mantra/issues/282)
(§3c). Their tables are rendered from the reports by
`validation/scripts/render_joint_simultaneous_step.py`, `just validation` fails if the page is not
what the reports render to, and `validation/scripts/verify_joint_simultaneous_step.py` asserts
every number the prose states about the current run outside a table. §3b compares the study's
September 2026 run (`b264b1da`) with its 12 October 2026 run (`360e4956`) and names the commits
that moved it (issue #279); §3c compares the October run with issue #282's own run (`1026cbe9`)
and with the current one.

<!-- generated:revision:begin -->
Computed at `5977044aea`: [`reports/joint_simultaneous_step_spike.json`](reports/joint_simultaneous_step_spike.json), at most 200 outer iterations per arm, 7.8 s for the whole study in release on 14 logical cores.
<!-- generated:revision:end -->

September's run is kept as
[`reports/joint_simultaneous_step_spike_b264b1da.json`](reports/joint_simultaneous_step_spike_b264b1da.json)
the October run before issue #282 as
[`reports/joint_simultaneous_step_spike_360e4956.json`](reports/joint_simultaneous_step_spike_360e4956.json),
and issue #282's own run as
[`reports/joint_simultaneous_step_spike_1026cbe9.json`](reports/joint_simultaneous_step_spike_1026cbe9.json).
The current run (21 October 2026) follows issue #50's arrowhead decomposition of the mammillary
kernel, which moved every two-compartment fit in its last bits, and two corrections it exposed:
the centered trust region on Tier 4 no longer stalls (§3c), and the arms meant to end only on the
gradient test can no longer be ended by the plateau rule.
Three of September's conclusions are withdrawn in §3b: that RTR cannot reach Tier 4's optimum
from this start, that RTR's Tier 4 stall points have indefinite Hessians, and that masking the
cross blocks speeds RTR up on Tier 6. §§6, 8, 10 and 12 rest on the calibration ladder's own
reports (September 2026) and are rendered from them; §§9-11 are rendered from the reports the heavy
Tier 2 diagnostics write (`just joint-step-diagnostics`); §13's figures are the bounds its unit tests
assert; and none of §§6-13 is from this run.

**Header findings, at the current tree.**

<!-- generated:overview:begin -->
| fixture | RTR | RTR, cross blocks masked | modes | modes, exact curvature | modes, secant | modes, secant, trust region | zero | zero, secant, trust region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| issue21_six_subject_iv | 15 it, 28 ms | 16 it, 18 ms | 12 it, 5.1 ms | 12 it, 5.6 ms | 12 it, 4.9 ms | 14 it, 5.5 ms | 13 it, 4.9 ms | 20 it, 7.0 ms |
| tier1_well_conditioned | 10 it, 22 ms | 11 it, 18 ms | 10 it, 6.3 ms | 10 it, 7.4 ms | 10 it, 6.2 ms | 14 it, 7.9 ms | 10 it, 5.9 ms | 21 it, 10 ms |
| tier4_moderate | 13 it, 188 ms | 17 it, 202 ms | 189 it, 422 ms | 28 it, 233 ms | 45 it, 103 ms | 47 it, 101 ms | 198 it, 436 ms | 87 it, 191 ms |
| mixed_domain_chart | 6 it, 30 ms | 7 it, 31 ms | 4 it, 8.3 ms | 3 it, 10 ms | 4 it, 7.6 ms | 10 it, 13 ms | 15 it, 21 ms | 21 it, 25 ms |
| near_singular_omega | 10 it, 21 ms | 11 it, 22 ms | 134 it, 68 ms | 25 it, 22 ms | 26 it, 15 ms | 33 it, 18 ms | 72 it, 37 ms | 50 it, 27 ms |
| tier6_generic_ode_nonlinear | 25 it, 218 ms | 28 it, 279 ms | 11 it, 46 ms | 11 it, 83 ms | 11 it, 47 ms | 23 it, 81 ms | 200 it, 592 ms, **no** | 88 it, 373 ms, **no** |
<!-- generated:overview:end -->

Outer iterations and wall time per fit; **no** marks an arm that did not converge. The six
columns after the two RTR ones are the simultaneous step on the Laplace-at-current-η merit, named
by `eta` initialization (conditional modes or zero), log-determinant curvature model (excluded
unless named) and step control (Levenberg–Marquardt unless "trust region"), all carrying `eta`
itself (the centered state, the default; §3c has the same arms carrying the non-centered one).

- **Away from a boundary, the simultaneous step with the Laplace-at-current-η merit lands on
  RTR's marginal optimum with no mode search after its initialization.** On five of the six
  fixtures every such arm that converges ends within 5e-5 nats of RTR's objective and 0.1% of its
  fixed effects, with the carried `eta` within 6e-3 of the conditional modes.
- **On the nonlinear `generic_ode` fixture it needs 11 outer iterations to RTR's 25, at about a
  fifth of the wall time.** In September the same comparison was 11 against 65 and a
  twenty-eighth of the wall time. The simultaneous arm takes the same 11 iterations it took then;
  RTR is what changed (§3b).
- **On Tier 4 RTR is the better method, and the optimum is on a boundary.** RTR converges in 13
  iterations to the lowest objective any arm reaches (to within 5e-6 nats). The estimate has a
  singular Omega: the smallest eigenvalue of its correlation matrix is under 1e-5 where RTR stops
  and falls for as long as an arm follows it, and RTR's own result says so in its boundary
  diagnostics (§3a). All six simultaneous Laplace arms converge, in 28 to 198 iterations, and
  stop 1.5e-4 to 5.5e-3 nats above RTR, on their plateau rule; the trust region from the
  conditional modes, which ran to the iteration cap in every earlier run, converges in 47 since
  the mammillary kernel's arrowhead decomposition (§3c). September's page read this
  fixture the other way round, RTR stalled at −9.79 and the simultaneous arms at −10.88. That was
  September's RTR and not the surface: its closure computed the gradient in the Omega
  coordinates through `Omega^-1`, which loses it near a singular Omega, and the commit that
  stopped doing so (`31c7687d`, issue #280) is the commit at which RTR converges here (§3b).
- **A model of the log-determinant's curvature removes the convergence tail.** With the
  curvature excluded from the model, `near_singular_omega` takes 134 iterations; with the exact
  fourth-order curvature (`LogDetCurvature::Exact`,
  `mantra_information::subject_half_logdet_jet_at`) it takes 25 and with its per-subject SR1
  secant (`LogDetCurvature::Secant`) 26. On Tier 4 the exact model takes 28 iterations and the
  secant 45 against 189, stopping 1.5e-3 and 3e-3 nats above RTR. In September the exact model
  took 72 iterations there and the secant 66; in the October run before issue #282 the exact
  model did not converge in 200 and the secant took 92, on the same path as at issue #282's run and tested on a
  gradient that does not fall at a collapsing variance (§3c). The other four fixtures have no
  tail under any of the three. Per trial the secant costs what the curvature-free arm costs,
  and the exact model between about the same and four times as much.
- **What the step stops on, and the state it carries (issue #282, §3c).** The fit stops on the
  merit's gradient over `(theta, w)`, where `eta = B(theta) w` and `B B^T = Omega`, and no longer
  on the gradient over `(theta, eta)`, which is the first divided by a pivot of Omega and does
  not fall as a fit approaches a singular Omega. No arm's path changed
  with it: at that issue's own run every simultaneous arm took the iterations it took before for
  as long as both runs lasted. The random effects can also be carried as `w` itself
  (`FitConfig::latent_coordinates`, `--latent-coordinates non-centered`). At issue #282's run the
  trust region from the conditional modes on Tier 4, the configuration
  `OptimizerKind::JointSimultaneous` ships, converged that way in 48 iterations where carrying
  `eta` it did not in 200. That stall rested on the old mammillary kernel's last bits: now both
  states converge there, carrying `eta` in 47 iterations and `w` in 63, and asked for the
  gradient tolerance alone `w` takes 78 to `eta`'s 146 (§3c). On Tier 6 it takes 50 iterations
  where carrying `eta` it takes 23. `eta` stays the default.
- **The Steihaug–Toint trust region on the joint space takes more iterations than
  Levenberg–Marquardt with the same secant on every fixture where both converge**, and reaches
  the same fixed points. On Tier 4 it converges from the conditional modes in 47 iterations
  (it ran to the cap before the arrowhead decomposition) and from zero in 87. On Tier 6 from zero, where the Levenberg–Marquardt
  arm runs to the iteration cap, it stops with `TrustRegionCollapsed`.
<!-- generated:ladder-header:begin -->
- **On the calibration ladder (September 2026, not re-run here; §6) the method matches RTR's coverage on three of four tiers and has a real, non-noise gap on the fourth.** On Tiers 0, 1 and 6 (n = 500/500/30) the 95% coverage counts are identical to RTR's on every parameter and the mean absolute relative bias differs by at most 0.0022 percentage points. **Tier 2 does not confirm convergence on 72/500 replicates (85.6% converged against RTR's 97.8%), at 47.9 mean outer iterations against RTR's 14.6, and coverage is lower across every parameter** (`CL` 446/500 against RTR's 464/500). The ladder's wall-time ratios are against September's RTR, which has since become several times faster on the `generic_ode` tier (§3b).
<!-- generated:ladder-header:end -->
- **The joint-penalized merit (joint MAP) is biased everywhere:** where it converges its marginal
  objective is 0.4 to 4.1 nats worse than RTR's and its fixed effects 5% to 23% off, and on the
  two fixtures with a near-singular Omega it does not converge at all (table in §3). That is
  issue #21 Q1 as a number: acceptance must be on a marginal-consistent merit.
- **Initializing `eta` at zero works on the closed-form fixtures and diverges on the stiff
  nonlinear one** (an objective above 1000 against 0.50): the one conditional-mode search at the
  initial `theta` is the method's cheapest insurance.
- **Cross-block coupling (Q2): large at the start, gone at the optimum, and worth one to four RTR
  iterations.** The exact IFT Hessian's off-diagonal blocks are 0.86 of the block-diagonal norm
  at the start of issue #21's fixture and 0.003 at its optimum. Masking them costs RTR one
  iteration on four fixtures, four on Tier 4 and three on Tier 6, and never changes the point it
  reaches (§4).
- **`fit_rtr`'s plateau rule is gated on the gradient
  ([#178](https://github.com/jprybylski/mantra/issues/178)).** This study found `fit_rtr`
  reporting `converged` on `tier4_moderate` with a gradient norm of 2.5, because its plateau rule
  accepted a sub-1e-5 step after a run of rejected trust-region steps. With the gate
  (`rtr_plateau_converged`) September's two RTR arms stopped honestly (`TrustRegionCollapsed`);
  at the current tree neither stalls (§3a, §3b).

Generated by `crates/mantra-fit/examples/joint_simultaneous_step_spike.rs` via
`just joint-simultaneous-step-spike`, checked by
`validation/scripts/verify_joint_simultaneous_step.py`, plotted by
`validation/scripts/plot_joint_simultaneous_step.py`, rendered by
`validation/scripts/render_joint_simultaneous_step.py`. The study is on demand: `just validation`
does not rerun it, so its report is stamped with the revision it was computed at
(`validation/README.md`, "On-demand evidence and its revision"), and `just evidence-age` says how
many commits have touched the source since.
Wall times are one sample per fit. A fit of a few milliseconds can take twice as long in one
run, with every other number identical, and the checks on the prose's wall-time statements then
fail until the study is run again; that is the check working, not a band to widen.
Unit tests (`crates/mantra-fit/src/joint_simultaneous.rs`, `crates/mantra-information`) run every
commit. The IOV fitting substrate this issue was briefly routed through has its own layer,
[`validation/iov_fitting/`](../iov_fitting/README.md) (issue #52 Stage 4).

---

## 1. Method

**Step control.** `JointStepControl::LevenbergMarquardt` controls the step by a scalar
Levenberg–Marquardt damping `lambda`, raised ×4 on a rejected trial (and ×10 more if a damped
block still fails to factor) and lowered ÷3 on a well-predicted one.
`JointStepControl::TrustRegion` is a Steihaug–Toint truncated-CG solve on the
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
assembled. Since issue #280 the blocks are assembled and the step is solved in the basis where the
`eta` prior is the identity (`x = L z`, `Omega = L L^T`), where the damping is `λ L^T L`: the same
`λ I` on `eta`, without `Omega^-1`. The trial `(theta + Δθ, eta + Δη)` is scored on the merit and accepted when the
actual/predicted reduction ratio exceeds 1e-4; `λ` is a Levenberg–Marquardt damping adapted from
that ratio. Nothing re-converges `eta`.

The fit stops when the norm of the merit's gradient over `(theta, w)` is under the gradient
tolerance, or on the plateau rule (an accepted step that changes the merit by less than the
objective tolerance with that norm under a hundred times the gradient tolerance). `w` is the
random-effect vector in the basis that moves with Omega's chart, `eta = B(c) w` with
`B(c) B(c)^T = Omega(c)`: the theta part of that gradient is taken at fixed `w` and the latent
part is per prior standard deviation. Under the default, centered state the fit carries `eta`
and computes that gradient from the same blocks by the chain rule; under
`LatentCoordinates::NonCentered` it carries `w` and assembles its blocks there
(`mantra_information::subject_moving_joint_blocks_at` and the two `subject_moving_half_logdet_*`
functions). §3c is why, and what each state costs.

| merit | definition | what its fixed point estimates |
|---|---|---|
| `joint_penalized_map` | `Σ_i Q_i(eta_i; theta)` (data term + eta prior, `½ log det Ω` included) | the joint posterior mode over `(theta, eta)`: the textbook-biased variance components |
| `laplace_at_current_eta` | `Σ_i [Q_i(eta_i; theta) + ½ log det H_etaeta,i(eta_i, theta)] − N q/2 · log 2π` | equals `LaplaceContinuous` when `eta` sits at the modes; its joint stationary point has `eta_i` displaced from the mode of `Q_i` by the log-determinant's pull — a distinct, declared estimator whose distance from the marginal optimum is measured below |

The Laplace merit's gradient is exact: the log-determinant's `theta`- and `eta`-derivatives come
from third-order joint derivatives at the carried `eta`
(`subject_half_logdet_and_gradient_at`). Its curvature enters the model according to
`LogDetCurvature`: `excluded` (the baseline, the source of the linear tail in §3) or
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
modes. `OptimizerKind::JointSimultaneous` (`--optimizer joint-simultaneous`, opt-in, §12) is the
Laplace merit from the conditional modes with the secant curvature under the trust region and a
per-subject safeguard; the other settings here are reachable only from this harness.

## 2. Arms and fixtures

| arm | what it is |
|---|---|
| `rtr` | `fit_rtr`: nested profiling, exact cross-block IFT Hessian, trust region on the marginal objective |
| `rtr_cross_blocks_masked` | `fit_rtr` with every cross block of its Hessian model zeroed, nothing else changed (Q2 in isolation) |
| `simultaneous/laplace_at_eta/modes` | the joint step, Laplace merit, `eta` initialized at the conditional modes of the initial `theta` (the only mode search it runs), log-determinant curvature excluded (the baseline) |
| `simultaneous/laplace_at_eta/modes/exact_curvature` | the same with the log-determinant's exact fourth-order curvature in the model |
| `simultaneous/laplace_at_eta/modes/secant_curvature` | the same with the per-subject SR1 secant model of that curvature |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | the secant-curvature arm under the joint trust region instead of Levenberg-Marquardt |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | the same, `eta` initialized at zero |
| `simultaneous/laplace_at_eta/zero` | the same, `eta` initialized at zero (no mode search anywhere) |
| `simultaneous/joint_penalized/modes` | the joint step on the joint penalized merit |
| `.../non_centered` | each of the four `simultaneous/laplace_at_eta/modes` arms above with the random effects carried as `w`, `eta = B(c) w` (issue #282, §3c); every other simultaneous arm carries `eta` |
| `rtr_restarted_from_laplace_at_eta_point` | `tier4_moderate` only: `fit_rtr` from the first simultaneous arm's final point (issue #178) |

Fixtures (same starts and tolerances for every arm; outer gradient tolerance 1e-4 for the
simultaneous arms, `FitConfig::default()`'s 1e-5 metric-gradient tolerance for RTR; 200 outer
iterations): issue #21's own 6-subject IV-bolus fixture (`D = 6`), `optimizer_scaling` Tier 1
(`D = 5`) and Tier 4 (2-compartment mammillary, `D = 13`), the mixed real/positive/bounded chart,
`simple_population` with Omega perturbed to correlation 0.999, and the calibration ladder's Tier 6
Michaelis–Menten oral sparse `generic_ode` fixture freshly simulated at seed 21 — the last three
being where the conditional modes move nonlinearly with `theta`.

## 3. Results

`gap to RTR` is the arm's marginal objective at re-converged modes minus RTR's; `fixed` the
largest relative fixed-effect distance to RTR's estimate; `Omega ratio` the diagonal ratios to
RTR's Omega; `eta distance to modes` the carried eta's final distance to the conditional modes;
`g` the arm's own gradient norm where it stopped (the metric gradient for the RTR arms, the
gradient over `(theta, w)` for the simultaneous ones, which a plateau rule may accept above the
1e-4 tolerance).

**Closed-form fixtures**

<!-- generated:results-closed-form:begin -->
| fixture | arm | converged | outer | marginal | gap to RTR | fixed | Omega ratio | eta distance to modes | wall | g |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| issue21_six_subject_iv | `rtr` | yes | 15 | -20.90970 |  |  |  |  | 28 ms | 8.3e-10 |
|  | `rtr_cross_blocks_masked` | yes | 16 | -20.90970 | +7.8e-14 | 0.00% |  |  | 18 ms | 8.2e-8 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 12 | -20.90970 | +1.7e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5.1 ms | 2.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 12 | -20.90970 | +1.6e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5.6 ms | 1.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 12 | -20.90970 | +2.1e-7 | 0.00% | 1.000, 1.000 | 3.9e-4 | 4.9 ms | 4.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | -20.90970 | +7.6e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5.5 ms | 4.9e-3 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 13 | -20.90970 | +2.5e-6 | 0.01% | 1.001, 1.001 | 3.8e-4 | 4.9 ms | 9.1e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 20 | -20.90970 | +4.8e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 7.0 ms | 4.7e-3 |
|  | `simultaneous/joint_penalized/modes` | yes | 12 | -19.52967 | +1.4e0 | 22.39% | 0.995, 0.998 | 1.3e-8 | 4.7 ms | 1.5e-3 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 15 | -20.90970 | +3.6e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 6.0 ms | 2.2e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 14 | -20.90970 | +3.0e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 6.9 ms | 6.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 12 | -20.90970 | +2.4e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 4.8 ms | 1.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 24 | -20.90970 | +1.8e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 9.0 ms | 4.1e-4 |
| tier1_well_conditioned | `rtr` | yes | 10 | -116.57249 |  |  |  |  | 22 ms | 2.2e-8 |
|  | `rtr_cross_blocks_masked` | yes | 11 | -116.57249 | -2.7e-10 | 0.00% |  |  | 18 ms | 5.5e-7 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 6.3 ms | 2.4e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 7.4 ms | 2.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 6.2 ms | 2.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 7.9 ms | 7.8e-5 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 5.9 ms | 2.9e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 21 | -116.57249 | +8.5e-9 | 0.00% | 1.000 | 2.7e-4 | 10 ms | 1.7e-4 |
|  | `simultaneous/joint_penalized/modes` | yes | 10 | -116.16210 | +4.1e-1 | 5.11% | 0.996 | 7.0e-7 | 4.5 ms | 2.5e-3 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 12 | -116.57249 | +1.9e-8 | 0.00% | 1.000 | 2.7e-4 | 7.0 ms | 8.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 12 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 8.4 ms | 1.1e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 14 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 7.7 ms | 2.1e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 16 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 8.8 ms | 5.7e-5 |
| mixed_domain_chart | `rtr` | yes | 6 | 18.17806 |  |  |  |  | 30 ms | 4.2e-7 |
|  | `rtr_cross_blocks_masked` | yes | 7 | 18.17806 | -4.9e-8 | 0.00% |  |  | 31 ms | 1.7e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 4 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 8.3 ms | 4.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 3 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 10 ms | 4.8e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 4 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 7.6 ms | 7.4e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 10 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 13 ms | 1.6e-4 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 15 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 21 ms | 5.9e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 21 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 25 ms | 2.9e-3 |
|  | `simultaneous/joint_penalized/modes` | yes | 3 | 22.23726 | +4.1e0 | 10.21% | 0.993, 0.974 | 2.5e-8 | 4.8 ms | 1.6e-4 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 13 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 17 ms | 8.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 4 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 13 ms | 1.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 10 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 14 ms | 2.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 8 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 12 ms | 1.3e-3 |
<!-- generated:results-closed-form:end -->

**Fixtures whose modes move nonlinearly with θ**

<!-- generated:results-nonlinear:begin -->
| fixture | arm | converged | outer | marginal | gap to RTR | fixed | Omega ratio | eta distance to modes | wall | g |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| tier4_moderate | `rtr` | yes | 13 | -10.88075 |  |  |  |  | 188 ms | 3.7e-6 |
|  | `rtr_cross_blocks_masked` | yes | 17 | -10.88075 | -2.3e-6 | 0.00% |  |  | 202 ms | 2.6e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 189 | -10.87531 | +5.4e-3 | 0.35% | 1.000, 0.999, 1.015 | 4.4e-3 | 422 ms | 9.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 28 | -10.87930 | +1.5e-3 | 0.34% | 1.000, 0.998, 1.007 | 4.3e-3 | 233 ms | 6.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 45 | -10.87767 | +3.1e-3 | 0.35% | 1.000, 0.998, 1.010 | 4.3e-3 | 103 ms | 7.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 47 | -10.87929 | +1.5e-3 | 0.34% | 1.000, 0.998, 1.007 | 4.3e-3 | 101 ms | 8.3e-3 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 198 | -10.87551 | +5.2e-3 | 0.35% | 1.000, 0.998, 1.015 | 4.4e-3 | 436 ms | 1.0e-2 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 87 | -10.88060 | +1.5e-4 | 0.34% | 1.000, 0.998, 1.005 | 4.3e-3 | 191 ms | 1.6e-3 |
|  | `simultaneous/joint_penalized/modes` | no (iteration cap) | 200 | 6.33788 | +1.7e1 | 16.91% | 0.987, 0.178, 67.644 | 2.4e-4 | 139 ms | 2.3e1 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | no (iteration cap) | 200 | -10.87310 | +7.6e-3 | 0.35% | 1.000, 1.002, 1.015 | 4.4e-3 | 418 ms | 4.4e-2 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 21 | -10.88055 | +1.9e-4 | 0.34% | 1.000, 0.998, 1.005 | 4.3e-3 | 182 ms | 6.2e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 33 | -10.87662 | +4.1e-3 | 0.35% | 1.000, 0.999, 1.012 | 4.3e-3 | 79 ms | 8.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 63 | -10.88059 | +1.6e-4 | 0.35% | 1.000, 0.998, 1.004 | 4.3e-3 | 138 ms | 5.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/gradient_test_only` | yes | 46 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 389 ms | 6.0e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/gradient_test_only` | yes | 66 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 143 ms | 7.5e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/gradient_test_only` | yes | 146 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 308 ms | 8.2e-5 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered/gradient_test_only` | yes | 30 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 255 ms | 7.3e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered/gradient_test_only` | yes | 69 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 150 ms | 8.9e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered/gradient_test_only` | yes | 78 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 169 ms | 9.2e-5 |
|  | `rtr_restarted_from_laplace_at_eta_point` | yes | 10 | -10.88075 | -1.6e-6 | 0.00% |  |  | 127 ms | 1.1e-6 |
| near_singular_omega | `rtr` | yes | 10 | -32.98432 |  |  |  |  | 21 ms | 1.4e-8 |
|  | `rtr_cross_blocks_masked` | yes | 11 | -32.98432 | -6.2e-10 | 0.00% |  |  | 22 ms | 6.7e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 134 | -32.98429 | +3.2e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 68 ms | 1.0e-2 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 25 | -32.98430 | +2.4e-5 | 0.08% | 1.000, 1.001, 1.000 | 5.0e-3 | 22 ms | 9.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 26 | -32.98429 | +3.8e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 15 ms | 7.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 33 | -32.98429 | +3.6e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 18 ms | 3.5e-3 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 72 | -32.98428 | +4.3e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 37 ms | 9.9e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 50 | -32.98429 | +3.6e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 27 ms | 5.2e-3 |
|  | `simultaneous/joint_penalized/modes` | no (iteration cap) | 200 | -19.36569 | +1.4e1 | 80.81% | 0.914, 0.401, 15.162 | 2.6e-5 | 77 ms | 1.1e1 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 55 | -32.98429 | +3.5e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 30 ms | 4.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 25 | -32.98429 | +3.7e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.1e-3 | 26 ms | 2.4e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 57 | -32.98429 | +3.6e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 31 ms | 2.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 50 | -32.98429 | +3.8e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 28 ms | 5.8e-3 |
| tier6_generic_ode_nonlinear | `rtr` | yes | 25 | 0.50252 |  |  |  |  | 218 ms | 8.7e-6 |
|  | `rtr_cross_blocks_masked` | yes | 28 | 0.50252 | -3.9e-8 | 0.00% |  |  | 279 ms | 3.7e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 11 | 0.50252 | -1.2e-8 | 0.01% | 1.000 | 9.4e-5 | 46 ms | 3.1e-4 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 11 | 0.50252 | -1.2e-8 | 0.01% | 1.000 | 9.4e-5 | 83 ms | 2.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 11 | 0.50252 | -1.1e-8 | 0.01% | 1.000 | 9.4e-5 | 47 ms | 2.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 23 | 0.50252 | -3.2e-8 | 0.00% | 1.000 | 9.4e-5 | 81 ms | 3.5e-4 |
|  | `simultaneous/laplace_at_eta/zero` | no (iteration cap) | 200 | 1265.83883 | +1.3e3 | 275.34% | 0.191 | 1.3e0 | 592 ms | 2.4e10 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | no (trust region collapsed) | 88 | 1265.83974 | +1.3e3 | 275.34% | 0.191 | 1.3e0 | 373 ms | 2.4e10 |
|  | `simultaneous/joint_penalized/modes` | yes | 12 | 1.25889 | +7.6e-1 | 18.35% | 1.000 | 1.7e-9 | 24 ms | 1.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 36 | 0.50252 | -2.6e-8 | 0.01% | 1.000 | 9.4e-5 | 121 ms | 1.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 32 | 0.50252 | -3.2e-8 | 0.00% | 1.000 | 9.4e-5 | 198 ms | 1.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 34 | 0.50252 | -3.1e-8 | 0.00% | 1.000 | 9.4e-5 | 116 ms | 8.5e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 50 | 0.50252 | +1.3e-6 | 0.03% | 1.000 | 9.4e-5 | 160 ms | 9.7e-3 |
<!-- generated:results-nonlinear:end -->

![iterations and wall time](assets/arms_iterations_wall.png)
![gap and eta distance](assets/simultaneous_gap_and_eta_distance.png)
![nonlinear fixture traces](assets/nonlinear_fixture_traces.png)

What the Laplace-merit arms spend, on the three fixtures above:

<!-- generated:cost:begin -->
| fixture | arm | converged | outer | rejected trials | trial evaluations | mode searches | final damping (trust-region arms: final radius) | wall per trial |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tier4_moderate | `simultaneous/laplace_at_eta/modes` | yes | 189 | 27 | 190 | 16 | 2.7e0 | 2.22 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 28 | 7 | 29 | 16 | 3.8e-3 | 8.04 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 45 | 6 | 46 | 16 | 3.0e0 | 2.24 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 47 | 12 | 48 | 16 | 1.0e0 | 2.10 ms |
|  | `simultaneous/laplace_at_eta/zero` | yes | 198 | 23 | 199 | 0 | 2.2e0 | 2.19 ms |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 87 | 21 | 88 | 0 | 8.0e0 | 2.18 ms |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | no (iteration cap) | 200 | 24 | 201 | 16 | 5.7e0 | 2.08 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 21 | 2 | 22 | 16 | 1.2e-6 | 8.27 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 33 | 3 | 34 | 16 | 9.3e2 | 2.31 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 63 | 13 | 64 | 16 | 6.2e-2 | 2.15 ms |
| near_singular_omega | `simultaneous/laplace_at_eta/modes` | yes | 134 | 2 | 135 | 8 | 9.6e-1 | 0.51 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 25 | 4 | 26 | 8 | 2.0e-1 | 0.85 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 26 | 0 | 27 | 8 | 3.2e-2 | 0.54 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 33 | 7 | 34 | 8 | 2.0e0 | 0.54 ms |
|  | `simultaneous/laplace_at_eta/zero` | yes | 72 | 3 | 73 | 0 | 9.3e-1 | 0.51 ms |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 50 | 11 | 51 | 0 | 2.0e0 | 0.54 ms |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 55 | 5 | 56 | 8 | 7.6e0 | 0.53 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 25 | 3 | 26 | 8 | 5.5e-2 | 0.99 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 57 | 3 | 58 | 8 | 3.3e-2 | 0.54 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 50 | 8 | 51 | 8 | 1.0e0 | 0.55 ms |
| tier6_generic_ode_nonlinear | `simultaneous/laplace_at_eta/modes` | yes | 11 | 0 | 12 | 8 | 5.6e-2 | 3.86 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 11 | 0 | 12 | 8 | 5.6e-2 | 6.90 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 11 | 0 | 12 | 8 | 5.6e-2 | 3.88 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 23 | 5 | 24 | 8 | 6.2e0 | 3.36 ms |
|  | `simultaneous/laplace_at_eta/zero` | no (iteration cap) | 200 | 200 | 201 | 0 | 1.0e12 | 2.95 ms |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | no (trust region collapsed) | 88 | 87 | 89 | 0 | 1.0e-12 | 4.20 ms |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 36 | 6 | 37 | 8 | 1.6e-2 | 3.26 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 32 | 3 | 33 | 8 | 7.6e-2 | 5.99 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 34 | 4 | 35 | 8 | 9.1e-2 | 3.32 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 50 | 8 | 51 | 8 | 1.6e1 | 3.14 ms |
<!-- generated:cost:end -->

The joint-penalized merit against RTR:

<!-- generated:joint-map-bias:begin -->
| fixture | converged | outer | marginal objective above RTR's (nats) | largest fixed-effect distance to RTR | Omega diagonal over RTR's |
|---|---|---:|---:|---:|---|
| issue21_six_subject_iv | yes | 12 | +1.38e0 | 22.4% | 0.99, 1.00 |
| tier1_well_conditioned | yes | 10 | +4.10e-1 | 5.1% | 1.00 |
| tier4_moderate | no (iteration cap) | 200 | +1.72e1 | 16.9% | 0.99, 0.18, 67.64 |
| mixed_domain_chart | yes | 3 | +4.06e0 | 10.2% | 0.99, 0.97 |
| near_singular_omega | no (iteration cap) | 200 | +1.36e1 | 80.8% | 0.91, 0.40, 15.16 |
| tier6_generic_ode_nonlinear | yes | 12 | +7.56e-1 | 18.3% | 1.00 |
<!-- generated:joint-map-bias:end -->

Reading the tables:

- **Where it wins.** On the stiff nonlinear `generic_ode` fixture, the case issue #21 was written
  for, the Laplace-merit simultaneous step needs 11 outer iterations and 12 joint evaluations,
  against RTR's 25 iterations each paying a full population of mode searches and the dense
  fourth-order closure, and ends within 1e-7 nats of RTR's objective. On the closed-form fixtures
  it takes about as many iterations as RTR and between a third and a fifth of the wall time, because
  it runs no mode search after the first.
- **Where it drags.** The method's weak cases are the two fixtures with a near-singular Omega.
  With the log-determinant curvature excluded it reaches the neighbourhood of its fixed point and
  then creeps: 134 iterations on `near_singular_omega` and 189 on `tier4_moderate`, the signature
  of a Newton method whose Hessian is wrong near the fixed point by exactly the excluded term.
  The exact curvature and its SR1 secant both remove the tail on `near_singular_omega` (25 and
  26 iterations, at most four rejected trials). On `tier4_moderate`, where the fixed point is on
  the boundary of the positive-definite cone (§3a), they take 28 and 45 iterations and stop
  1.5e-3 and 3e-3 nats above RTR. That is the default plateau rule's resolution on a slope this
  shallow; asked for their gradient tolerance alone the same arms go on to the merit's own
  stationary point, 1.4e-4 nats above RTR, in 46 and 66 iterations (§3c). Before issue #282 the
  first ran to 200 iterations without converging and the second took 92.
- **The trust region trades iterations for a different failure mode.** Against the
  Levenberg–Marquardt arm with the same secant, the trust region needs more iterations on every
  fixture where both converge; tCG's forcing tolerance is a more conservative acceptance rule
  than a damping raised by a fixed factor on rejection. On `tier4_moderate` it converges from the
  conditional modes (47 iterations, 1.5e-3 nats above RTR) and from zero (87, 1.5e-4 up), in
  either state (§3c); before the mammillary kernel's arrowhead decomposition the centered arm
  from the modes reached the iteration cap with a gradient norm above one. On Tier 6 from zero,
  the method's worst case, it reports `TrustRegionCollapsed` where the Levenberg–Marquardt arm
  runs to the cap with its damping at the ceiling. Every trust-region arm's radius is recorded
  per iteration, and none reports `converged` on a collapsed radius (checked in
  `verify_joint_simultaneous_step.py`).
- **The merit is the whole question.** The joint-penalized merit reaches its own fixed point in 3
  to 12 iterations on the four fixtures where it converges, and that fixed point is never the
  marginal optimum. On `near_singular_omega` it runs to the cap with one Omega diagonal at 0.4 of
  RTR's and another at 15 times it, the joint mode trading one direction for another. It is what
  issue #21's path (b) would have estimated.
- **Tier 4 is not a case of RTR failing.** The gap column on this fixture measures the
  simultaneous arms short of RTR, which is at the lowest point (§3a). September's run read it the
  other way round (§3b).

### 3a. Tier 4: the optimum is on the boundary (issues #178, #275, #279)

For every arm on `tier4_moderate` the spike re-converges the conditional modes at the arm's
final `theta` and records the exact implicit-function-theorem gradient norm and the extreme
eigenvalues of the dense Laplace Hessian in the `[fixed_log; residual_log; omega_log_cholesky]`
chart (`stationarity` in the report), and the smallest eigenvalue of the correlation matrix of
its Omega, which is unit-free and zero where Omega is singular. One extra arm,
`rtr_restarted_from_laplace_at_eta_point`, runs `fit_rtr` from the
`simultaneous/laplace_at_eta/modes` arm's final point.

<!-- generated:tier4-stationarity:begin -->
| arm | converged | marginal | marginal gradient norm | Hessian smallest eigenvalue | largest | smallest over largest | smallest eigenvalue of Omega's correlation matrix |
|---|---|---:|---:|---:|---:|---:|---:|
| `rtr` | yes | -10.880750 | 8.6e-5 | 9.0e-6 | 1.0e3 | 9.0e-9 | 3.3e-6 |
| `rtr_cross_blocks_masked` | yes | -10.880752 | 5.6e-5 | 1.0e-9 | 1.0e3 | 1.0e-12 | 3.6e-10 |
| `simultaneous/laplace_at_eta/modes` | yes | -10.875311 | 1.7e-1 | 2.1e-2 | 1.0e3 | 2.1e-5 | 7.6e-3 |
| `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | -10.879297 | 1.7e-1 | 5.3e-3 | 1.0e3 | 5.3e-6 | 1.9e-3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | -10.877674 | 1.7e-1 | 1.2e-2 | 1.0e3 | 1.2e-5 | 4.2e-3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | -10.879292 | 1.7e-1 | 5.3e-3 | 1.0e3 | 5.3e-6 | 1.9e-3 |
| `simultaneous/laplace_at_eta/zero` | yes | -10.875512 | 1.7e-1 | 2.1e-2 | 1.0e3 | 2.1e-5 | 7.3e-3 |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | -10.880596 | 1.7e-1 | 7.7e-5 | 1.0e3 | 7.7e-8 | 2.8e-5 |
| `simultaneous/joint_penalized/modes` | no (iteration cap) | 6.337882 | 3.4e1 | -1.8e1 | 1.5e3 | -1.2e-2 | 7.1e-9 |
| `simultaneous/laplace_at_eta/modes/non_centered` | no (iteration cap) | -10.873102 | 1.5e-1 | 3.0e-2 | 1.0e3 | 3.0e-5 | 1.1e-2 |
| `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | -10.880555 | 1.7e-1 | 2.4e-4 | 1.0e3 | 2.4e-7 | 8.5e-5 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | -10.876621 | 1.7e-1 | 1.6e-2 | 1.0e3 | 1.6e-5 | 5.7e-3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | -10.880590 | 1.7e-1 | 8.0e-5 | 1.0e3 | 7.9e-8 | 2.9e-5 |
| `simultaneous/laplace_at_eta/modes/exact_curvature/gradient_test_only` | yes | -10.880609 | 1.7e-1 | 2.0e-5 | 1.0e3 | 2.0e-8 | 7.2e-6 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/gradient_test_only` | yes | -10.880606 | 1.7e-1 | 3.4e-5 | 1.0e3 | 3.4e-8 | 1.2e-5 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/gradient_test_only` | yes | -10.880614 | 1.7e-1 | 2.7e-9 | 1.0e3 | 2.7e-12 | 9.8e-10 |
| `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered/gradient_test_only` | yes | -10.880614 | 1.7e-1 | 2.1e-7 | 1.0e3 | 2.1e-10 | 7.4e-8 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered/gradient_test_only` | yes | -10.880613 | 1.7e-1 | 5.6e-6 | 1.0e3 | 5.6e-9 | 2.0e-6 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered/gradient_test_only` | yes | -10.880614 | 1.7e-1 | 2.1e-7 | 1.0e3 | 2.1e-10 | 7.7e-8 |
| `rtr_restarted_from_laplace_at_eta_point` | yes | -10.880751 | 2.6e-5 | 2.7e-6 | 1.0e3 | 2.7e-9 | 9.9e-7 |
<!-- generated:tier4-stationarity:end -->

What `fit_rtr` reports about its own result on this fixture (`boundary_diagnostics` of the `rtr`
arm):

<!-- generated:tier4-boundary-diagnostics:begin -->
- Omega is near-singular: eigenvalue ratio 2.487e6 exceeds 1e4 (min 4.479e-8, max 1.114e-1)
- 1 trial points proposed a prior covariance at the fit's covariance pivot floor and were refused (covariance_pivot_floor = 1e-14: a Cholesky pivot at or below that fraction of its variance): a variance, or a combination of random effects, is going to zero and the search does not follow it further; unless the fit converged, its estimate is at that bound and not at a stationary point of the objective (issue #278)
- the Omega expected-information metric block had a coordinate with negligible information in 8 of 13 metric assemblies and was kept, because the empirical outer-product-of-scores information had none there either: the data do not inform that coordinate (a variance going to zero is the usual cause, and the boundary diagnostics name it); its metric entry is the information the random effects themselves would carry if observed, (N/2) tr(S S) in the basis where Omega is the identity, an upper bound (issue #280)
<!-- generated:tier4-boundary-diagnostics:end -->

Reading it:

- **The three RTR arms end at the same point**, to 3e-6 nats and the same estimates (`CL` 1.7227,
  `V` 13.790, `Q1` 2.5905, `V2` 24.167, `Ka` 0.9363), with a marginal gradient norm under 1e-4.
  It is the lowest objective on the fixture.
- **That point has a singular Omega.** The 3x3 Omega there has rank two: the smallest eigenvalue
  of its correlation matrix is 3e-6 where exact RTR stops and smaller wherever an arm went
  further. The Hessian's smallest eigenvalue is the curvature along that collapse and falls with
  it, in the same proportion (between 2.5 and 3 times the correlation eigenvalue) in every arm
  that got within 1e-3 nats, while the largest stays at 1.0e3. In the log-Cholesky chart the
  boundary is at infinity, so the objective has no minimizer in the chart: it decreases, ever
  more slowly, as the pivot goes to zero. That is the "flat ridge" September's audit found, and
  it is why an arm that follows it cannot be told from a converged one by its gradient alone.
- **RTR says so.** Its result carries the near-singular Omega, the trial points refused at the
  covariance pivot floor, and the Omega coordinate neither information block informs.
- **Under the default stopping policy every simultaneous arm that converges stops short of the
  boundary**, on its plateau rule, with Omega still inside the cone. How short depends on the
  curvature model. With the curvature excluded it is 5e-3 nats up (smallest correlation
  eigenvalue 7e-3); the Levenberg–Marquardt arms with a curvature model stop 1.5e-3 and 3e-3
  nats up, the trust region from the conditional modes 1.5e-3 and the trust region from zero
  1.5e-4 up. Carried non-centered (§3c) the same four arms end 1.6e-4 to 8e-3 nats up, the trust
  region from the modes at 1.6e-4.
- **Asked for their gradient tolerance alone, they go to the boundary and to one point**, 1.4e-4
  nats above RTR (§3c). Every converged simultaneous arm's marginal gradient norm is 0.17 where
  it stops, those included. It is not a sign of an unfinished fit: the Laplace-at-current-η merit's
  stationary point is not the marginal optimum (§1), and on this fixture the two are that far
  apart. On the other five fixtures they are within 5e-5 nats.
- **`verify_joint_simultaneous_step.py` allows a converged arm a smallest Hessian eigenvalue down
  to −1e-4 of the largest.** Every converged arm here is positive.

#### Re-audit of the spectra (issue #275)

*A record of `68ed316c` (2026-10-10): the table below is that run's and is not regenerated.*

The eigenvalues September's report carries were computed with
`mantra_manifolds::symmetric_eigenvalues` as it then was: at most 100 Jacobi rotations, after
which it returned the diagonal of a matrix it had not finished diagonalizing. At 13x13 that is
not the spectrum. This was the one committed result in the repository computed past the size
that routine could handle; the audit of the others is in the table at the end of this
subsection.

Re-running the spike did not isolate the correction, because the optimizers had changed since
its report was committed and its arms no longer stopped at the same points. So
`just joint-simultaneous-stationarity-reaudit`
(`crates/mantra-fit/examples/joint_simultaneous_stationarity_reaudit.rs`) rebuilds each arm's
final model from the parameters and Omega September's report records, recomputes the Hessian
there, and takes its spectrum with the old routine (kept in the example as a control) and with
the converged solver. At `68ed316c` the old routine at the rebuilt point returned the committed
numbers bit for bit, so the Hessian was the one the report was computed from, and the converged
spectrum satisfied the trace and Frobenius-norm identities to rounding (`trace_relative_error` and
`frobenius_squared_relative_error` of each arm in `reports/stationarity_reaudit_68ed316c.json`).

<!-- generated:reaudit:begin -->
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
<!-- generated:reaudit:end -->

What that changed and what it did not:

- The well-separated eigenvalues were right. Every largest eigenvalue, the two RTR stall points'
  negative minima, and the smallest eigenvalues of the two curvature-free simultaneous arms were
  unchanged at the precision printed (the table's committed and converged columns): after 100
  rotations this matrix was diagonal to about 1e-6.
- The eigenvalues near zero were not. An error of 1e-6 is larger than they are. The committed
  minimum was too high in every such arm, as an unconverged Jacobi diagonal must be (its entries
  are Rayleigh quotients), and in two arms the sign was wrong, the committed value positive and
  the converged one negative: `rtr_restarted_from_laplace_at_eta_point` and
  `simultaneous/laplace_at_eta/modes/secant_curvature` (their rows in the table).
- The "positive-definite Hessian" and "genuine local minimum" of September's restarted RTR point
  were therefore withdrawn.
- **At the current tree the same points have a different Hessian** (§3b): the closure that
  computes it was changed by issues #278 and #280, and every near-zero eigenvalue in this table is
  now a small positive number proportional to how far Omega has collapsed. The negative
  signs above were the old closure's rounding at a singular Omega, and so were the large negative
  eigenvalues of the two RTR stall points. What this subsection established stands as a statement
  about the eigenvalue routine; what it said about the surface does not.

Where else the old routine ran, and at what size (it was exact to rounding up to 8x8 and wrong
from about 10x10):

| study | matrix | largest dimension | affected |
|---|---|---:|---|
| this study, §3a | dense Laplace Hessian on `tier4_moderate` | 13 | yes, corrected above |
| `validation/curvature_geometry` (issue #48), `min_metric_eigenvalue` along geodesics | fixed-effect metric | 3 (oral, Michaelis-Menten), 5 (PKPD gate, weak-direction probes) | no |
| every fit's Omega and Pi boundary diagnostics | Omega, Pi | 6 (Omega), 2 (Pi) across all committed fixtures | no |
| `validation/random_effect_transforms/metric_degeneracy` | correlation of a fixed-effect metric | 7 | no: the largest matrix is 7x7, inside the range where the old routine was exact to rounding |
| `validation/damped_newton_exchangeable_decoys_spike`, `damped_newton_high_omega_spike`, `hidden_markov_eta_search_spike` | conditional eta Hessian | 4, 6, 2 | no |

### 3b. What moved since September, and why (issue #279)

*A record of 12 October 2026. In this subsection "now", "today" and "the current tree" are
`360e4956`, the run issue #279 was resolved on
([`reports/joint_simultaneous_step_spike_360e4956.json`](reports/joint_simultaneous_step_spike_360e4956.json)),
and its tables and figures are not regenerated. Issue #282 then changed where the simultaneous
arms stop and nothing else in this study: §3c sets that run against the one §§1-5 report. Every
statement about RTR below holds for both.*

The same example, starts, tolerances and fixtures; the range of commits the bisect below walks. Every arm then and now:

<!-- generated:drift:begin -->
Arms unchanged in convergence, iteration count, objective and every estimate: 1 of 55. Same convergence and iteration count with every estimate within 1e-6 (relative) of September's: 36 more. Different in convergence, in iteration count or by more than that: 18.

| fixture | arm | September: converged | outer | marginal | wall | `360e4956`: converged | outer | marginal | wall | largest relative change of an estimate |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| issue21_six_subject_iv | `rtr` | yes | 15 | -20.90970 | 28 ms | yes | 15 | -20.90970 | 24 ms | 9.6e-12 |
|  | `rtr_cross_blocks_masked` | yes | 16 | -20.90970 | 24 ms | yes | 16 | -20.90970 | 18 ms | 2.9e-10 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 12 | -20.90970 | 4.9 ms | yes | 12 | -20.90970 | 4.8 ms | 1.7e-15 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 12 | -20.90970 | 10 ms | yes | 12 | -20.90970 | 5.2 ms | 2.4e-15 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 13 | -20.90970 | 4.6 ms | yes | 13 | -20.90970 | 5.1 ms | 6.8e-15 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | -20.90970 | 4.8 ms | yes | 14 | -20.90970 | 5.1 ms | 5.2e-8 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 13 | -20.90970 | 4.2 ms | yes | 13 | -20.90970 | 5.2 ms | 2.6e-15 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 20 | -20.90970 | 6.1 ms | yes | 20 | -20.90970 | 6.9 ms | 1.3e-10 |
|  | `simultaneous/joint_penalized/modes` | yes | 12 | -19.52967 | 2.5 ms | yes | 12 | -19.52967 | 3.7 ms | 8.9e-16 |
| tier1_well_conditioned | `rtr` | yes | 10 | -116.57249 | 31 ms | yes | 10 | -116.57249 | 21 ms | 1.9e-11 |
|  | `rtr_cross_blocks_masked` | yes | 11 | -116.57249 | 32 ms | yes | 11 | -116.57249 | 17 ms | 4.4e-9 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 10 | -116.57249 | 6.3 ms | yes | 10 | -116.57249 | 5.6 ms | 2.3e-16 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 10 | -116.57249 | 19 ms | yes | 10 | -116.57249 | 6.3 ms | 4.9e-16 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 10 | -116.57249 | 6.2 ms | yes | 10 | -116.57249 | 5.2 ms | 1.1e-15 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | -116.57249 | 7.7 ms | yes | 14 | -116.57249 | 6.7 ms | 4.5e-12 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 10 | -116.57249 | 5.7 ms | yes | 10 | -116.57249 | 4.6 ms | nothing |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 21 | -116.57249 | 11 ms | yes | 21 | -116.57249 | 9.1 ms | 1.1e-15 |
|  | `simultaneous/joint_penalized/modes` | yes | 10 | -116.16210 | 3.2 ms | yes | 10 | -116.16210 | 3.9 ms | 4.9e-16 |
| tier4_moderate | `rtr` | no (trust region collapsed) | 40 | -9.79161 | 2827 ms | yes | 13 | -10.88075 | 148 ms | 1.9e-1 |
|  | `rtr_cross_blocks_masked` | no (trust region collapsed) | 50 | -10.73154 | 2025 ms | yes | 17 | -10.88075 | 156 ms | 1.6e-1 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 189 | -10.87531 | 2998 ms | yes | 189 | -10.87531 | 358 ms | 2.7e-12 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 72 | -10.88061 | 10662 ms | no (iteration cap) | 200 | -10.88061 | 1198 ms | 6.2e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 66 | -10.88061 | 1166 ms | yes | 92 | -10.88061 | 171 ms | 4.8e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | no (iteration cap) | 200 | -10.88034 | 2503 ms | no (iteration cap) | 200 | -10.86873 | 355 ms | 1.9e-1 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 199 | -10.87556 | 2652 ms | yes | 199 | -10.87556 | 396 ms | 1.9e-12 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 128 | -10.88061 | 2021 ms | yes | 46 | -10.88037 | 87 ms | 8.6e-4 |
|  | `simultaneous/joint_penalized/modes` | error |  |  |  | no (iteration cap) | 200 | 6.33788 | 125 ms | runs now |
|  | `rtr_restarted_from_laplace_at_eta_point` | yes | 25 | -10.88075 | 2550 ms | yes | 10 | -10.88075 | 103 ms | 2.5e-5 |
| mixed_domain_chart | `rtr` | yes | 6 | 18.17806 | 172 ms | yes | 6 | 18.17806 | 27 ms | 9.5e-8 |
|  | `rtr_cross_blocks_masked` | yes | 7 | 18.17806 | 176 ms | yes | 7 | 18.17806 | 28 ms | 5.9e-8 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 4 | 18.17810 | 17 ms | yes | 4 | 18.17810 | 6.3 ms | 1.1e-13 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 3 | 18.17810 | 83 ms | yes | 3 | 18.17810 | 8.4 ms | 9.6e-13 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 4 | 18.17810 | 16 ms | yes | 4 | 18.17810 | 6.0 ms | 2.2e-12 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 10 | 18.17810 | 31 ms | yes | 10 | 18.17810 | 11 ms | 5.2e-9 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 13 | 18.17810 | 37 ms | yes | 15 | 18.17810 | 14 ms | 2.4e-6 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 18 | 18.17810 | 51 ms | yes | 22 | 18.17810 | 20 ms | 1.8e-6 |
|  | `simultaneous/joint_penalized/modes` | yes | 3 | 22.23726 | 4.7 ms | yes | 3 | 22.23726 | 3.6 ms | 1.8e-12 |
| near_singular_omega | `rtr` | yes | 10 | -32.98432 | 81 ms | yes | 10 | -32.98432 | 21 ms | 1.7e-11 |
|  | `rtr_cross_blocks_masked` | yes | 11 | -32.98432 | 86 ms | yes | 11 | -32.98432 | 21 ms | 4.7e-9 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 136 | -32.98429 | 131 ms | yes | 136 | -32.98429 | 71 ms | 7.4e-14 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 26 | -32.98429 | 170 ms | yes | 26 | -32.98429 | 20 ms | 5.9e-14 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 26 | -32.98429 | 26 ms | yes | 26 | -32.98429 | 13 ms | 3.2e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 37 | -32.98429 | 34 ms | yes | 33 | -32.98429 | 16 ms | 1.8e-4 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 74 | -32.98428 | 62 ms | yes | 74 | -32.98428 | 35 ms | 3.9e-11 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 49 | -32.98429 | 45 ms | yes | 45 | -32.98429 | 22 ms | 9.8e-4 |
|  | `simultaneous/joint_penalized/modes` | no (iteration cap) | 200 | -19.39955 | 52 ms | no (iteration cap) | 200 | -19.36569 | 77 ms | 9.6e-3 |
| tier6_generic_ode_nonlinear | `rtr` | yes | 65 | 0.50251 | 12065 ms | yes | 25 | 0.50252 | 204 ms | 5.7e-4 |
|  | `rtr_cross_blocks_masked` | yes | 36 | 0.50251 | 12297 ms | yes | 28 | 0.50252 | 257 ms | 5.6e-4 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 11 | 0.50251 | 426 ms | yes | 11 | 0.50252 | 43 ms | 3.3e-7 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 11 | 0.50251 | 1128 ms | yes | 11 | 0.50252 | 72 ms | 3.3e-7 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 11 | 0.50251 | 420 ms | yes | 11 | 0.50252 | 43 ms | 3.3e-7 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 24 | 0.50251 | 636 ms | yes | 23 | 0.50252 | 76 ms | 2.2e-5 |
|  | `simultaneous/laplace_at_eta/zero` | no (iteration cap) | 200 | 1265.83902 | 2500 ms | no (iteration cap) | 200 | 1265.83884 | 588 ms | 0 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | no (trust region collapsed) | 60 | 1265.83902 | 715 ms | no (trust region collapsed) | 88 | 1265.83975 | 375 ms | 2.6e-7 |
|  | `simultaneous/joint_penalized/modes` | yes | 12 | 1.25887 | 390 ms | yes | 12 | 1.25889 | 21 ms | 3.4e-7 |
<!-- generated:drift:end -->

![September against October](assets/drift_september_vs_360e4956.png)

Three kinds of change:

- **Late digits, nearly everywhere.** One arm is bit for bit what it was. The closures and the
  mode searches were moved to another basis in between (issue #280), so an arm that takes the
  same path now lands on the same estimate to rounding and not to the bit. Most arms are in that
  class.
- **Paths, where a fixture has a boundary or a noise floor.** The arms that differ in
  convergence or iteration count are most of `tier4_moderate`, the RTR arms on Tier 6, and
  trust-region or zero-initialized arms elsewhere. The Levenberg–Marquardt simultaneous arms
  from the conditional modes take the iteration counts they took in September on every fixture
  but `tier4_moderate`.
- **Wall time, on the expensive fixtures.** The table's wall columns are two runs four weeks
  apart, so the bisect below re-times both ends on one day. The Tier 6 RTR fit takes a fiftieth
  of what September's code takes, and the simultaneous arm on Tier 6 and on Tier 4 about an
  eighth at an unchanged iteration count. The millisecond fits on the closed-form fixtures are
  about what they were. Which commits made the code faster was not bisected.

**September's Tier 4 points, evaluated today.** The re-audit example evaluates the Laplace
gradient and Hessian at the final points September's report records. That is the function at a
fixed point, with no optimizer path in it, so a change there is a change in what is computed and
not in where a search goes.

<!-- generated:drift-points:begin -->
September's points evaluated at `1026cbe9b1` (`reports/stationarity_reaudit.json`):

| September's final point of | smallest eigenvalue of its Omega's correlation matrix | gradient norm at 68ed316c | now | Hessian smallest eigenvalue at 68ed316c | with the modes 10^4 times tighter | now | with the modes 10^4 times tighter | largest, now |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtr` | 1.5e-9 | 4.84e1 | 1.66e1 | -3.71e3 | -1.43e3 | 3.13e-9 | 3.13e-9 | 1.05e3 |
| `rtr_cross_blocks_masked` | 3.9e-10 | 1.18e3 | 1.34e1 | -2.84e3 | -1.55e4 | 7.71e-10 | 7.71e-10 | 9.96e2 |
| `simultaneous/laplace_at_eta/modes` | 7.6e-3 | 1.71e-1 | 1.71e-1 | 2.15e-2 | 2.15e-2 | 2.15e-2 | 2.15e-2 | 1.00e3 |
| `simultaneous/laplace_at_eta/modes/exact_curvature` | 2.2e-7 | 1.68e-1 | 1.71e-1 | 1.21e-7 | 1.20e-7 | 6.06e-7 | 6.06e-7 | 1.00e3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature` | 2.5e-7 | 1.72e-1 | 1.71e-1 | -8.86e-7 | -8.87e-7 | 6.94e-7 | 6.94e-7 | 1.00e3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | 5.0e-8 | 3.72e-1 | 3.99e-1 | -3.37e-4 | -3.53e-4 | 1.33e-7 | 1.33e-7 | 1.00e3 |
| `simultaneous/laplace_at_eta/zero` | 7.3e-3 | 1.70e-1 | 1.70e-1 | 2.05e-2 | 2.05e-2 | 2.05e-2 | 2.05e-2 | 1.00e3 |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | 1.7e-7 | 1.75e-1 | 1.73e-1 | -2.05e-6 | -2.06e-6 | 4.64e-7 | 4.64e-7 | 1.00e3 |
| `rtr_restarted_from_laplace_at_eta_point` | 1.3e-7 | 9.71e-3 | 6.86e-4 | -6.05e-7 | -6.12e-7 | 3.68e-7 | 3.68e-7 | 1.00e3 |
<!-- generated:drift-points:end -->

- **RTR's two stall points were never "a negatively curved face".** When issue #275 was resolved
  the Hessian there was indefinite and moved by a factor of two or more when the conditional
  modes were converged tighter, which no property of the surface does. Today it is positive
  semidefinite at both points, the same at every mode tolerance, with gradient norms of 17 and
  13 where there were 48 and 1180. Both points have an Omega already collapsed (smallest
  correlation eigenvalue 1.5e-9 and 3.9e-10): September's RTR had driven a variance combination
  to zero far from the optimum and then could not compute the gradient that would have taken it
  out.
- **The near-zero eigenvalue is positive at every point near the optimum**, and of the size of
  Omega's smallest correlation eigenvalue there. Issue #275's converged values had either sign;
  that sign was the old closure's rounding at a singular Omega. "A stationary point on a ridge
  flat to 6e-10 of the largest curvature, slightly negative" becomes: a point on the way to the
  boundary, where the curvature along the collapse is positive and falls with the pivot.
- **The two points with Omega inside the cone are unchanged in every digit shown.** The old and
  the new closure agree where Omega is well conditioned, which is the control for the rest.

**Which commits.** `validation/scripts/joint_step_drift_bisect.py` built and ran the study at
commits between the two runs, each commit's own example against its own fixtures in a separate
worktree and target directory, and narrowed every change of six named results to a pair of
adjacent commits. Where the tree has the re-audit example (from `68ed316c`) it ran that too,
which is the evidence for the last table above. Its record is
[`reports/drift_bisect.json`](reports/drift_bisect.json); it is history and is not regenerated.

<!-- generated:drift-bisect:begin -->
Recorded 2026-10-12 by `validation/scripts/joint_step_drift_bisect.py` at `39176fec11`: 38 of the 483 candidate commits between `b264b1da14` and `360e4956c8` were built and run (646 first-parent commits in all; 0 of those tried could not be built or run).

- The build of `b264b1da14` reproduces the September report: every leaf but the wall times is identical.
- The build of `360e4956c8` reproduces the report computed at that revision (`reports/joint_simultaneous_step_spike_360e4956.json`): every leaf but the wall times is identical.
- One thread gives the same numbers as the default at both ends: yes.

| commit | what it changed | what moved at it |
|---|---|---|
| `9b2ea40df7` 2026-09-18 | Issue #190. The damped-Newton conditional-mode search now relaxes its damping on every well-predicted step. Before, the damping an indefinite cold start set stayed in place, the search crept at steepest-descent length and could stop at its iteration cap unconverged. Every arm reads its marginal objective through that search. | Tier 4 `rtr` (convergence, iterations, last rejection, objective): not converged, 40, trust-region-collapsed, -9.792 → not converged, 36, trust-region-collapsed, -9.754<br>Tier 6 `rtr`: converged, 65 → converged, 38<br>Tier 4 joint-penalized arm: error: numerical failure → not converged, 200<br>Tier 4 exact-curvature arm: converged, 72 → converged, 78 |
| `c9347b6d41` 2026-09-28 | Issue #81. The Omega block of RTR's metric is replaced by the empirical outer product of scores whenever one of its diagonal entries is negligible, which is the case at a collapsing variance. The optimizer's metric, not the objective. | Tier 4 `rtr` (convergence, iterations, last rejection, objective): not converged, 36, trust-region-collapsed, -9.754 → not converged, 45, trust-region-collapsed, -9.751 |
| `409f5ac681` 2026-10-02 | Issue #253. A `generic_ode` mode search stops at the solver's noise floor instead of spending its budget on steps the integrator's error cannot resolve. | Tier 6 `rtr`: converged, 38 → converged, 25 |
| `3ac4ed6761` 2026-10-10 | Issue #273. The conditional-mode search has a rounding floor on every kernel, so a singular Omega ends a search at its resolution instead of by rounding luck. This is the tree issue #279 measured. | Tier 4 `rtr` (convergence, iterations, last rejection, objective): not converged, 45, trust-region-collapsed, -9.751 → not converged, 45, trust-region-collapsed, -9.805 |
| `2c58ef53ee` 2026-10-10 | Issue #272. The empirical scores replace the expected Omega information only in a coordinate they inform and it does not; the rule of `c9347b6d` is narrowed. The optimizer's metric again. | Tier 4 `rtr` (convergence, iterations, last rejection, objective): not converged, 45, trust-region-collapsed, -9.805 → not converged, 46, trust-region-collapsed, -9.754 |
| `31c7687d69` 2026-10-10 | Issue #280. The single-level Laplace closure eliminates the random effects in the basis where Omega is the identity, never through `Omega^-1`, which lost the gradient in the Omega coordinates as `1/lambda_min^2`. The gradient and Hessian RTR steps on, and the ones the re-audit reads. | Tier 4 `rtr` (convergence, iterations, last rejection, objective): not converged, 46, trust-region-collapsed, -9.754 → converged, 13, -10.88<br>Hessian and gradient norm at September's Tier 4 `rtr` stall point: indefinite, 48.4 → positive semidefinite, 16.6<br>Hessian and gradient norm at September's restarted-RTR point: negative within 1e-4 of the largest, 0.00971 → positive semidefinite, 0.000686 |
| `6bb5ae1460` 2026-10-11 | Issue #280. Every conditional-mode search runs in the basis where the prior is the identity and takes a Newton step the objective can neither confirm nor refuse. The simultaneous arms' one initial mode search, and the log-determinant read at the carried eta. | Tier 4 exact-curvature arm: converged, 78 → converged, 65 |
| `f0ca19fce9` 2026-10-11 | Issue #280. The simultaneous step's own joint blocks are assembled, and its step solved, in the basis where the eta prior is the identity, with the Levenberg-Marquardt damping `lambda L^T L`. The arm's trace is identical through iteration 63 on either side of this commit; see the text. | Tier 4 exact-curvature arm: converged, 65 → not converged, 200 |

Convergence and iteration count of every arm on the three nonlinear fixtures that changed along the visited commits, with the first visited commit at each new value (in brackets where the change is not narrowed to that one commit):

| fixture | arm | outer iterations, September to `360e4956` ((no): did not converge) |
|---|---|---|
| tier4_moderate | `rtr` | 40 (no) → 36 (no) at `9b2ea40d` → 45 (no) at `c9347b6d` → 46 (no) at `2c58ef53` → 13 at `31c7687d` |
| tier4_moderate | `rtr_cross_blocks_masked` | 50 (no) → 46 (no) at `9b2ea40d` → 38 (no) at `c9347b6d` → 48 (no) at `3ac4ed67` → 61 (no) at `2c58ef53` → 26 at `31c7687d` → 17 at `6bb5ae14` |
| tier4_moderate | `simultaneous/laplace_at_eta/modes/exact_curvature` | 72 → 78 at `9b2ea40d` → 65 at `6bb5ae14` → 200 (no) at `f0ca19fc` |
| tier4_moderate | `simultaneous/laplace_at_eta/modes/secant_curvature` | 66 → 70 at `9b2ea40d` → 83 at `6bb5ae14` → 91 at `f0ca19fc` → 92 [by `360e4956`] |
| tier4_moderate | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | 200 (no) → 48 at `6bb5ae14` → 200 (no) at `f0ca19fc` |
| tier4_moderate | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | 128 → 59 at `6bb5ae14` → 79 at `f0ca19fc` → 43 [by `df6a8cf7`] → 46 [by `360e4956`] |
| tier4_moderate | `simultaneous/joint_penalized/modes` | error: numerical failure → 200 (no) at `9b2ea40d` |
| tier4_moderate | `rtr_restarted_from_laplace_at_eta_point` | 25 → 22 at `9b2ea40d` → 34 at `c9347b6d` → 21 at `3ac4ed67` → 22 at `2c58ef53` → 9 at `31c7687d` → 10 [by `360e4956`] |
| near_singular_omega | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | 37 → 36 [by `df6a8cf7`] → 33 [by `360e4956`] |
| near_singular_omega | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | 49 → 45 [by `360e4956`] |
| tier6_generic_ode_nonlinear | `rtr` | 65 → 38 at `9b2ea40d` → 25 at `409f5ac6` |
| tier6_generic_ode_nonlinear | `rtr_cross_blocks_masked` | 36 → 28 at `409f5ac6` |
| tier6_generic_ode_nonlinear | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | 24 → 23 [by `4f1bc514`] |
| tier6_generic_ode_nonlinear | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | 60 (no) → 79 (no) [by `4f1bc514`] → 50 (no) [by `8f704c23`] → 54 (no) [by `82ee1b91`] → 100 (no) at `6bb5ae14` → 88 (no) [by `df6a8cf7`] |

Wall time of six fits at the two ends, both rebuilt and run back to back on 2026-10-12:

| fit | `b264b1da14` | `360e4956c8` | ratio |
|---|---:|---:|---:|
| `rtr` on tier6_generic_ode_nonlinear | 9905 ms | 196 ms | 50.6 |
| `simultaneous/laplace_at_eta/modes` on tier6_generic_ode_nonlinear | 344 ms | 41 ms | 8.4 |
| `rtr` on tier4_moderate | 2373 ms | 142 ms | 16.7 |
| `simultaneous/laplace_at_eta/modes` on tier4_moderate | 2576 ms | 335 ms | 7.7 |
| `rtr` on tier1_well_conditioned | 28 ms | 21 ms | 1.3 |
| `simultaneous/laplace_at_eta/modes` on tier1_well_conditioned | 5.8 ms | 5.4 ms | 1.1 |
<!-- generated:drift-bisect:end -->

![the study along the history](assets/drift_bisect.png)

Reading it:

- **RTR's Tier 4 stall was issue #280.** Four commits moved where RTR stalled without making it
  converge: a conditional-mode search that converges (#190), two changes to the Omega block of
  its metric (#81, #272) and the mode search's rounding floor (#273). The fifth, `31c7687d`, is
  the one at which the Laplace closure stopped computing the gradient in the Omega coordinates
  through `Omega^-1`. At that commit RTR converges in 13 iterations and the Hessian at
  September's stall points turns from indefinite to positive semidefinite. Issue #280 was found
  and fixed on another fixture ([`validation/omega_conditioning/`](../omega_conditioning/README.md));
  this study had shown it since September and read it as a weakness of RTR that the method
  under test did not share.
- **Tier 6's 65 RTR iterations were two defects of the mode search**: one that could stop
  unconverged (#190, 65 → 38) and one that worked below the integrator's noise floor (#253,
  38 → 25). The simultaneous arm's 11 iterations did not move at either.
- **The joint-penalized arm's error on Tier 4 was the same unconverged mode search** (#190).
- **The simultaneous step's Tier 4 arms moved at its own two changes of basis.** At `6bb5ae14`
  (the mode searches and the log-determinant in the whitened basis) the trust region from the
  conditional modes converged for the first time, in 48 iterations, and the exact-curvature arm
  got faster. At `f0ca19fc` (the step's own joint blocks in that basis) the trust region from the
  modes stopped converging again and so did the exact-curvature arm, which had converged at
  every commit before it. Since issue #50's arrowhead decomposition of the mammillary kernel it
  converges again, in 47 iterations (§3c).

The exact-curvature arm on either side of each commit it moved at:

<!-- generated:drift-trace:begin -->
| boundary | iterations on which the two traces agree to six digits | build | gradient norm going into the first differing iteration | its step length | gradient norm after it | outer iterations ((no): not converged) | final merit | final smallest eigenvalue of Omega's correlation matrix | rejected trials | final damping | final gradient norm |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `9b2ea40df7` | 15 | `cc8544b96a` (before) | 6.0e0 | 1.8e-1 | 1.5e0 | 72 | -10.9329120796 | 2.2e-7 | 23 | 4.7e1 | 5.6e-3 |
|  |  | `9b2ea40df7` (at it) | 6.0e0 | 1.8e-1 | 1.5e0 | 78 | -10.9329121027 | 1.8e-7 | 29 | 1.9e4 | 3.1e-3 |
| `6bb5ae1460` | 39 | `31c7687d69` (before) | 6.1e0 | 2.0e-1 | 2.9e0 | 78 | -10.9329121027 | 1.8e-7 | 29 | 1.9e4 | 3.1e-3 |
|  |  | `6bb5ae1460` (at it) | 6.1e0 | 2.0e-1 | 2.9e0 | 65 | -10.9329122131 | 1.4e-8 | 14 | 2.2e1 | 5.4e-7 |
| `f0ca19fce9` | 64 | `3841c8e7b6` (before) | 1.9e1 | 2.6e-9 | 5.4e-7 | 65 | -10.9329122131 | 1.4e-8 | 14 | 2.2e1 | 5.4e-7 |
|  |  | `f0ca19fce9` (at it) | 1.9e1 | 1.3e-1 | 3.9e0 | 200 (no) | -10.9329122218 | 4.5e-13 | 119 | 1.0e12 | 2.6e-2 |
<!-- generated:drift-trace:end -->

Across `f0ca19fc` the two builds follow the same path for 64 iterations. At the next one the
build before it takes a step of length 2.6e-9 that brings the joint gradient norm from 19 to
5e-7 and stops, converged, with Omega's smallest correlation eigenvalue at 1.4e-8. The build at
it takes a step of length 0.13 from the same state, goes on to lower its merit by another 9e-9
nats while Omega collapses four and a half more orders of magnitude, and ends at the iteration cap with 119
trials rejected for model agreement and its damping at the ceiling.

Neither step was wrong, and neither build's verdict meant what it said. Both builds were
testing convergence on the gradient over `(theta, eta)`, which on the way to a singular Omega is
not small anywhere: going into the iteration at which they part it is 19, at a point 1e-8 nats
from where either ends. The earlier build met its tolerance at one iterate where a step of
2.6e-9 happened to put the carried `eta` back on the valley floor; with the blocks in another
basis the tenth digit of that step differed and it did not. On a fixture whose optimum has a
singular Omega, in this run, the simultaneous step does not converge under two of its four
curvature-model settings (exact curvature under Levenberg–Marquardt, the secant under the trust
region from the conditional modes), and RTR converges. The first of the two was the test and is
resolved; the second is the state the step carries and has a declared alternative. Both are
issue #282, in §3c.

What the bisect does not show: a change that is in brackets in the second table lies somewhere
before the commit named, not at it; a result that left a value and came back to it between two
visited commits was not seen; and the visited commits' wall times mean nothing, because the
builds ran alongside other work.

**What of September's page is withdrawn.**

- *"RTR stalls on Tier 4 and the simultaneous arms do not; the gap column there is RTR failing to
  get to their point."* RTR converges there since `31c7687d`, to a lower objective than any
  simultaneous arm.
- *"RTR's stall points have indefinite Hessians; they are places where the trust region shrank to
  its floor on a negatively curved face."* The Hessian at those points is positive semidefinite.
  What was indefinite was the old closure's value at a singular Omega.
- *"The restarted RTR point is a stationary point on a flat ridge, its curvature along the ridge
  slightly negative"* (issue #275's reading). The curvature there is positive and is the
  curvature along Omega's collapse; the point is on the way to a boundary, not on a ridge.
- *"On Tier 6 the masked model took fewer iterations (36 against 65); the exact cross blocks are
  not what makes RTR slow there, the mode searches are."* The second half stands and is now
  attributed (#190, #253). The first does not: the masked model takes three more.
- *"11 outer iterations against RTR's 65, 28× less wall time."* 11 against 25 and about a fifth.
- *"The exact curvature removes the tail on both tail fixtures (136 → 26, 189 → 72)."* On
  `near_singular_omega` only, in this run. Since issue #282 on both again (134 → 25, 189 → 28),
  with Tier 4's stop 1.5e-3 nats above RTR (§3c).

What stands: the Laplace-at-current-η merit reaches RTR's optimum where the optimum is interior;
the joint-penalized merit is biased; a mode search at the initial `theta` is needed on the stiff
fixture; the secant matches the exact curvature at the curvature-free cost; the trust region is
more conservative and reports its own failure; and the decision of §12, opt-in with `Rtr` the
default, which this run supports more strongly than September's did.

### 3c. The state the step carries, and what it stops on (issue #282)

§3b ends with two Tier 4 arms that do not converge and a commit, `f0ca19fc`, at which they
stopped doing so. That commit only changed the basis the step's linear algebra is done in. What
it exposed is older than it, and has two parts.

**The test.** The simultaneous step carried `eta` and declared convergence on the norm of the
merit's gradient over `(theta, eta)`. Write `p` for a pivot of Omega's factor that is going to
zero. With `eta` held fixed, the prior `0.5 eta' Omega(c)^-1 eta` has curvature of order `1/p^2`
across the valley the fit is walking down, in `eta` and in Omega's own coordinates. A step that
moves the pivot by a relative amount `d` therefore leaves the carried `eta` off the valley floor
with a gradient of order `d/p`, however good the step was: the gradient with respect to `eta` at
fixed `eta` measures how far the last step moved Omega, not how far the fit is from anything. It
is unbounded at the boundary, and a tolerance in its units is met by accident or not at all.

The fit now stops on the merit's gradient over `(theta, w)`, with `eta = B(c) w` and
`B(c) B(c)^T = Omega(c)` at every `c`: the theta gradient with the random effects moving with
Omega, and each subject's gradient per prior standard deviation. In those coordinates the prior
is `0.5 w'w` and the valley has no walls that steepen. It is the same gradient the single-level
closures eliminate in since issue #278 (`mantra-information`'s `moving_basis.rs`), computed here
from the step's own blocks by the chain rule through `(c, w) -> B(c) w`: with `g` the gradient
with respect to `eta`, the latent part is `B^T g` and an Omega coordinate `c_a` gains
`g . (dB/dc_a) w`. Those two contributions to an Omega coordinate are each of order `1/p` and
cancel to the gradient along the valley. A mode search's `eta_tolerance` is another quantity and
is as it was, and the per-subject safeguard's step cap and gradient ceiling (§11) stay lengths
in `eta`, which is what they were calibrated in.

Tier 4's exact-curvature arm, at iterations the October run and the current one share (they are
the same iterates, to the bit):

<!-- generated:stop-test:begin -->
| iteration | merit | gradient over (theta, eta), which `360e4956` stopped on | largest subject gradient in eta | gradient over (theta, w), which the fit stops on |
|---:|---:|---:|---:|---:|
| 0 | 16.24418555 | 1.8e2 | 3.8e0 | 1.8e2 |
| 5 | -5.94201511 | 1.6e1 | 2.3e0 | 2.0e1 |
| 10 | -10.61073805 | 1.3e1 | 2.8e0 | 3.6e0 |
| 15 | -10.85504075 | 1.5e0 | 3.5e-1 | 3.7e-1 |
| 20 | -10.92117018 | 6.3e0 | 1.3e0 | 4.7e-2 |
| 25 | -10.93010415 | 1.4e0 | 2.9e-1 | 8.0e-3 |
| 27 | -10.93167210 | 2.9e0 | 6.1e-1 | 6.3e-3 |
<!-- generated:stop-test:end -->

Whether a tolerance in those units is one a fit can meet is a separate question from where the
default policy stops, because the default policy also has a plateau rule. So Tier 4 carries the
three curvature-model arms again, in each state, with the objective tolerance at `1e-14` and the
plateau rule's gradient multiple at one: a fit can then end only on the gradient tolerance
(`.../gradient_test_only`). The tolerance alone did not do that: an accepted step of `3e-10`
changes the objective by exactly zero, within any objective tolerance, and in this run's first
pass the plateau rule ended the centered trust region at a gradient of 6.7e-4.

<!-- generated:gradient-test:begin -->
| state | curvature model, step control | converged | outer | gap to RTR | gradient over (theta, w) | largest subject gradient in eta | smallest eigenvalue of Omega's correlation matrix | marginal gradient norm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| centered | exact curvature, LM | yes | 46 | +1.41e-4 | 6.0e-5 | 9.7e-2 | 7.2e-6 | 1.7e-1 |
|  | secant, LM | yes | 66 | +1.44e-4 | 7.5e-5 | 5.3e-2 | 1.2e-5 | 1.7e-1 |
|  | secant, trust region | yes | 146 | +1.36e-4 | 8.2e-5 | 1.2e-2 | 9.8e-10 | 1.7e-1 |
| non-centered | exact curvature, LM | yes | 30 | +1.36e-4 | 7.3e-5 | 1.3e0 | 7.4e-8 | 1.7e-1 |
|  | secant, LM | yes | 69 | +1.37e-4 | 8.9e-5 | 2.5e-1 | 2.0e-6 | 1.7e-1 |
|  | secant, trust region | yes | 78 | +1.36e-4 | 9.2e-5 | 2.4e-1 | 7.7e-8 | 1.7e-1 |
<!-- generated:gradient-test:end -->

All six meet it, in 30 to 146 iterations, and they are at one point: between 1.36e-4 and
1.44e-4 nats above RTR's objective, on an Omega as far collapsed as RTR's or further (smallest
correlation eigenvalues from 1.2e-5 to 1e-9; RTR's is 3e-6). The gradient with respect
to `eta` is between 1e-2 and 1.3 at that point, a hundred to ten thousand times the tolerance.
(That is this run's measurement, on a gradient along a collapsing pivot, which moves with the
last bits of the arithmetic: at issue #296's record-derivative change the centered secant arm's
fell to 7e-3 at the same point, so the heavy test
`the_step_meets_its_gradient_tolerance_at_an_optimum_on_the_boundary_of_the_cone` states the
property it is for, at least ten times the tolerance.)
The marginal gradient norm is 0.17 there as it is where every other converged simultaneous arm
stops on this fixture: that is the Laplace-at-current-η merit's own stationary point, which is a
different estimator from the marginal optimum (§1), and on this fixture it lies 1.4e-4 nats
from it. The centered trust region takes the most iterations to get there, 146 against the
non-centered state's 78; that is the subject of the next paragraph.

**The state.** With the test right, the trust region from the conditional modes is the slowest
of the six on Tier 4 carrying `eta`, and it is the configuration `OptimizerKind::JointSimultaneous`
ships (§12). At issue #282's own run it did not converge at all, at a gradient above one; that
stall rested on the old mammillary kernel's last bits, and since issue #50's arrowhead
decomposition the centered step reaches the point, slowly. The slowness is the centered
parameterization of a hierarchical model meeting a variance that goes to
zero. In `(theta, eta)` the partial derivatives in Omega's coordinates are the `1/p` terms above
and the second ones `1/p^2`; they cancel only against the cross blocks between `theta` and each
`eta_i`, and the trust region's block-Jacobi metric (§1) is built without those. The other
classical parameterization carries `w` itself. The joint objective is then
`f(theta, B(c) w) + 0.5 w'w` for the observation term `f` and the Laplace term is
`0.5 ln|I + B^T A B|`: Omega enters only through the point the observation term is evaluated at,
and every block is of the order of entries of `B`, entries of `w` and the observation term's
derivatives at any pivot. It is a declared request, `FitConfig::latent_coordinates`
(`--latent-coordinates centered|non-centered`); the default is `centered`, a non-default value is
named in the result's `optimizer`, and every optimizer that carries no random effects as a state
refuses one by name. Either state stops on the same gradient.

The four arms from the conditional modes, in the October run, now, and carried non-centered:

<!-- generated:coordinates:begin -->
Simultaneous arms of `360e4956` that take the same iterations in this run for as long as both run (merit, step length and rejection of every iteration, to the bit): 0 of 55. What differs is where each stops.

| fixture | curvature model, step control | before: converged | outer | gap to RTR | centered: converged | outer | gap to RTR | gradient over (theta, w) | largest subject gradient in eta | non-centered: converged | outer | gap to RTR | gradient over (theta, w) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| issue21_six_subject_iv | curvature excluded, LM | yes | 12 | +1.7e-7 | yes | 12 | +1.7e-7 | 2.3e-3 | 5.3e-4 | yes | 15 | +3.6e-8 | 2.2e-3 |
|  | exact curvature, LM | yes | 12 | +1.6e-7 | yes | 12 | +1.6e-7 | 1.9e-3 | 2.1e-4 | yes | 14 | +3.0e-7 | 6.1e-3 |
|  | secant, LM | yes | 13 | +1.8e-8 | yes | 12 | +2.1e-7 | 4.1e-3 | 2.7e-3 | yes | 12 | +2.4e-8 | 1.0e-3 |
|  | secant, trust region | yes | 14 | +7.6e-8 | yes | 14 | +7.6e-8 | 4.9e-3 | 1.4e-3 | yes | 24 | +1.8e-8 | 4.1e-4 |
| tier1_well_conditioned | curvature excluded, LM | yes | 10 | +1.5e-6 | yes | 10 | +1.5e-6 | 2.4e-3 | 1.4e-3 | yes | 12 | +1.9e-8 | 8.4e-4 |
|  | exact curvature, LM | yes | 10 | +1.5e-6 | yes | 10 | +1.5e-6 | 2.6e-3 | 1.4e-3 | yes | 12 | +8.4e-9 | 1.1e-4 |
|  | secant, LM | yes | 10 | +1.5e-6 | yes | 10 | +1.5e-6 | 2.6e-3 | 1.4e-3 | yes | 14 | +8.4e-9 | 2.1e-5 |
|  | secant, trust region | yes | 14 | +8.4e-9 | yes | 14 | +8.4e-9 | 7.8e-5 | 3.0e-6 | yes | 16 | +8.4e-9 | 5.7e-5 |
| tier4_moderate | curvature excluded, LM | yes | 189 | +5.4e-3 | yes | 189 | +5.4e-3 | 9.9e-3 | 1.3e-4 | no (iteration cap) | 200 | +7.6e-3 | 4.4e-2 |
|  | exact curvature, LM | no (iteration cap) | 200 | +1.4e-4 | yes | 28 | +1.5e-3 | 6.3e-3 | 6.1e-1 | yes | 21 | +1.9e-4 | 6.2e-3 |
|  | secant, LM | yes | 92 | +1.4e-4 | yes | 45 | +3.1e-3 | 7.3e-3 | 4.4e-4 | yes | 33 | +4.1e-3 | 8.6e-3 |
|  | secant, trust region | no (iteration cap) | 200 | +1.2e-2 | yes | 47 | +1.5e-3 | 8.3e-3 | 4.9e-3 | yes | 63 | +1.6e-4 | 5.0e-3 |
| mixed_domain_chart | curvature excluded, LM | yes | 4 | +3.7e-5 | yes | 4 | +3.7e-5 | 4.3e-3 | 2.5e-4 | yes | 13 | +3.7e-5 | 8.1e-3 |
|  | exact curvature, LM | yes | 3 | +3.6e-5 | yes | 3 | +3.6e-5 | 4.8e-5 | 8.0e-6 | yes | 4 | +3.6e-5 | 1.0e-3 |
|  | secant, LM | yes | 4 | +3.6e-5 | yes | 4 | +3.6e-5 | 7.4e-5 | 3.0e-5 | yes | 10 | +3.7e-5 | 2.0e-3 |
|  | secant, trust region | yes | 10 | +3.6e-5 | yes | 10 | +3.6e-5 | 1.6e-4 | 1.1e-4 | yes | 8 | +3.6e-5 | 1.3e-3 |
| near_singular_omega | curvature excluded, LM | yes | 136 | +3.2e-5 | yes | 134 | +3.2e-5 | 1.0e-2 | 1.3e-3 | yes | 55 | +3.5e-5 | 4.9e-3 |
|  | exact curvature, LM | yes | 26 | +3.6e-5 | yes | 25 | +2.4e-5 | 9.6e-3 | 5.3e-3 | yes | 25 | +3.7e-5 | 2.4e-3 |
|  | secant, LM | yes | 26 | +3.8e-5 | yes | 26 | +3.8e-5 | 7.6e-3 | 1.1e-3 | yes | 57 | +3.6e-5 | 2.0e-3 |
|  | secant, trust region | yes | 33 | +3.7e-5 | yes | 33 | +3.6e-5 | 3.5e-3 | 1.4e-3 | yes | 50 | +3.8e-5 | 5.8e-3 |
| tier6_generic_ode_nonlinear | curvature excluded, LM | yes | 11 | -1.2e-8 | yes | 11 | -1.2e-8 | 3.1e-4 | 2.1e-4 | yes | 36 | -2.6e-8 | 1.9e-3 |
|  | exact curvature, LM | yes | 11 | -1.2e-8 | yes | 11 | -1.2e-8 | 2.4e-4 | 1.5e-4 | yes | 32 | -3.2e-8 | 1.3e-3 |
|  | secant, LM | yes | 11 | -1.1e-8 | yes | 11 | -1.1e-8 | 2.4e-4 | 1.5e-4 | yes | 34 | -3.1e-8 | 8.5e-3 |
|  | secant, trust region | yes | 23 | -3.2e-8 | yes | 23 | -3.2e-8 | 3.5e-4 | 1.5e-4 | yes | 50 | +1.3e-6 | 9.7e-3 |
<!-- generated:coordinates:end -->

![the two states, and the gradients on Tier 4](assets/latent_coordinates.png)

The right-hand panel is the exact-curvature arm of the table before last, the one that can end
only on its gradient tolerance, in both states, with the October run's gradient over
`(theta, eta)` on the same fixture and settings behind it.

Reading it:

- **No path changed at issue #282.** At that issue's own run
  (`reports/joint_simultaneous_step_spike_1026cbe9.json`) every simultaneous arm of the October
  run took the same iterations for as long as both lasted, and off Tier 4 an arm stopped within
  two iterations of where it did; one stopped later, the trust region from zero on Tier 4 (47 for
  46). In the current run none of the 55 paths is the October run's to the bit (the table's first
  line): the commits since moved the arithmetic's last bits, the mammillary kernel among them,
  and the counts above are this run's.
- **On Tier 4 the two Levenberg–Marquardt arms with a curvature model now stop**, the exact
  model at 28 iterations where it ran to the cap and the secant at 45 where it took 92. Their
  gradient over `(theta, w)` is under 1e-2 there, and the largest subject gradient in `eta` is
  0.6 and under 1e-2. They stop 1.5e-3 and 3e-3 nats above RTR, earlier and so higher than the 1.4e-4
  both reached in the October run. That is the default plateau rule, not the gradient test: it
  ends a fit at an accepted step that gains under `objective_tolerance (1 + |merit|)`, 1.2e-3
  nats here, once the gradient is under a hundred times its tolerance, and the gradient over
  `(theta, eta)` had kept that gate shut. A caller who wants the last 1e-3 nats asks for a
  tighter objective tolerance and gets the table above.
- **Carried non-centered, the shipped configuration converges on Tier 4**: 63 iterations, 1.6e-4
  nats above RTR, against the centered state's 47 and 1.5e-3 (the iteration cap and 1.2e-2 at
  issue #282's run, 48 and 5e-4 non-centered). The exact model converges in 21, 2e-4 nats above
  RTR; the closest any arm under the default stopping policy gets on this fixture is the centered
  trust region from zero, 1.5e-4.
  Without a curvature model the non-centered step does not converge there in 200 iterations,
  and the secant under Levenberg–Marquardt stops early, 4e-3 nats up.
- **Away from the boundary the non-centered state is the slower one.** On Tier 6 it takes 32 to
  36 iterations where the centered state takes 11, and 50 under the trust region for 23. On
  `near_singular_omega` the secant takes 57 for 26 and the trust region 50 for 33, though the
  curvature-free arm takes 55 for 134. On the three closed-form fixtures it is between two
  fewer and ten more. It reaches the same fixed points: every converged non-centered arm off
  Tier 4 is within 5e-5 nats of RTR. That is the usual trade between the two parameterizations:
  where each subject's data inform its random effects, `eta` and Omega are the nearly
  independent pair and `w` and Omega are not.
- **So `centered` stays the default** (decided 12 October 2026), which keeps every existing
  fit on its path, and `non-centered` is the declared alternative for a fit whose boundary
  diagnostics report a variance, or a combination of random effects, going to zero. RTR remains
  the better method on such a fixture (§3a): it converges in 13 iterations, to the marginal
  optimum itself.

What this does not show. There is no rule here for choosing the state from the data, and no
switch between them inside a fit. The comparison is six fixtures. §§6-13's calibration-ladder
results were computed with the earlier test and have not been re-run; the unit tests they rest
on (the Tier 2 runaway and safeguard tests of §§10-11) pass unchanged under the new one.

Checked by `crates/mantra-fit/src/joint_simultaneous.rs`'s tests: the gradient the fit stops on
is the same number whichever state it is computed from, on a one-class and a mixture plan, and
is not the gradient over `(theta, eta)`; the merit's gradient and the model's blocks against
finite differences in both states; the two states reach the same fixed point; and, in
`just check-heavy`, what the table of arms that can end only on their gradient tolerance shows
(the four Levenberg–Marquardt arms meet it at one point, the centered trust region does not and
the non-centered one does). `mantra-information`'s tests check the
non-centered blocks and Laplace term against finite differences down to a pivot of `1e-10`.

## 4. Q2: cross-block curvature on and off

<!-- generated:q2-iterations:begin -->
| fixture | `rtr` iterations | masked iterations | masked objective minus `rtr`'s (nats) |
|---|---:|---:|---:|
| issue21_six_subject_iv | 15 | 16 | +7.8e-14 |
| tier1_well_conditioned | 10 | 11 | -2.7e-10 |
| tier4_moderate | 13 | 17 | -2.3e-6 |
| mixed_domain_chart | 6 | 7 | -4.9e-8 |
| near_singular_omega | 10 | 11 | -6.2e-10 |
| tier6_generic_ode_nonlinear | 25 | 28 | -3.9e-8 |
<!-- generated:q2-iterations:end -->

<!-- generated:q2-coupling:begin -->
| coupling of the exact IFT Hessian, issue #21's fixture | at the start | at the RTR optimum |
|---|---:|---:|
| Frobenius norm of the off-diagonal blocks over that of the diagonal blocks | 0.858 | 0.003 |
| cosine between the full and the block-diagonal Newton directions | 0.867 | 1.000 |
<!-- generated:q2-coupling:end -->

![cross-block coupling](assets/cross_block_coupling.png)

The coupling is large where a fit starts and vanishes at the optimum. With the cross blocks of
its Hessian model zeroed, RTR takes one more iteration on four fixtures, four more on Tier 4 and
three more on Tier 6, and ends at the same point every time (within 5e-6 nats). Issue #21's
premise that block-diagonal curvature forces a zig-zag is not what these fixtures show: the trust
region absorbs the missing blocks for a handful of iterations. September's run had the masked
model ahead on Tier 6 (36 iterations against 65) and the two RTR arms stalling at different
points on Tier 4; neither survives at the current tree (§3b).

## 5. Research questions and their answers

The questions the method was developed against, in the order the evidence argued for, each
with its answer at the current tree; September's numbers are in §3b beside the current ones.
There is no occasion-level fixture (the IOV substrate is `validation/iov_fitting/`).

1. **Does a model of the log-determinant curvature remove the tail? Yes**
   (`LogDetCurvature::Exact`,
   `subject_half_logdet_jet_at`). On `near_singular_omega` it removes the tail (134 → 25
   iterations, the same fixed point; 136 → 26 in the earlier runs). On Tier 4 it took 189 → 72
   in September, did not converge in 200 iterations in the October run before issue #282, and
   takes 28 since (§3, §3b, §3c). The Hessian-graded
   fourth-order pass per subject per trial costs between about the same as the curvature-free
   pass and four times it (cost table, §3).
2. **Does a per-subject SR1 secant of the log-determinant blocks match it at lower cost? Yes,
   and it is the default curvature** (`LogDetCurvature::Secant`, `J`'s Hessian exact). In
   September it was within one iteration of the exact model's on five fixtures (66 against 72 on
   Tier 4) at the curvature-free cost, which is why it is the default
   curvature for (3) and (4) and for the shipped optimizer (§12). At the current tree it is
   within one iteration of the exact model on five fixtures, takes 45 iterations to its 28 on
   Tier 4, and still costs what the curvature-free arm costs per trial. `Exact` stays as the
   reference model.
3. **Is a Steihaug–Toint trust region on the joint step more robust? Mixed** (tCG against the arrow
   operator, one `q x q` solve per subject in the preconditioner, `fit_rtr`'s own radius rule)
   converges to the same fixed points as Levenberg–Marquardt everywhere it converges, at more
   iterations (tCG's forcing rule is more conservative). Its win is Tier 6's zero-initialization
   case: a run to the iteration cap becomes a `TrustRegionCollapsed` report (after 88 iterations
   now, 60 in September). Its loss was `tier4_moderate` from the conditional modes, where
   carrying `eta` it did not confirm convergence in 200 iterations in any run before issue #50's
   arrowhead decomposition of the mammillary kernel; it converges there now in 47, from zero in
   87 (128 in September), and carried non-centered from the modes in 63 (§3c). The robustness
   story is therefore initialization-dependent, and on that fixture dependent on the last bits
   of the arithmetic, not uniformly better than LM.
4. **Does the method hold up across the calibration ladder? On three tiers of four, at smoke
   and full scale.** `--population-optimizer joint-simultaneous` (§6):
   Tiers 0/1/6 match RTR's coverage counts and, to the precision §6 gives, its bias at full
   scale. Tier 2's gap is confirmed real at full scale (non-converged replicates and
   systematically low coverage across every parameter, §6), not the smoke run's Monte Carlo
   noise. `TrustRegion` (not `LevenbergMarquardt`) is the harness default: Levenberg-Marquardt
   fails Tier 2 replicates outright at smoke scale and the trust region does not (§6), the
   reverse ranking from `tier4_moderate` above.
5. **Should it ship? Opt-in, with `Rtr` the default (§12).** Tier 2's gap is a real
   convergence-budget property of the method on that fixture, not noise.
   `OptimizerKind::JointSimultaneous` shipped opt-in with `Rtr` the default, and Tier-2-like
   regimes documented as where `Rtr` should be preferred. Tier 4 at the current tree is a second
   such regime: an optimum on the boundary of the positive-definite cone (§3a), for which
   `--latent-coordinates non-centered` is the declared alternative within this method (§3c).
   (`fit_rtr`'s ungated plateau convergence, the side discovery, is fixed as #178.)
6. **An occasion-level version: not built.** The joint row band exists
   (`conditional_nll_occasion_aware_joint_gradient_hessian`), but the Laplace-at-η merit needs
   third-order occasion derivatives at points that are not modes, which exist only for the
   analytical one-compartment kernel. Issue #193 measured what such a step could save first: the
   inner mode searches are 12% of an iteration of the K = 181 occasion fit, the closure and the
   metric the rest (`validation/occasion_logdet_backend_spike/README.md`, "Issue #193"), so it was
   closed without building one.

## 6. Monte Carlo on the calibration ladder

*This section is the calibration ladder's own reports of September 2026
(`validation/calibration_ladder/reports/`), computed with September's optimizers and not re-run
for issue #279. Where it compares with "the single-fixture spike" it means September's run of the
study above (§3b); `just evidence-age --path validation/calibration_ladder` says how far behind
the source those reports are.*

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
**smoke** slice (20 replicates/tier, 5 for Tier 6, `just calibration-ladder-joint-simultaneous-smoke`)
and the **full** slice (500/500/500/30, `just calibration-ladder-joint-simultaneous`, hours) are
run at the same seed (20260910) as their paired `Rtr` arms.

**Step control: `TrustRegion`, not `LevenbergMarquardt`, by this measurement.**

<!-- generated:ladder-step-control:begin -->
Measured at smoke scale on Tier 2: Levenberg-Marquardt fails 2 of 20 replicates outright (`numerical failure: the damped joint Hessian is not positive definite at any damping up to 1e12`); the trust region completes 20 of 20.
<!-- generated:ladder-step-control:end -->

This is the opposite ranking from `validation/optimizer_scaling`'s Tier 4 fixture (§5 item 3,
`D = 13` mammillary, not a ladder tier), where the trust region failed to confirm convergence
while Levenberg–Marquardt reached the fixed point cleanly. Neither control dominates the other in
general; `TrustRegion` is the harness's default because it is strictly better on *these* tiers,
measured, not asserted.

**Results (smoke).**

<!-- generated:ladder-smoke:begin -->
| tier | arm | converged | mean wall | mean outer it. |
|---|---|---:|---:|---:|
| 0 (`tier0_normal_intercept`) | `rtr` | 20/20 | 239 ms | 9.0 |
|  | `joint_simultaneous` | 20/20 | 125 ms | 9.3 |
| 1 (`tier1_1cmt_iv_rich`) | `rtr` | 20/20 | 188 ms | 10.8 |
|  | `joint_simultaneous` | 20/20 | 357 ms | 11.8 |
| 2 (`tier2_1cmt_oral_sparse`) | `rtr` | 20/20 | 230 ms | 12.7 |
|  | `joint_simultaneous` | 17/20 | 405 ms | 51.1 |
| 6 (`tier6_mm_oral_sparse`) | `rtr` | 5/5 | 7252 ms | 32.4 |
|  | `joint_simultaneous` | 5/5 | 728 ms | 25.4 |
<!-- generated:ladder-smoke:end -->

Measured, from `reports/joint_simultaneous_comparison_smoke.json` in the calibration ladder's
reports and the two verification reports beside it:

<!-- generated:ladder-smoke-facts:begin -->
- Tier 0: 20 of 20 replicates converged under both arms; their largest estimate difference is 1.0e-6 in absolute value and their objective gaps are between 5.7e-14 and 8.7e-12 nats in absolute value. The 95% coverage counts are identical on every parameter and the mean absolute relative bias differs by at most 0.0000 percentage points.
- Tier 1: 20 of 20 replicates converged under both arms; their largest estimate difference is 5.6e-4 in absolute value and their objective gaps are between 4.2e-6 and 1.2e-5 nats in absolute value. The 95% coverage counts are identical on every parameter and the mean absolute relative bias differs by at most 0.0046 percentage points.
- Tier 6: 5 of 5 replicates converged under both arms; their largest estimate difference is 1.1e-3 in absolute value and their objective gaps are between 1.1e-7 and 4.4e-6 nats in absolute value. The 95% coverage counts are identical on every parameter and the mean absolute relative bias differs by at most 0.0031 percentage points.
- Tier 2: the joint arm does not confirm convergence on 3 of 20 replicates (RTR on 0); it takes 51.1 mean outer iterations against RTR's 12.7.
- Tier 2, the replicates the joint arm does not confirm (0, 6, 8): objective gaps 10.36, 0.12, 3.43 nats, `V` off by up to 2.0, joint evaluations 251, 155, 201.
- Tier 2, the 17 replicates both arms converged on: objective gaps between 1.8e-4 and 1.6e-1 nats, largest estimate difference 0.064; joint evaluations of the joint arm's converged replicates 19 to 33; `final_eta_distance_to_modes` 0.010 to 0.074.
- Tier 2, mean absolute relative bias of `omega_covariance[ETA_V,ETA_CL]`: 26.28% for RTR and 33.52% for the joint arm.
- Tier 2, `CL` empirical 95% coverage: 18/20 for RTR and 18/20 for the joint arm, whose Wilson interval is [0.699, 0.972].
- `verify_calibration_ladder.py` on the joint arm's report fails 0 of Tier 2's 8 coverage gates.
- The same check on RTR's own report fails 0 of 8.
- Tier 6 mean wall time: 7252 ms for RTR and 728 ms for the joint arm, 10.0 times faster.
- The converged simultaneous Laplace arms on this study's closed-form fixtures carry eta 2.7e-4 to 3.1e-3 from the modes (current run of §§1-5).
<!-- generated:ladder-smoke-facts:end -->

- **Tiers 0, 1, 6: the joint arm matches RTR on every replicate both arms converged on** to the
  precision the first three measured lines give, with identical coverage counts. Tier 6's wall
  time drops by the factor given there, in the same direction as the single-fixture study's
  nonlinear fixture (§3b).
- **Tier 2: a convergence-budget gap, and a smaller difference at the fixed point.** The
  replicates the joint arm does not confirm are the ones with the large disagreement with RTR
  (their objective gaps and `V` differences are in the Tier 2 lines above). The replicates both
  arms converged on are much closer, and still not as close as Tiers 0, 1 and 6: their objective
  gaps and estimate differences are orders of magnitude above those tiers'. That is the
  Laplace-at-current-η merit being a distinct estimator from the marginal objective (§1) with its
  carried `eta` off the modes (`final_eta_distance_to_modes`), larger on Tier 2 than on the
  closed-form fixtures of §3 for a reason not measured independently. The unconfirmed replicates
  need many more joint evaluations than the converged ones, which is the tCG forcing rule needing
  far more outer iterations on some Tier 2 datasets than others. The mean-absolute-bias table
  includes the unconfirmed replicates, so a bias claim from this smoke slice would be premature
  either way.
- **One coverage check fails, at the edge, at n = 20.** The Wilson interval of `CL`'s empirical
  95% coverage just misses containing the nominal 0.95.
  `verify_calibration_ladder.py --report calibration_ladder_joint_simultaneous_smoke.json`
  reports this honestly as a failing check (`tier2_coverage_wilson_ci_contains_nominal_CL`) rather
  than being silently passed — n = 20 is exactly the regime this check is built to be permissive
  at, not immune to a single unlucky miss, and three of the twenty replicates are the
  non-converged points above. Whether this is Monte Carlo noise or a real coverage cost of the
  fixed point is the question the full run answers (below).

**Results (full).**

<!-- generated:ladder-full:begin -->
| tier | arm | converged | mean wall | mean outer it. |
|---|---|---:|---:|---:|
| 0 (`tier0_normal_intercept`) | `rtr` | 500/500 | 184 ms | 8.8 |
|  | `joint_simultaneous` | 500/500 | 94 ms | 9.2 |
| 1 (`tier1_1cmt_iv_rich`) | `rtr` | 500/500 | 178 ms | 10.8 |
|  | `joint_simultaneous` | 500/500 | 159 ms | 11.7 |
| 2 (`tier2_1cmt_oral_sparse`) | `rtr` | 489/500 | 222 ms | 14.6 |
|  | `joint_simultaneous` | 428/500 | 215 ms | 47.9 |
| 6 (`tier6_mm_oral_sparse`) | `rtr` | 29/30 | 6272 ms | 32.5 |
|  | `joint_simultaneous` | 29/30 | 1016 ms | 30.1 |
<!-- generated:ladder-full:end -->

Measured, from `reports/joint_simultaneous_comparison_full.json` and the verification reports:

<!-- generated:ladder-full-facts:begin -->
- Tier 0: 500 of 500 replicates converged under both arms; their largest estimate difference is 1.4e-5 in absolute value and their objective gaps are between 0 and 9.7e-11 nats in absolute value. The 95% coverage counts are identical on every parameter and the mean absolute relative bias differs by at most 0.0000 percentage points.
- Tier 1: 500 of 500 replicates converged under both arms; their largest estimate difference is 7.7e-4 in absolute value and their objective gaps are between 2.9e-6 and 1.5e-5 nats in absolute value. The 95% coverage counts are identical on every parameter and the mean absolute relative bias differs by at most 0.0022 percentage points.
- Tier 6: 28 of 30 replicates converged under both arms; their largest estimate difference is 6.7e-4 in absolute value and their objective gaps are between 5.6e-8 and 7.5e-6 nats in absolute value. The 95% coverage counts are identical on every parameter and the mean absolute relative bias differs by at most 0.0012 percentage points.
- Tier 2: the joint arm does not confirm convergence on 72 of 500 replicates (RTR on 11); it takes 47.9 mean outer iterations against RTR's 14.6.
- Tier 2, the 420 replicates both arms converged on: objective gaps between 1.8e-4 and 4.5e-1 nats, largest estimate difference 0.321; joint evaluations of the joint arm's converged replicates 16 to 60; `final_eta_distance_to_modes` 0.009 to 0.139.
- Tier 2, mean absolute relative bias of `omega_covariance[ETA_V,ETA_CL]`: 30.19% for RTR and 34.99% for the joint arm.
- Tier 2, `CL` empirical 95% coverage: 464/500 for RTR and 446/500 for the joint arm, whose Wilson interval is [0.862, 0.916].
- `verify_calibration_ladder.py` on the joint arm's report fails 6 of Tier 2's 8 coverage gates (`CL`, `V`, `Ka`, `omega_variance[ETA_CL]`, `omega_covariance[ETA_V,ETA_CL]`, `omega_variance[ETA_V]`).
- The same check on RTR's own report fails 2 of 8 (`CL`, `omega_variance[ETA_CL]`).
- Tier 6 mean wall time: 6272 ms for RTR and 1016 ms for the joint arm, 6.2 times faster.
<!-- generated:ladder-full-facts:end -->

Tier 2 by parameter (95% coverage counts of `n` = replicates requested, with every replicate that
produced no estimate counted as a miss):

<!-- generated:ladder-full-tier2:begin -->
| Tier 2 parameter | coverage, RTR | coverage, joint | mean absolute bias, RTR | mean absolute bias, joint |
|---|---:|---:|---:|---:|
| `CL` | 464/500 | 446/500 | 4.04% | 4.43% |
| `V` | 469/500 | 451/500 | 4.62% | 5.11% |
| `Ka` | 473/500 | 462/500 | 4.23% | 4.39% |
| `SIGMA_ADD` | 472/500 | 466/500 | 22.03% | 22.46% |
| `SIGMA_PROP` | 475/500 | 460/500 | 17.32% | 19.60% |
| `omega_variance[ETA_CL]` | 460/500 | 455/500 | 22.41% | 22.06% |
| `omega_covariance[ETA_V,ETA_CL]` | 468/500 | 443/500 | 30.19% | 34.99% |
| `omega_variance[ETA_V]` | 469/500 | 464/500 | 21.15% | 21.15% |
<!-- generated:ladder-full-tier2:end -->

- **Tiers 0, 1, 6 confirm the smoke result.** Coverage counts are identical in both arms on every
  parameter and the bias differences are the ones in the measured lines. RTR's own full-scale
  verification (`calibration_ladder_verification_full.json`) already fails coverage gates on
  Tiers 0 and 1, and so does the joint arm's on the same ones: a shared, paired-seed artifact of
  the ladder's own methodology, not new.
- **Tier 2's gap is real, not Monte Carlo noise.** The joint arm confirms convergence on fewer
  replicates than RTR at several times the mean outer-iteration count, and its coverage is lower
  on every Tier 2 parameter (the table above), failing more of the coverage gates than
  RTR's own run does. Mean absolute relative bias is also worse on the joint arm for most Tier 2
  parameters. Full data:
  `validation/calibration_ladder/reports/calibration_ladder_joint_simultaneous_full.json`,
  `..._full_verification_full.json`, `joint_simultaneous_comparison_full.json`.

**What this settles, for issue #21's decision:** Tier 2's convergence-budget gap and coverage
miss are a real property of the method at the ladder's 250-iteration cap, not smoke-scale noise:
an `OptimizerKind` variant of it should not become a default production path without first
addressing it (larger iteration budget for the joint arm, a better `eta` predictor to shorten the
tCG forcing-rule tail, or accepting `Rtr` as the sole production path for Tier 2's regime; §12
takes the last). The `eta` displacement from the conditional modes is small on the closed-form
fixtures of §3 and larger on Tier 2's converged replicates (measured lines above).

## 7. The cross-eta log-determinant block on an ODE fixture

The `generic_ode` fixtures of this study have exactly one random effect, so
`subject_half_logdet_jet_at`'s cross-eta block (`eta_hessian[k][l]`, `k != l`) would be checked
against finite differences only on closed-form kernels, never together with adaptive-solver (ODE)
sensitivities, the regime nonlinear PK models with correlated IIV exercise.
`population_conditional_nll_closure.rs`'s `logdet_fixtures()` therefore includes
`fixtures/two_compartment_iv_bolus_correlated_etas.model.json` (the same two-compartment IV bolus
dynamics, with a second lognormal random effect on `V1` correlated with `ETA_CL` at 0.4). Both finite-difference oracles pass, including the
one that exercises the cross-eta block directly; the new fixture needed its own (still tight,
5e-5 vs. the existing single-eta fixture's 1e-5) tolerance in the gradient-vs-value-FD check,
justified by a step-size scaling probe showing the residual discrepancy is non-monotonic in `h` —
the signature of adaptive-solver noise, not FD truncation or a formula error.

It is not among this study's `build_fixtures`: the model's companion events file has only
one subject, and a 2x2 correlated Omega needs at least 3 free log-Cholesky coordinates' worth of
subjects to be population-identifiable (`fit_rtr` fails outright with exactly that validation
error against it). Adding it here needs a freshly simulated multi-subject dataset
(`build_tier6_fixture`'s pattern), not a reuse of the single-subject events file; it is not done,
and the unit-test coverage above is what was tracked.

## 8. The joint optimizer's knobs: a smoke-scale sweep

**Method.** Is Tier 2's convergence-budget gap intrinsic to the method or an artifact of the
harness's knob choices? The calibration-ladder harness exposes `JointSimultaneousConfig`'s
`logdet_curvature` and `eta_initialization` as `--logdet-curvature secant|exact` and
`--eta-initialization conditional-modes|zero`, defaulting to `Secant` and `ConditionalModes`, so
an invocation without them reproduces §6 byte for byte. `merit` stays `LaplaceAtCurrentEta`
(`JointPenalized` is biased everywhere).

This section sweeps all 2×2×2 = 8 combinations of `{step_control} × {logdet_curvature} ×
{eta_initialization}` at smoke scale (n = 20/20/20/5, seed 20260910, same RTR baseline as §6:
`calibration_ladder_smoke.json`; its Tier 2 row is in §6's smoke table), to see
whether any combination closes Tier 2's gap. Only Tier 2 is examined —
Tiers 0/1/6 already match RTR regardless of these knobs (§6). Promotion bar, fixed before running
the sweep: a combination is worth a full-scale (n = 500) confirmation if it reaches **convergence
≥ 19/20 or all 8 of Tier 2's coverage gates pass** at smoke scale.

**How a fit error is counted.** Levenberg–Marquardt's outright numerical failures (`the damped
joint Hessian is not positive definite at any damping up to 1e12`, §5 item 4) produce
`status: "fit_error"` replicate records with no `per_parameter` block at all.
`compare_calibration_ladder_arms.py` originally excluded those records from `coverage_95`'s
denominator rather than counting them as uncovered, so its printed numbers for a
Levenberg–Marquardt arm looked artificially clean. That contradicts AGENTS.md's invariant that
estimator failures stay in denominators: a replicate that produced no estimate at all cannot be
credited as "covered." The script counts them since `a7f4ea90` (issue #179), but the
`joint_simultaneous_comparison_smoke_*.json` reports of this sweep were written before it. The
table below therefore reports figures recomputed from each arm's raw per-replicate report
(`calibration_ladder_joint_simultaneous_smoke_*.json`), treating every `fit_error` record as an
uncovered miss on every parameter and as a non-convergence in the overall count. A coverage gate
passes when the Wilson interval of the empirical 95% coverage contains 0.95, for every one of the
eight Tier 2 parameters; that is stricter than `verify_calibration_ladder.py`'s smoke mode,
which does not gate boundary-constrained parameters (§12's column counts the verifier's).

**Results (smoke), honest accounting.** The first row is the default configuration (trust region,
secant, conditional modes).

<!-- generated:sweep:begin -->
| step control | logdet curvature | eta init | fit errors | converged/20 | mean outer it. | coverage gates passing/8 |
|---|---|---|---:|---:|---:|---:|
| trust-region | secant | conditional-modes | 0/20 | 17/20 | 41.1 | 6/8 |
| trust-region | secant | zero | 0/20 | 17/20 | 49.2 | 6/8 |
| trust-region | exact | conditional-modes | 0/20 | 17/20 | 42.1 | 6/8 |
| trust-region | exact | zero | 0/20 | 16/20 | 54.9 | 3/8 |
| levenberg-marquardt | secant | conditional-modes | 2/20 | 17/20 | 40.9 | 3/8 |
| levenberg-marquardt | secant | zero | 3/20 | 17/20 | 33.4 | 0/8 |
| levenberg-marquardt | exact | conditional-modes | 2/20 | 17/20 | 23.8 | 3/8 |
| levenberg-marquardt | exact | zero | 3/20 | 17/20 | 13.6 | 0/8 |
<!-- generated:sweep:end -->

Mean outer iterations are over replicates that actually completed (`fit_error` records have no
iteration count). Measured:

<!-- generated:sweep-facts:begin -->
- The best convergence is 17/20, reached by 7 of the 8 combinations (the default among them: yes). The best coverage-gate count is 6/8, reached by 3: trust-region + secant + conditional-modes; trust-region + secant + zero; trust-region + exact + conditional-modes.
- Fit errors of Levenberg-Marquardt: levenberg-marquardt + secant + conditional-modes 2/20; levenberg-marquardt + secant + zero 3/20; levenberg-marquardt + exact + conditional-modes 2/20; levenberg-marquardt + exact + zero 3/20. Trust-region: 0 of 20 on every combination.
- Mean outer iterations among completed replicates: default 41.1; trust-region + secant + zero 49.2; trust-region + exact + conditional-modes 42.1; trust-region + exact + zero 54.9; levenberg-marquardt + secant + conditional-modes 40.9; levenberg-marquardt + secant + zero 33.4; levenberg-marquardt + exact + conditional-modes 23.8; levenberg-marquardt + exact + zero 13.6.
- Mean wall per Tier 2 replicate, trust region: default 199 ms; trust-region + secant + zero 207 ms; trust-region + exact + conditional-modes 324 ms; trust-region + exact + zero 373 ms.
- The worst parameter's mean absolute relative bias across the eight combinations is between 25.0% and 35.4%.
<!-- generated:sweep-facts:end -->

- **No combination crosses the promotion bar.** None reaches 19/20 converged or all 8 coverage
  gates. Tier 2's convergence-budget gap is not an artifact of `logdet_curvature` or
  `eta_initialization` — it persists under every choice of either knob.
- **`Levenberg-Marquardt`'s hard-failure rate is a property of step control, not curvature or eta
  initialization**, present under all four `logdet_curvature`/`eta_initialization` pairings —
  consistent with §5 item 4's original finding. Once its `fit_error` replicates are counted as
  uncovered rather than excluded, `Levenberg-Marquardt` has the *worst* coverage of the eight
  combinations (the table), not the best — the opposite of what the comparison script's original
  output suggested for this arm.
- **`trust-region` + `exact` + `zero` is the worst trust-region combination on every axis** —
  fewest converged, most iterations, highest wall time and fewest coverage gates (the table and
  the measured lines) — an interaction between zero-initialization and the exact curvature
  model's extra cost worth avoiding, not a candidate for anything.
- **`trust-region` + `secant` + `zero` and `trust-region` + `exact` + `conditional-modes` match
  the default's coverage-gate count and convergence** but at higher cost (more mean outer
  iterations, and `exact`'s per-trial Hessian pass raises wall time) — no improvement, just
  different failing parameters at the same rate.
- The mean absolute relative bias of the worst parameter (always
  `omega_covariance[ETA_V,ETA_CL]`) is similar across all eight combinations, inflated by the
  same non-converged and failed replicates §6 already attributed this to — bias is not a
  differentiator among these knobs either.

**What this settles, for issue #21's decision:** neither `logdet_curvature` nor `eta_initialization`
closes Tier 2's convergence-budget gap, at any of the four combinations tested against either step
control. The gap is a property of the joint-simultaneous method and/or its step control on this
fixture, not a hyperparameter artifact. The default (`TrustRegion` + `Secant` +
`ConditionalModes`) is the best-supported configuration among the eight tested, and no combination
crosses the promotion bar, so **no full-scale confirmation run is warranted from this sweep**
(unlike §6, where the smoke-scale signal was confirmed, not ruled out, at full scale). It leaves a
larger iteration cap, a better `eta` predictor, or `Rtr` as the sole production path for Tier 2's
regime, with two avenues ruled out.

## 9. An information-geometry candidate for Tier 2: a Schur-corrected trust-region metric — measured, and it does not help

**Motivation.** §8 ruled out `logdet_curvature`/`eta_initialization`, leaving the trust-region
step's own preconditioner as the remaining unexamined piece. `BlockJacobiMetric`
(`crates/mantra-fit/src/joint_simultaneous.rs`), the metric `JointStepControl::TrustRegion`'s
Steihaug-Toint tCG solve is preconditioned with, sums each subject's `theta`-`theta` block and
factors each subject's `eta`-`eta` block completely independently — the `theta`-`eta` coupling
block (`cross`) is never read by this metric at all, even though the arrow operator it
preconditions uses it fully. Tier 2 has a real correlated `Omega` (`omega_covariance[ETA_V,ETA_CL]`
carries the worst bias of any Tier 2 parameter across every §8 combination), so a metric
blind to that coupling is a plausible, information-geometry-motivated culprit: `arrow_step`'s
`LevenbergMarquardt` path already computes the *exact* Schur complement of this coupling every
iteration (`schur = theta_hessian − cross · eta_hessian⁻¹ · crossᵀ`) — the marginal curvature in
`theta` after eliminating `eta`'s local curvature, the same object RTR computes exactly via a full
IFT mode re-solve. `BlockJacobiMetric` was simply missing the equivalent correction.

**Implementation.** A `TrustRegionMetric` enum (`BlockJacobi`, the default; `SchurCorrected`, the
theta-theta block corrected to the block's Schur complement, mirroring `arrow_step`'s exact
correction, applied to the metric instead of the step) is a `JointSimultaneousConfig` field, exposed via `--trust-region-metric block-jacobi|schur-corrected`
in the calibration-ladder harness, defaulting to `block-jacobi` (every existing invocation still
reproduces byte-for-byte). Each subject's `eta`-`eta` block is left untouched — correcting it too
would need a block-triangular/constraint preconditioner (MINRES/GMRES), not Steihaug-Toint CG.

**Result: measured, and it does not help.** A targeted heavy test
(`joint_simultaneous::tests::schur_corrected_trust_region_metric_on_tier2_known_slow_replicates`)
reproduces §6's exact smoke-scale ChaCha8 stream (seed 20260910) and compares both metrics on
Tier 2's known-slow replicates (0, 6, 8 — did not confirm convergence within 250 iterations) and
known-converged controls (5, 10), before running anything at Monte Carlo scale. It writes its rows
to a report when `MANTRA_JOINT_STEP_REPORT_DIR` is set (`just joint-step-diagnostics`).

<!-- generated:schur-metric:begin -->
Computed at `78c7a047a7` from 20 simulated replicates (seed 20260910), at most 250 outer iterations per fit: [`reports/schur_metric_tier2.json`](reports/schur_metric_tier2.json).

| replicate | set | block_jacobi: outer it. (converged) | schur_corrected: outer it. (converged) | merit difference where both converge |
|---:|---|---:|---:|---:|
| 0 | known slow | 250 (false) | 165 (false) |  |
| 6 | known slow | 154 (false) | 250 (false) |  |
| 8 | known slow | 200 (false) | 250 (false) |  |
| 5 | known converged | 22 (true) | 37 (true) | 4.2e-9 |
| 10 | known converged | 29 (true) | 21 (true) | 4.4e-12 |

`SchurCorrected` needed more outer iterations than `BlockJacobi` on 3 of 5 replicates and fewer on 2; none of the known-slow replicates (0, 6, 8) newly converges. Where both converge the merit values differ by at most 4.2e-9.
<!-- generated:schur-metric:end -->

Where both metrics converge, the fixed point is confirmed unchanged (merit values agree within the
test's `1e-4`), so the implementation itself is correct — it simply doesn't help.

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
not promoted to a default or a production candidate. It leaves the options §8 left.

## 10. Why Tier 2 specifically: an eta runaway in a near-flat direction, found by comparing against RTR's own failures

**Motivation.** §§8-9 ruled out two candidate fixes without establishing *why* Tier 2 is the one
tier where the joint step's convergence budget breaks down. RTR itself is not 100% converged on
Tier 2 either (§6) — its own failures are a control worth comparing against, not
just a baseline to beat. Cross-referencing the full-scale reports
(`calibration_ladder_full.json` for RTR, `calibration_ladder_joint_simultaneous_full.json` for the
joint step) replicate-by-replicate:

<!-- generated:ladder-overlap:begin -->
Measured at full scale on Tier 2: RTR fails on 11 of 500 replicates, the joint arm on 72, and 3 replicates (101, 375, 446) fail under both. 69 of the joint arm's 72 failures converge under RTR, and 8 of RTR's 11 converge under the joint arm.
<!-- generated:ladder-overlap:end -->

So the bulk of the gap is a
joint-specific mechanism, not "Tier 2 datasets are objectively hard for any optimizer." Separately,
Tier 2 is the only ladder tier combining two correlated random effects
(`omega_covariance[ETA_CL,ETA_V]` correlation 0.5) with sparse per-subject sampling (3
observations/subject); Tier 1 shares the identical two-eta structure and marginal variances but is
richly sampled (12 obs/subject) with zero correlation, and matches RTR's coverage counts (§6); Tier 6 is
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

**Result.** The test writes each replicate's whole trace (objective, trust-region radius and
rejection reason per outer step, and the carried eta's gradient norm) to a report when
`MANTRA_JOINT_STEP_REPORT_DIR` is set (`just joint-step-diagnostics`). The table gives, for each
replicate, where the carried eta's gradient grew most in one outer step, and what the objective did
over that step; the renderer stops if a joint-only failure does not carry an eta gradient ten times
the controls' largest.

<!-- generated:runaway:begin -->
Computed at `78c7a047a7` from 500 simulated replicates (seed 20260910), at most 250 outer iterations per fit: [`reports/eta_runaway_traces.json`](reports/eta_runaway_traces.json).

| replicate | set | outer it. | outcome | largest eta gradient | largest one-step growth of it | at iteration | objective over that step | that step |
|---:|---|---:|---|---:|---:|---:|---|---|
| 0 | joint-only failure | 250 | not converged, iteration cap | 6.3e14 | 2.1e1 | 13 | 95.72 to 92.77 | accepted |
| 6 | joint-only failure | 154 | not converged, trust region collapsed | 1.4e14 | 5.1e1 | 17 | 70.25 to 68.84 | accepted |
| 23 | joint-only failure | 180 | not converged, trust region collapsed | 1.1e14 | 2.2e1 | 1 | 139.02 to 131.86 | accepted |
| 40 | joint-only failure | 20 | converged | 4.4e1 | 6.7e0 | 7 | 70.14 to 69.67 | accepted |
| 90 | joint-only failure | 207 | not converged, trust region collapsed | 1.5e14 | 1.1e1 | 41 | 58.85 to 58.38 | accepted |
| 101 | RTR-shared failure | 68 | not converged, trust region collapsed | 5.2e3 | 5.8e0 | 7 | 74.75 to 70.97 | accepted |
| 5 | known-converged control | 22 | converged | 2.1e1 | 6.2e0 | 9 | 72.24 to 70.84 | accepted |
| 10 | known-converged control | 29 | converged | 1.5e1 | 2.7e0 | 2 | 137.75 to 131.37 | accepted |

The largest eta gradient is between 1.1e14 and 6.3e14 on the joint-only failures and between 1.5e1 and 2.1e1 on the known-converged controls. Of the 4 joint-only failures that still fail, 3 end with the trust region collapsed. The set was found when 5 replicates failed; replicate 40 now converges (their eta gradient peaks at 4.4e1 and is excluded from the range above).
<!-- generated:runaway:end -->

The joint-only failures and the contrast case show the same signature, absent from the converged
controls: the eta gradient of some subject grows by orders of magnitude over the run, while the
objective changes little at the step where it first jumps. The controls' eta gradient decays as
the fit converges. How a runaway ends depends on the step solve: the trust region either collapses
or keeps finding accepted steps at a vanishing radius until the iteration cap (the outcome column).

**Why, as directly observed (not further confirmed beyond these replicates):** a single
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
before committing to it. A fix has to guard step acceptance (or the step itself) at the
per-subject/per-block level, not refine the aggregate trust-region metric or curvature model,
which is a different kind of change from anything in §§8-9; §11 is that guard.

## 11. A per-subject step-sanity safeguard: prevents the runaway, does not by itself recover convergence

**Motivation.** A fix built from §10's diagnosis, aimed at a robust joint method rather than a
merit- or metric-only patch. MANTRA solves almost exactly this class of failure in the
single-subject setting: `crates/mantra-engine/src/lib.rs`'s
`trust_region_eta_search`/`damped_newton_eta_search` (used by `Rtr`'s own per-subject mode search)
compute their accept/reject `rho` from that *one subject's own* predicted-vs-actual reduction — never
a population aggregate — and independently cap the raw step length (`DAMPED_NEWTON_RADIUS_MIN/MAX =
1e-12/100.0`), added for issue #150's own single-subject version of this exact pathology ("a full,
undamped-enough Newton direction can still satisfy Armijo while jumping many units past the true
mode"). This is *why* RTR itself never exhibits the joint method's bug: it never carries `eta` as
shared iteration state to begin with.

**Implementation.** `PerSubjectSafeguard` (`Disabled`/`Enabled`, config default `Disabled`, `Enabled` in the shipped configuration of §12,
`crates/mantra-fit/src/joint_simultaneous.rs`) adds two mechanisms to `JointStepControl::TrustRegion`
(and, since both live in code shared by both step-control arms, `LevenbergMarquardt` picks up the
step cap too, for free):

1. **A per-subject step-length cap** (`clip_subject_eta_step`, `PER_SUBJECT_ETA_STEP_CAP = 100.0`,
   the same bound as `mantra-engine`'s): after the joint step is solved (`trust_region_step`/
   `arrow_step`), any subject whose own raw Euclidean eta-step norm exceeds the cap is rescaled down
   to it, direction preserved, before the candidate is even evaluated.
2. **A per-subject acceptance backstop**: a candidate is rejected — via
   `IterationRejectionReason::SubjectStepDisagreement`, with `rho` left `None` so a step judged
   unsafe can never grow the trust-region radius — if any subject's own eta gradient norm at the
   candidate exceeds `ETA_GRADIENT_CEILING = 200.0` and is no smaller than it already was (a
   ratchet: escalation is blocked, but a step that reduces an already-large gradient toward the mode
   is always still allowed, so the safeguard cannot itself strand the fit at a point it has no legal
   move out of).

Two alternative designs were tried and rejected (History, `924947ec`): gating on a per-subject
*merit* regression misses the mechanism almost by construction, since the runaway direction is
near-flat and the subject's own merit barely changes while its gradient grows; gating on a
single-step *relative* gradient-growth factor fails because on some replicates the divergence is a
slow geometric walk, each accepted step growing the gradient by a modest factor, compounding over
dozens of iterations without any single step tripping a relative threshold. Only a flat, absolute
ceiling on the gradient is implemented.

**Result: it works as a safety property, not as a fix.** Two heavy tests
(`joint_simultaneous::tests::per_subject_safeguard_prevents_tier2_replicate_0_runaway` and
`per_subject_safeguard_bounds_joint_only_tier2_failures_without_regressing_controls`) check this on
the full-scale (n=500, seed 20260910) known joint-only failures (0, 6, 23, 40, 90 — converge under
RTR, fail under the joint step), the RTR-shared failure (101), and the known-converged controls (5,
10). They assert the bound and write the rest to reports when `MANTRA_JOINT_STEP_REPORT_DIR` is set
(`just joint-step-diagnostics`); the renderer stops if the safeguard fails to hold the eta gradient
under its ceiling, if it moves a control's fixed point, or if a joint-only failure converges under it.

<!-- generated:safeguard-replicates:begin -->
Computed from 500 simulated replicates (seed 20260910), at most 250 outer iterations per fit, in [`reports/per_subject_safeguard_replicate_0.json`](reports/per_subject_safeguard_replicate_0.json) at `78c7a047a7`, [`reports/per_subject_safeguard_tier2.json`](reports/per_subject_safeguard_tier2.json) at `78c7a047a7`, [`reports/eta_runaway_traces.json`](reports/eta_runaway_traces.json) at `78c7a047a7`; the columns without the safeguard are the section 10 runs.

| replicate | set | disabled: largest eta gradient | disabled: outcome | enabled: largest eta gradient | enabled: outcome |
|---:|---|---:|---|---:|---|
| 0 | joint-only failure | 6.3e14 | not converged, iteration cap | 2.0e2 | not converged, trust region collapsed |
| 6 | joint-only failure | 1.4e14 | not converged, trust region collapsed | 2.0e2 | not converged, trust region collapsed |
| 23 | joint-only failure | 1.1e14 | not converged, trust region collapsed | 2.0e2 | not converged, trust region collapsed |
| 40 | joint-only failure | 4.4e1 | converged | 4.4e1 | converged |
| 90 | joint-only failure | 1.5e14 | not converged, trust region collapsed | 2.0e2 | not converged, trust region collapsed |
| 101 | RTR-shared failure | 5.2e3 | not converged, trust region collapsed | 2.0e2 | not converged, trust region collapsed |
| 5 | known-converged control | 2.1e1 | converged | 2.1e1 | converged |
| 10 | known-converged control | 1.5e1 | converged | 1.5e1 | converged |

With the safeguard no fit's eta gradient exceeds 2.0e2 (the ceiling is 200); without it the joint-only failures reach 6.3e14. Of the 4 joint-only failures that still fail without the safeguard, 4 end with the trust region collapsed under it (0, 6, 23, 90) and 0 at the iteration cap (none); none converges. Replicate 40 of the set converges without it and with it, at the same merit value. The two converging controls reach merit values that differ by at most 0 with and without the safeguard.
<!-- generated:safeguard-replicates:end -->

That is the safeguard's verified contribution: a joint fit that fails now fails with bounded
internal state (no risk of propagating non-physical `eta` values into downstream consumers —
uncertainty estimation, coverage calculations, reports), not a numerical catastrophe.

**Why it doesn't recover full convergence:** once a subject's own gradient is at the ceiling, *any*
proposed correction that would reduce it apparently also fails the ordinary aggregate `rho` test (or
none is found before the fit runs out of budget) — the safeguard
prevents the fit from making the specific mistake that leads to numerical blowup, but it does not
supply an alternative, *good* direction out of the underlying near-singular curvature Tier 2's
sparse-plus-correlated geometry creates for that subject. That remains open.

**What this settles:** the diagnosis in §10 has a measured mitigation for its worst consequence
(unbounded numerical divergence), `PerSubjectSafeguard::Enabled`: a robustness property for any
caller of the joint method. It is not a fix for Tier 2's convergence gap, which leaves the options
§8 left, with the joint method's failure mode bounded rather than catastrophic.

## 12. Ship as opt-in `OptimizerKind::JointSimultaneous`; deciding `PerSubjectSafeguard`'s default

**Motivation.** Of the three paths left for issue #21 (ship opt-in with `Rtr` the default, keep
working on Tier 2's gap first, or close the research without promoting), **the project owner
chose to ship opt-in**, with Tier-2-like regimes (correlated multi-eta Omega + sparse per-subject
sampling) documented as a known caveat. The sweep below, `{step_control} x
{per_subject_safeguard}` at smoke scale against §8's promotion bar (convergence ≥19/20, or all 8 of
Tier 2's coverage gates pass), picked the shipped defaults.

**Method.** All 4 combinations of `{TrustRegion, LevenbergMarquardt} x {Disabled, Enabled}`, smoke
scale (n=20/20/20/5, seed 20260910), holding `logdet_curvature=Secant` and
`eta_initialization=ConditionalModes` fixed (§8's established best combo), against the same `Rtr`
baseline as §6/§8 (`calibration_ladder_smoke.json`). Unlike §8, this sweep checks **every** tier,
not just Tier 2: §11's tests exercise `PerSubjectSafeguard::Enabled` on known Tier 2 replicates
only, so a regression on Tiers 0/1/6 would not show there.

**Results (smoke).** Tier 2 coverage gates are the ones `verify_calibration_ladder.py` passes
at smoke scale (it does not gate boundary-constrained parameters there, so this column counts
differently from §8's, which gates all eight); `CL` is the empirical 95% coverage with every
replicate that produced no estimate counted as a miss.

<!-- generated:safeguard:begin -->
| step control | per-subject safeguard | Tier 0 | Tier 1 | Tier 2 converged/20 | Tier 2 coverage gates/8 | Tier 6 |
|---|---|---|---|---:|---:|---|
| trust-region | disabled | 20/20 | 20/20 | 17/20 | 7/8 (CL: 0.85) | 5/5 |
| trust-region | enabled | 20/20 | 20/20 | 17/20 | 7/8 (CL: 0.85) | 5/5 |
| levenberg-marquardt | disabled | 20/20 | 20/20 | 17/20 | 7/8 (CL: 0.80) | 5/5 |
| levenberg-marquardt | enabled | 20/20 | 20/20 | 17/20 | 8/8 (CL: 0.90) | 1/5 |
<!-- generated:safeguard:end -->

Measured:

<!-- generated:safeguard-facts:begin -->
- trust-region, safeguard disabled: Tier 2 completes 20/20 replicates at 41.1 mean outer iterations; Tier 6 converges 5/5 at 25.8 mean outer iterations.
- trust-region, safeguard enabled: Tier 2 completes 20/20 replicates at 42.9 mean outer iterations; Tier 6 converges 5/5 at 25.8 mean outer iterations.
- levenberg-marquardt, safeguard disabled: Tier 2 completes 18/20 replicates at 40.9 mean outer iterations; Tier 6 converges 5/5 at 12.6 mean outer iterations.
- levenberg-marquardt, safeguard enabled: Tier 2 completes 20/20 replicates at 61.9 mean outer iterations; Tier 6 converges 1/5 at 203.0 mean outer iterations.
- Levenberg-Marquardt with the safeguard enabled, Tier 6 `SIGMA_ADD`: mean absolute relative bias 86.4% against a bound of 70%, over 5 replicates.
<!-- generated:safeguard-facts:end -->

- **No combination cleanly crosses the promotion bar.** No combo reaches 19/20 Tier 2 convergence.
  `levenberg-marquardt` + `enabled` passes all 8 Tier 2 coverage gates — technically crossing the
  bar's OR-clause — but at a severe cost: **Tier 6 convergence collapses** (the table), and
  `tier6_conditional_relative_bias_SIGMA_ADD` fails against its bound (the last measured line),
  driven by the non-converged replicates' garbage estimates. A knob that looks like a win on
  Tier 2 alone is disqualifying once checked against the other tiers, which is what this sweep is
  for.
- **`trust-region` + `enabled` is measurably identical to `trust-region` + `disabled` on every
  tier** (same convergence counts everywhere, same Tier 2 coverage gates, mean outer iterations
  within noise, and matching Tier 6 iteration counts: the table and the measured lines). Enabling
  the safeguard costs nothing measurable in `TrustRegion` mode at this scale.
- **`levenberg-marquardt` stays disqualified from any production role regardless of the
  safeguard**, for two independent reasons: its own hard-failure rate (§8, the fit errors of
  its rows) and its Tier 6 regression when paired with the safeguard. With the safeguard
  disabled it completes fewer Tier 2 replicates than with it enabled (the measured lines); the
  step-length cap also prevents the runaway that drives the Hessian non-positive-definite.

**Decision: ship `OptimizerKind::JointSimultaneous` with `step_control: TrustRegion`,
`per_subject_safeguard: PerSubjectSafeguard::Enabled`** (with `logdet_curvature: Secant`,
`eta_initialization: ConditionalModes`, `trust_region_metric: BlockJacobi`,
`merit: LaplaceAtCurrentEta`, §§6-9). `TrustRegion` is the best-supported step control;
`Enabled` adds §11's numerical-safety property (bounded `eta`, no risk of propagating
non-physical values downstream) at zero measured cost, on every tier tested, in that step-control
mode. `Rtr` remains `OptimizerKind`'s default; `JointSimultaneous` ships opt-in with Tier-2-like
regimes (correlated multi-eta Omega + sparse per-subject sampling, ≤~3 observations/subject)
documented as a known limitation where `Rtr` should be preferred. `LevenbergMarquardt` stays
reachable only through the research harness (`calibration_ladder.rs`), never exposed at the
`mantra fit` CLI surface.

Since issue #282 (§3c) the shipped optimizer stops on the merit's gradient over `(theta, w)`,
where this section's runs stopped on the gradient over `(theta, eta)`; its path from a given start
is the same. It also takes the declared request `--latent-coordinates non-centered`
(`FitConfig::latent_coordinates`) for a fit whose Omega is going singular: a second regime, beside
the Tier-2-like one, where the default configuration does not converge and `Rtr` should be
preferred.

## 13. `population_mixture` support (issue #175)

**Motivation.** Issue #175 (mixture models / N-cohort) covers every `OptimizerKind`.
`JointSimultaneous` takes joint `(theta, eta)` Newton steps and never profiles `eta` out, so the
Louis'-identity combination `mixture_information.rs` builds for every other optimizer does not
apply to it as it stands, and it needs its own derivation.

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

**Correctness evidence.** The figures in this section are the bounds that the unit tests named
assert, and the tests run in `just check`. Two independent finite-difference oracle tests
(`crates/mantra-fit/src/joint_simultaneous.rs`):
`combine_mixture_classes_matches_finite_differences_off_mode` checks the combination formula in
isolation, against hand-constructed exact-quadratic toy classes, at a genuinely off-mode point (no
class at its own conditional mode) — the gradient to `1e-6` and the full Hessian, including the
cross-class terms, to `1e-4`, absolute, against finite differences.
`evaluate_mixture_matches_finite_differences_of_the_population_merit` and
`evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms` check the
same thing wired into a real PK model (`crates/mantra-fit/src/rtr.rs`'s own
`mixture_recovery_fixture`), the gradient to `1e-3` and the Hessian to `1e-2`, relative to
`1 + |FD|`, confirming `bind_mixture_class`/`subject_joint_blocks_at`/the logdet calls feed the
formula the right per-class inputs. The Hessian test runs under `LogDetCurvature::Exact`, which
carries the log-determinant's curvature; `LogDetCurvature::Excluded` omits that curvature by
documented design, and the test does not run under it.

**Recovery.** `fit_joint_simultaneous_recovers_separated_mixture_class_typical_clearances`
(`crates/mantra-fit/src/rtr.rs`) is the primary evidence, on the same 2-class
one-compartment-oral fixture `population_mixture_recovery.rs` uses. From a start `2.5` either side
of the midpoint of the two true clearances (still short of the exact truth), within 60 iterations
and the shipped production config, each class's clearance moves at least halfway to its truth; the
test asserts it. A start `0.2` either side, this suite's own offset for `Lbfgs`/`Euclidean`/`Rbfgs`'s
analogous recovery tests, was found to leave the fit stuck, the trust region collapsing at a
nonzero gradient short of separating the two classes, independent of
`PerSubjectSafeguard`/`LogDetCurvature` choice (History, `e2ebf6ac`); the two FD oracle tests above
rule out a derivation or wiring bug. This matches `JointSimultaneous`'s own already-documented
Tier-2-style convergence-budget gap (§10-12 above): mixture fitting's early-iteration class
ambiguity (every subject's posterior responsibility near 0.5/0.5 before separation starts) is
exactly the near-degenerate regime this method already struggles with, non-mixture or not.
**It works, but needs a better starting point than `Rtr`/`Lbfgs` do on this fixture; it is not
broken.**

**`MixtureWeights::Fit`.** The weight-simplex hub block is wired in:
`theta_order_to_coordinates` appends/extracts the `JointCoordinates` weight block (already shared
with the profiled optimizers, via `mantra_manifolds::ProbabilitySimplexPoint`'s additive-log-ratio
chart) after `[fixed; residual; omega]`, and `evaluate_mixture`/`assemble_model` build a
`(theta_dim + K - 1)`-sized `ModelBlocks` via `combine_mixture_classes_with_weight_block`. The
arrow solver again needed no structural change — extending `SubjectEvaluation.theta_gradient` and
`ModelBlocks.theta_hessian`/`.cross` to the hub-augmented size once, at construction, is enough:
`arrow_step`/`JointArrowOperator`/`BlockJacobiMetric` already derive their own working dimension
from those vectors' lengths rather than a hardcoded size.

The natural (pre-chart) weight gradient/Hessian/theta-cross terms are identical in form to
`mixture_information.rs`'s own profiled-path formulas (the weight derivative never touches `f_ik`
itself, so it does not matter whether `f_ik` is a profiled marginal NLL or, as here, an unprofiled
per-class joint objective). The weight block's derivatives do involve `eta`, though: a
`d²(merit)/d(w_k)d(eta_ij) = dP_j/dw_k * g_ij^eta` cross-block (`dP_j/dw_k = delta_{jk}*(P_j/w_j) - P_j*P_k/w_k`, the standard softmax-derivative
identity) is required for an exact joint Hessian — it has no counterpart in the profiled path,
which profiles `eta` out before this point. It is verified by a standalone numerical check
against a hand-built toy example and by a committed FD oracle test end to end — natural formulas, ALR chart chaining, and hub embedding together —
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

## History

- 2026-09-16 (`3d9239ff`, issue #21): the simultaneous joint step and this study; the first run
  found `fit_rtr`'s ungated plateau convergence on Tier 4, fixed as #178 (`aa25a5fe`).
- 2026-09-16 (`b728305e`, `74c8115c`, `b264b1da`): exact log-determinant curvature, its SR1 secant
  and the joint trust region. The September run of §§1-5 is `b264b1da`
  (`reports/joint_simultaneous_step_spike_b264b1da.json`).
- 2026-09-16 (`6f3e6b65`, `4e0d071c`): the calibration-ladder arm at smoke and full scale (§6).
- 2026-09-16 (`0238bd3a`, `5db74992`, `924947ec`): the knob sweep (§8), the Schur-corrected metric
  (§9), the Tier 2 mechanism (§10) and the per-subject safeguard (§11).
- 2026-09-17 (`239af360`): shipped opt-in as `OptimizerKind::JointSimultaneous` (§12).
- 2026-09-24 (`e2ebf6ac`, issue #175): `population_mixture` support with fixed and fitted weights
  (§13).
- 2026-10-10 (`68ed316c`, issue #275): the 13x13 spectra re-audited with a converged eigensolver
  (§3a); the "positive-definite Hessian" and "genuine local minimum" of the restarted RTR point
  withdrawn.
- 2026-10-12 (`360e4956`, `9a4c4a2b`, issue #279): the study stamped and re-run at the then tree,
  §§1-5 rendered from reports, the September-to-October drift bisected (§3b); three September
  conclusions withdrawn there.
- 2026-10-12, 2026-10-13 (`6e9f2897`, `c9e10c4d`, issue #282): the step stops on the gradient over
  `(theta, w)` and takes a declared non-centered state (§3c); the October run before it is kept as
  `reports/joint_simultaneous_step_spike_360e4956.json`.
- 2026-10-16 (#174): the hand-written prose restated as the current record (round and session
  narration removed); the earlier wording is in git history at `c9e10c4d`.
- 2026-10-16 (#174): sections 6, 8, 10 and 12 rendered from the calibration ladder's reports, and
  section 3b's and the header's September figures asserted by `verify_joint_simultaneous_step.py`.
  Hand-typed figures that the reports do not bear out were replaced: the smoke wall times (the
  comparison report was regenerated at `a1e7fdf2`), Tier 6's full-scale speed-up (6.2 times, typed
  as 4.2), the Tier 2 coverage gates the joint arm fails at full scale (7, typed as 6), the Tier 2
  iteration ranges, and the claim that Tier 2's converged replicates agree with RTR as tightly as
  Tiers 0, 1 and 6 do (they do not: §6). Earlier text at `3640be2e`.
- 2026-10-13: one run's first simultaneous arm on the first fixture took more than twice its
  usual wall time with every other number identical, which the page quoted until #174; the
  statement it supported (wall time is one sample per fit) stays in the header.
- 2026-09-16 (`924947ec`): two alternative per-subject guards were tried before the absolute
  gradient ceiling: a per-subject merit-regression gate caught only some of the five known joint-only
  failures, and a single-step relative gradient-growth gate was not tripped on the replicates where
  the divergence is a slow geometric walk; see git history at `924947ec`.
- 2026-09-24 (`e2ebf6ac`, issue #175): on the two-class mixture fixture, from a start `0.2` either
  side of the true clearances, `JointSimultaneous` stalled with its trust region collapsed at a
  nonzero gradient, whatever the `PerSubjectSafeguard` or `LogDetCurvature` setting; under
  `LogDetCurvature::Excluded` the Hessian test differed from finite differences by an amount
  consistent with the omitted log-determinant curvature, and under `Exact` it matched; see git
  history at `e2ebf6ac`.
