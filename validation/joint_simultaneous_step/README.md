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

**What this page records.** The study was first run in September 2026 (`b264b1da`), and §§1-5
were typed by hand from that run and from earlier ones. It stopped reproducing as the optimizers
and the Laplace closures under it changed (issue #279), and was run again on 12 October 2026
(`360e4956`). That run showed the simultaneous step not converging on Tier 4 under two of its
settings. The cause was what the step stopped on, not where it went, and it was changed, with a
second state for the random effects added beside the first
([issue #282](https://github.com/jprybylski/mantra/issues/282), §3c). The run below is the one
after that change. The tables of
§§1-5 are rendered from the reports by `validation/scripts/render_joint_simultaneous_step.py`,
`just validation` fails if the page is not what the reports render to, and
`validation/scripts/verify_joint_simultaneous_step.py` asserts every number the prose states
about the current run outside a table.

<!-- generated:revision:begin -->
Computed at `1026cbe9b1`: [`reports/joint_simultaneous_step_spike.json`](reports/joint_simultaneous_step_spike.json), at most 200 outer iterations per arm, 7.0 s for the whole study in release on 14 logical cores.
<!-- generated:revision:end -->

September's run is kept as
[`reports/joint_simultaneous_step_spike_b264b1da.json`](reports/joint_simultaneous_step_spike_b264b1da.json)
and the October run before issue #282 as
[`reports/joint_simultaneous_step_spike_360e4956.json`](reports/joint_simultaneous_step_spike_360e4956.json).
§3b sets those two side by side, arm by arm, and records which commits moved the results between
them; §3c sets the second against the current run.
Three of September's conclusions did not survive and are withdrawn in §3b: that RTR cannot reach
Tier 4's optimum from this start, that RTR's Tier 4 stall points have indefinite Hessians, and
that masking the cross blocks speeds RTR up on Tier 6. §§6-13 rest on the calibration ladder's
own reports and on unit tests, not on this run, and are as they were.

**Header findings, at the current tree.**

<!-- generated:overview:begin -->
| fixture | RTR | RTR, cross blocks masked | modes | modes, exact curvature | modes, secant | modes, secant, trust region | zero | zero, secant, trust region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| issue21_six_subject_iv | 15 it, 22 ms | 16 it, 18 ms | 12 it, 4.7 ms | 12 it, 5.3 ms | 12 it, 4.3 ms | 14 it, 5.3 ms | 13 it, 4.6 ms | 20 it, 6.8 ms |
| tier1_well_conditioned | 10 it, 18 ms | 11 it, 18 ms | 10 it, 5.5 ms | 10 it, 6.4 ms | 10 it, 5.1 ms | 14 it, 7.0 ms | 10 it, 4.7 ms | 21 it, 9.3 ms |
| tier4_moderate | 13 it, 149 ms | 17 it, 154 ms | 189 it, 360 ms | 28 it, 173 ms | 42 it, 82 ms | 200 it, 365 ms, **no** | 198 it, 366 ms | 47 it, 90 ms |
| mixed_domain_chart | 6 it, 25 ms | 7 it, 28 ms | 4 it, 6.6 ms | 3 it, 8.3 ms | 4 it, 6.0 ms | 10 it, 11 ms | 15 it, 14 ms | 22 it, 21 ms |
| near_singular_omega | 10 it, 20 ms | 11 it, 21 ms | 134 it, 62 ms | 25 it, 19 ms | 26 it, 13 ms | 33 it, 16 ms | 72 it, 34 ms | 45 it, 22 ms |
| tier6_generic_ode_nonlinear | 25 it, 199 ms | 28 it, 248 ms | 11 it, 42 ms | 11 it, 72 ms | 11 it, 41 ms | 23 it, 74 ms | 200 it, 580 ms, **no** | 88 it, 367 ms, **no** |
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
  diagnostics (§3a). The simultaneous Laplace arms that converge take 28 to 198 iterations and
  stop 3e-4 to 6e-3 nats above RTR, on their plateau rule; the trust region from the conditional
  modes does not converge in 200. September's page read this
  fixture the other way round, RTR stalled at −9.79 and the simultaneous arms at −10.88. That was
  September's RTR and not the surface: its closure computed the gradient in the Omega
  coordinates through `Omega^-1`, which loses it near a singular Omega, and the commit that
  stopped doing so (`31c7687d`, issue #280) is the commit at which RTR converges here (§3b).
- **A model of the log-determinant's curvature removes the convergence tail.** With the
  curvature excluded from the model, `near_singular_omega` takes 134 iterations; with the exact
  fourth-order curvature (`LogDetCurvature::Exact`,
  `mantra_information::subject_half_logdet_jet_at`) it takes 25 and with its per-subject SR1
  secant (`LogDetCurvature::Secant`) 26. On Tier 4 the exact model takes 28 iterations and the
  secant 42 against 189, each stopping about 1e-3 nats above RTR. In September the exact model
  took 72 iterations there and the secant 66; in the October run before issue #282 the exact
  model did not converge in 200 and the secant took 92, on the same path as now and tested on a
  gradient that does not fall at a collapsing variance (§3c). The other four fixtures have no
  tail under any of the three. Per trial the secant costs what the curvature-free arm costs,
  and the exact model between about the same and three times as much.
- **What the step stops on, and the state it carries (issue #282, §3c).** The fit stops on the
  merit's gradient over `(theta, w)`, where `eta = B(theta) w` and `B B^T = Omega`, and no longer
  on the gradient over `(theta, eta)`, which is the first divided by a pivot of Omega and does
  not fall as a fit approaches a singular Omega. No arm's path changed
  with it: every simultaneous arm takes the iterations it took before for as long as both runs
  last. The random effects can also be carried as `w` itself (`FitConfig::latent_coordinates`,
  `--latent-coordinates non-centered`): on Tier 4 the trust region from the conditional modes,
  the configuration `OptimizerKind::JointSimultaneous` ships, then converges in 48 iterations
  where carrying `eta` it does not in 200, and on Tier 6 it takes 56 iterations where carrying
  `eta` it takes 23. `eta` stays the default.
- **Step 3, the Steihaug–Toint trust region on the joint space, takes more iterations than
  Levenberg–Marquardt with the same secant on every fixture where both converge**, and reaches
  the same fixed points. On Tier 4 from the conditional modes it does not converge in 200
  iterations; from zero it converges in 47. On Tier 6 from zero, where the Levenberg–Marquardt
  arm runs to the iteration cap, it stops with `TrustRegionCollapsed`.
- **Step 4, the calibration ladder (September 2026, not re-run here; §6): the method is validated
  on three of four tiers and has a real, non-noise gap on the fourth.** Tiers 0, 1, 6 match RTR
  bit-for-bit on bias and coverage on every replicate at n = 500/500/30. **Tier 2 does not
  confirm convergence on 72/500 replicates (85.6% vs. RTR's 97.8%), at 47.9 mean outer
  iterations against RTR's 14.6, and coverage is systematically lower across every parameter**
  (e.g. `CL` 446/500 vs. RTR's 464/500). The ladder's wall-time ratios are against September's
  RTR, which has since become several times faster on the `generic_ode` tier (§3b).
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
- **Side discovery of round 1, filed and fixed as
  [#178](https://github.com/jprybylski/mantra/issues/178):** `fit_rtr` then reported `converged`
  on `tier4_moderate` with a gradient norm of 2.5, because its plateau rule accepted a sub-1e-5
  step after a run of rejected trust-region steps with no gradient gate. The gate
  (`rtr_plateau_converged`) made September's two RTR arms stop honestly
  (`TrustRegionCollapsed`). At the current tree neither stalls (§3a, §3b).

Generated by `crates/mantra-fit/examples/joint_simultaneous_step_spike.rs` via
`just joint-simultaneous-step-spike`, checked by
`validation/scripts/verify_joint_simultaneous_step.py`, plotted by
`validation/scripts/plot_joint_simultaneous_step.py`, rendered by
`validation/scripts/render_joint_simultaneous_step.py`. The study is on demand: `just validation`
does not rerun it, so its report is stamped with the revision it was computed at
(`validation/README.md`, "On-demand evidence and its revision"), and `just evidence-age` says how
many commits have touched the source since.
Wall times are one sample per fit. A fit of a few milliseconds can take twice as long in one
run (in one run of 13 October 2026 the first simultaneous arm on the first fixture took 12 ms
for 5, with every other number identical to the runs either side of it), and the checks on the
prose's wall-time statements then fail until the study is run again; that is the check working,
not a band to widen.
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
modes. `OptimizerKind::JointSimultaneous` (`--optimizer joint-simultaneous`, opt-in, §12) is the
Laplace merit from the conditional modes with the secant curvature under the trust region and a
per-subject safeguard; the other settings here are reachable only from this harness.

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
| issue21_six_subject_iv | `rtr` | yes | 15 | -20.90970 |  |  |  |  | 22 ms | 8.3e-10 |
|  | `rtr_cross_blocks_masked` | yes | 16 | -20.90970 | +6.0e-14 | 0.00% |  |  | 18 ms | 8.2e-8 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 12 | -20.90970 | +1.7e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 4.7 ms | 2.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 12 | -20.90970 | +1.6e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5.3 ms | 1.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 12 | -20.90970 | +2.1e-7 | 0.00% | 1.000, 1.000 | 3.9e-4 | 4.3 ms | 4.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | -20.90970 | +7.6e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5.3 ms | 4.9e-3 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 13 | -20.90970 | +2.5e-6 | 0.01% | 1.001, 1.001 | 3.8e-4 | 4.6 ms | 9.1e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 20 | -20.90970 | +4.8e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 6.8 ms | 4.7e-3 |
|  | `simultaneous/joint_penalized/modes` | yes | 12 | -19.52967 | +1.4e0 | 22.39% | 0.995, 0.998 | 1.3e-8 | 3.9 ms | 1.5e-3 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 15 | -20.90970 | +3.6e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 5.4 ms | 2.2e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 14 | -20.90970 | +3.0e-7 | 0.00% | 1.000, 1.000 | 3.8e-4 | 6.6 ms | 6.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 12 | -20.90970 | +2.4e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 4.4 ms | 1.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 24 | -20.90970 | +1.8e-8 | 0.00% | 1.000, 1.000 | 3.8e-4 | 8.4 ms | 4.1e-4 |
| tier1_well_conditioned | `rtr` | yes | 10 | -116.57249 |  |  |  |  | 18 ms | 2.2e-8 |
|  | `rtr_cross_blocks_masked` | yes | 11 | -116.57249 | -2.7e-10 | 0.00% |  |  | 18 ms | 5.5e-7 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 5.5 ms | 2.4e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 6.4 ms | 2.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 5.1 ms | 2.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 14 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 7.0 ms | 7.8e-5 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 10 | -116.57249 | +1.5e-6 | 0.01% | 1.000 | 2.7e-4 | 4.7 ms | 2.9e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 21 | -116.57249 | +8.5e-9 | 0.00% | 1.000 | 2.7e-4 | 9.3 ms | 1.7e-4 |
|  | `simultaneous/joint_penalized/modes` | yes | 10 | -116.16210 | +4.1e-1 | 5.11% | 0.996 | 7.0e-7 | 4.1 ms | 2.5e-3 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 12 | -116.57249 | +1.9e-8 | 0.00% | 1.000 | 2.7e-4 | 6.1 ms | 8.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 12 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 7.5 ms | 1.1e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 14 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 7.1 ms | 2.1e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 16 | -116.57249 | +8.4e-9 | 0.00% | 1.000 | 2.7e-4 | 7.7 ms | 5.7e-5 |
| mixed_domain_chart | `rtr` | yes | 6 | 18.17806 |  |  |  |  | 25 ms | 4.2e-7 |
|  | `rtr_cross_blocks_masked` | yes | 7 | 18.17806 | -4.9e-8 | 0.00% |  |  | 28 ms | 1.7e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 4 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 6.6 ms | 4.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 3 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 8.3 ms | 4.8e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 4 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 6.0 ms | 7.4e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 10 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 11 ms | 1.6e-4 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 15 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 14 ms | 5.9e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 22 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 21 ms | 4.1e-4 |
|  | `simultaneous/joint_penalized/modes` | yes | 3 | 22.23726 | +4.1e0 | 10.21% | 0.993, 0.974 | 2.5e-8 | 3.8 ms | 1.6e-4 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 13 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 14 ms | 8.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 4 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 11 ms | 1.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 10 | 18.17810 | +3.7e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 11 ms | 2.0e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 8 | 18.17810 | +3.6e-5 | 0.04% | 1.000, 1.000 | 3.1e-3 | 9.8 ms | 1.3e-3 |
<!-- generated:results-closed-form:end -->

**Fixtures whose modes move nonlinearly with θ**

<!-- generated:results-nonlinear:begin -->
| fixture | arm | converged | outer | marginal | gap to RTR | fixed | Omega ratio | eta distance to modes | wall | g |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| tier4_moderate | `rtr` | yes | 13 | -10.88075 |  |  |  |  | 149 ms | 3.7e-6 |
|  | `rtr_cross_blocks_masked` | yes | 17 | -10.88075 | -2.3e-6 | 0.00% |  |  | 154 ms | 2.6e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 189 | -10.87531 | +5.4e-3 | 0.35% | 1.000, 0.999, 1.015 | 4.4e-3 | 360 ms | 9.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 28 | -10.87930 | +1.5e-3 | 0.34% | 1.000, 0.998, 1.007 | 4.3e-3 | 173 ms | 6.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 42 | -10.87986 | +8.9e-4 | 0.34% | 1.000, 0.998, 1.006 | 4.3e-3 | 82 ms | 9.1e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | no (iteration cap) | 200 | -10.86873 | +1.2e-2 | 0.25% | 0.999, 0.977, 0.946 | 4.4e-3 | 365 ms | 2.4e0 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 198 | -10.87551 | +5.2e-3 | 0.35% | 1.000, 0.998, 1.015 | 4.4e-3 | 366 ms | 1.0e-2 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 47 | -10.88038 | +3.7e-4 | 0.34% | 1.000, 0.997, 1.005 | 4.3e-3 | 90 ms | 8.1e-3 |
|  | `simultaneous/joint_penalized/modes` | no (iteration cap) | 200 | 6.33788 | +1.7e1 | 16.91% | 0.987, 0.178, 67.644 | 2.4e-4 | 122 ms | 2.3e1 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | no (iteration cap) | 200 | -10.87310 | +7.6e-3 | 0.35% | 1.000, 1.002, 1.015 | 4.4e-3 | 371 ms | 4.4e-2 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 21 | -10.88055 | +1.9e-4 | 0.34% | 1.000, 0.998, 1.005 | 4.3e-3 | 138 ms | 6.2e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 34 | -10.87655 | +4.2e-3 | 0.36% | 1.000, 0.998, 1.013 | 4.3e-3 | 66 ms | 9.5e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 48 | -10.88027 | +4.8e-4 | 0.34% | 1.000, 0.998, 1.005 | 4.3e-3 | 94 ms | 7.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/gradient_test_only` | yes | 46 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 277 ms | 6.0e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/gradient_test_only` | yes | 61 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 118 ms | 1.1e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/gradient_test_only` | no (iteration cap) | 200 | -10.86873 | +1.2e-2 | 0.25% | 0.999, 0.977, 0.946 | 4.4e-3 | 356 ms | 2.4e0 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered/gradient_test_only` | yes | 30 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 195 ms | 7.3e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered/gradient_test_only` | yes | 65 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 120 ms | 8.4e-5 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered/gradient_test_only` | yes | 64 | -10.88061 | +1.4e-4 | 0.34% | 1.000, 0.998, 1.004 | 4.3e-3 | 120 ms | 6.4e-5 |
|  | `rtr_restarted_from_laplace_at_eta_point` | yes | 10 | -10.88075 | -1.6e-6 | 0.00% |  |  | 102 ms | 1.1e-6 |
| near_singular_omega | `rtr` | yes | 10 | -32.98432 |  |  |  |  | 20 ms | 1.4e-8 |
|  | `rtr_cross_blocks_masked` | yes | 11 | -32.98432 | -6.2e-10 | 0.00% |  |  | 21 ms | 6.7e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 134 | -32.98429 | +3.2e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 62 ms | 1.0e-2 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 25 | -32.98430 | +2.4e-5 | 0.08% | 1.000, 1.001, 1.000 | 5.0e-3 | 19 ms | 9.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 26 | -32.98429 | +3.8e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 13 ms | 7.6e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 33 | -32.98429 | +3.7e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 16 ms | 6.3e-4 |
|  | `simultaneous/laplace_at_eta/zero` | yes | 72 | -32.98428 | +4.3e-5 | 0.08% | 1.000, 1.002, 1.001 | 5.0e-3 | 34 ms | 9.9e-3 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 45 | -32.98429 | +3.7e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 22 ms | 5.7e-3 |
|  | `simultaneous/joint_penalized/modes` | no (iteration cap) | 200 | -19.36569 | +1.4e1 | 80.81% | 0.914, 0.401, 15.162 | 2.6e-5 | 75 ms | 1.1e1 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 55 | -32.98429 | +3.5e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 27 ms | 4.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 25 | -32.98429 | +3.7e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.1e-3 | 23 ms | 2.4e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 61 | -32.98429 | +3.5e-5 | 0.08% | 1.001, 1.002, 1.001 | 5.0e-3 | 30 ms | 9.4e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 60 | -32.98429 | +3.6e-5 | 0.07% | 1.000, 1.002, 1.001 | 5.0e-3 | 30 ms | 3.2e-3 |
| tier6_generic_ode_nonlinear | `rtr` | yes | 25 | 0.50252 |  |  |  |  | 199 ms | 8.7e-6 |
|  | `rtr_cross_blocks_masked` | yes | 28 | 0.50252 | -3.9e-8 | 0.00% |  |  | 248 ms | 3.7e-6 |
|  | `simultaneous/laplace_at_eta/modes` | yes | 11 | 0.50252 | -1.2e-8 | 0.01% | 1.000 | 9.4e-5 | 42 ms | 3.1e-4 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 11 | 0.50252 | -1.2e-8 | 0.01% | 1.000 | 9.4e-5 | 72 ms | 2.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 11 | 0.50252 | -1.1e-8 | 0.01% | 1.000 | 9.4e-5 | 41 ms | 2.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 23 | 0.50252 | -3.2e-8 | 0.00% | 1.000 | 9.4e-5 | 74 ms | 3.5e-4 |
|  | `simultaneous/laplace_at_eta/zero` | no (iteration cap) | 200 | 1265.83884 | +1.3e3 | 275.34% | 0.191 | 1.3e0 | 580 ms | 2.4e10 |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | no (trust region collapsed) | 88 | 1265.83975 | +1.3e3 | 275.34% | 0.191 | 1.3e0 | 367 ms | 2.4e10 |
|  | `simultaneous/joint_penalized/modes` | yes | 12 | 1.25889 | +7.6e-1 | 18.35% | 1.000 | 1.7e-9 | 20 ms | 1.4e-4 |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 36 | 0.50252 | -2.6e-8 | 0.01% | 1.000 | 9.4e-5 | 112 ms | 1.9e-3 |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 32 | 0.50252 | -3.2e-8 | 0.00% | 1.000 | 9.4e-5 | 186 ms | 1.3e-3 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 36 | 0.50252 | -3.2e-8 | 0.00% | 1.000 | 9.4e-5 | 113 ms | 5.0e-4 |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 56 | 0.50252 | -3.2e-8 | 0.00% | 1.000 | 9.4e-5 | 167 ms | 6.8e-6 |
<!-- generated:results-nonlinear:end -->

![iterations and wall time](assets/arms_iterations_wall.png)
![gap and eta distance](assets/simultaneous_gap_and_eta_distance.png)
![nonlinear fixture traces](assets/nonlinear_fixture_traces.png)

What the Laplace-merit arms spend, on the three fixtures above:

<!-- generated:cost:begin -->
| fixture | arm | converged | outer | rejected trials | trial evaluations | mode searches | final damping (trust-region arms: final radius) | wall per trial |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tier4_moderate | `simultaneous/laplace_at_eta/modes` | yes | 189 | 27 | 190 | 16 | 2.7e0 | 1.89 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 28 | 7 | 29 | 16 | 3.8e-3 | 5.95 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 42 | 6 | 43 | 16 | 8.2e-5 | 1.90 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | no (iteration cap) | 200 | 37 | 201 | 16 | 1.0e2 | 1.82 ms |
|  | `simultaneous/laplace_at_eta/zero` | yes | 198 | 23 | 199 | 0 | 2.2e0 | 1.84 ms |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 47 | 10 | 48 | 0 | 1.2e-1 | 1.88 ms |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | no (iteration cap) | 200 | 24 | 201 | 16 | 5.7e0 | 1.85 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 21 | 2 | 22 | 16 | 1.2e-6 | 6.29 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 34 | 3 | 35 | 16 | 3.1e3 | 1.90 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 48 | 10 | 49 | 16 | 1.2e-1 | 1.92 ms |
| near_singular_omega | `simultaneous/laplace_at_eta/modes` | yes | 134 | 2 | 135 | 8 | 9.6e-1 | 0.46 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 25 | 4 | 26 | 8 | 2.0e-1 | 0.73 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 26 | 0 | 27 | 8 | 3.2e-2 | 0.49 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 33 | 6 | 34 | 8 | 2.0e0 | 0.48 ms |
|  | `simultaneous/laplace_at_eta/zero` | yes | 72 | 3 | 73 | 0 | 9.3e-1 | 0.46 ms |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | 45 | 10 | 46 | 0 | 5.0e-1 | 0.47 ms |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 55 | 5 | 56 | 8 | 7.6e0 | 0.49 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 25 | 3 | 26 | 8 | 5.5e-2 | 0.88 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 61 | 5 | 62 | 8 | 5.3e2 | 0.48 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 60 | 13 | 61 | 8 | 1.2e-1 | 0.49 ms |
| tier6_generic_ode_nonlinear | `simultaneous/laplace_at_eta/modes` | yes | 11 | 0 | 12 | 8 | 5.6e-2 | 3.47 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature` | yes | 11 | 0 | 12 | 8 | 5.6e-2 | 6.00 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | 11 | 0 | 12 | 8 | 5.6e-2 | 3.45 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | yes | 23 | 5 | 24 | 8 | 6.2e0 | 3.07 ms |
|  | `simultaneous/laplace_at_eta/zero` | no (iteration cap) | 200 | 200 | 201 | 0 | 1.0e12 | 2.89 ms |
|  | `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | no (trust region collapsed) | 88 | 87 | 89 | 0 | 1.0e-12 | 4.12 ms |
|  | `simultaneous/laplace_at_eta/modes/non_centered` | yes | 36 | 6 | 37 | 8 | 1.6e-2 | 3.04 ms |
|  | `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | 32 | 3 | 33 | 8 | 7.6e-2 | 5.63 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | 36 | 5 | 37 | 8 | 4.0e-2 | 3.06 ms |
|  | `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | 56 | 11 | 57 | 8 | 1.0e0 | 2.93 ms |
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
  it takes about as many iterations as RTR and between a half and a fifth of the wall time, because
  it runs no mode search after the first.
- **Where it drags.** The method's weak cases are the two fixtures with a near-singular Omega.
  With the log-determinant curvature excluded it reaches the neighbourhood of its fixed point and
  then creeps: 134 iterations on `near_singular_omega` and 189 on `tier4_moderate`, the signature
  of a Newton method whose Hessian is wrong near the fixed point by exactly the excluded term.
  The exact curvature and its SR1 secant both remove the tail on `near_singular_omega` (25 and
  26 iterations, at most four rejected trials). On `tier4_moderate`, where the fixed point is on
  the boundary of the positive-definite cone (§3a), they take 28 and 42 iterations and stop
  about 1e-3 nats above RTR. That is the default plateau rule's resolution on a slope this
  shallow; asked for their gradient tolerance alone the same arms go on to the merit's own
  stationary point, 1.4e-4 nats above RTR, in 46 and 61 iterations (§3c). Before issue #282 the
  first ran to 200 iterations without converging and the second took 92.
- **The trust region trades iterations for a different failure mode.** Against the
  Levenberg–Marquardt arm with the same secant, the trust region needs more iterations on every
  fixture where both converge; tCG's forcing tolerance is a more conservative acceptance rule
  than a damping raised by a fixed factor on rejection. On `tier4_moderate` from the conditional
  modes it reaches the iteration cap with a gradient norm above one, further from RTR's objective
  than any other Laplace arm; from zero on the same fixture it converges, and so it does from the
  modes with the random effects carried non-centered (§3c). On Tier 6 from zero,
  the method's worst case, it reports `TrustRegionCollapsed` where the Levenberg–Marquardt arm
  runs to the cap with its damping at the ceiling. Every trust-region arm's radius is recorded
  per iteration, and none reports `converged` on a collapsed radius (checked in
  `verify_joint_simultaneous_step.py`).
- **The merit is the whole question.** The joint-penalized merit reaches its own fixed point in 3
  to 12 iterations on the four fixtures where it converges, and that fixed point is never the
  marginal optimum. On `near_singular_omega` it runs to the cap with one Omega diagonal at 0.4 of
  RTR's and another at 15 times it, the joint mode trading one direction for another. It is what
  issue #21's path (b) would have estimated.
- **Tier 4 is not a case of RTR failing.** September's page said the gap column on this fixture
  measured RTR failing to get to the simultaneous arms' point. At the current tree it measures
  the opposite: RTR is at the lowest point and the simultaneous arms are short of it (§3a, §3b).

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
| `simultaneous/laplace_at_eta/modes/secant_curvature` | yes | -10.879863 | 1.7e-1 | 3.0e-3 | 1.0e3 | 3.0e-6 | 1.1e-3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region` | no (iteration cap) | -10.868732 | 2.5e0 | 5.3e-9 | 1.0e3 | 5.2e-12 | 2.1e-9 |
| `simultaneous/laplace_at_eta/zero` | yes | -10.875512 | 1.7e-1 | 2.1e-2 | 1.0e3 | 2.1e-5 | 7.3e-3 |
| `simultaneous/laplace_at_eta/zero/secant_curvature/trust_region` | yes | -10.880376 | 1.7e-1 | 9.4e-4 | 1.0e3 | 9.4e-7 | 3.4e-4 |
| `simultaneous/joint_penalized/modes` | no (iteration cap) | 6.337882 | 3.4e1 | -1.8e1 | 1.5e3 | -1.2e-2 | 7.1e-9 |
| `simultaneous/laplace_at_eta/modes/non_centered` | no (iteration cap) | -10.873102 | 1.5e-1 | 3.0e-2 | 1.0e3 | 3.0e-5 | 1.1e-2 |
| `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered` | yes | -10.880555 | 1.7e-1 | 2.4e-4 | 1.0e3 | 2.4e-7 | 8.5e-5 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered` | yes | -10.876547 | 1.7e-1 | 1.6e-2 | 1.0e3 | 1.6e-5 | 5.8e-3 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered` | yes | -10.880273 | 1.7e-1 | 1.4e-3 | 1.0e3 | 1.4e-6 | 4.9e-4 |
| `simultaneous/laplace_at_eta/modes/exact_curvature/gradient_test_only` | yes | -10.880609 | 1.7e-1 | 2.0e-5 | 1.0e3 | 2.0e-8 | 7.2e-6 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/gradient_test_only` | yes | -10.880612 | 1.7e-1 | 9.6e-6 | 1.0e3 | 9.6e-9 | 3.4e-6 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/gradient_test_only` | no (iteration cap) | -10.868732 | 2.5e0 | 5.3e-9 | 1.0e3 | 5.2e-12 | 2.1e-9 |
| `simultaneous/laplace_at_eta/modes/exact_curvature/non_centered/gradient_test_only` | yes | -10.880614 | 1.7e-1 | 2.1e-7 | 1.0e3 | 2.1e-10 | 7.4e-8 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/non_centered/gradient_test_only` | yes | -10.880613 | 1.7e-1 | 5.2e-6 | 1.0e3 | 5.2e-9 | 1.9e-6 |
| `simultaneous/laplace_at_eta/modes/secant_curvature/trust_region/non_centered/gradient_test_only` | yes | -10.880614 | 1.7e-1 | 2.5e-6 | 1.0e3 | 2.5e-9 | 8.9e-7 |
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
  eigenvalue 7e-3); the Levenberg–Marquardt arms with a curvature model stop 1.5e-3 and 9e-4
  nats up and the trust region from zero 4e-4 up. The trust region from the conditional modes
  is 1.2e-2 nats up when it reaches the iteration cap, with an Omega that has collapsed further
  than RTR's (2e-9) without the objective following. Carried non-centered (§3c) the same four
  arms end 2e-4 to 8e-3 nats up, the trust region from the modes converged at 5e-4.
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
spectrum satisfied the trace and Frobenius-norm identities to 1e-15.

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
  negative minima, and the 2.1e-2 and 2.0e-2 of the two round-1 simultaneous arms were unchanged
  at the precision printed: after 100 rotations this matrix was diagonal to about 1e-6.
- The eigenvalues near zero were not. An error of 1e-6 is larger than they are. The committed
  minimum was too high in every such arm, as an unconverged Jacobi diagonal must be (its entries
  are Rayleigh quotients), and in two arms the sign was wrong:
  `rtr_restarted_from_laplace_at_eta_point` (committed 9.4e-8, converged −6.1e-7) and
  `simultaneous/laplace_at_eta/modes/secant_curvature` (2.7e-7, converged −8.9e-7).
- The "positive-definite Hessian" and "genuine local minimum" of September's restarted RTR point
  were therefore withdrawn.
- **Two days later the same points have a different Hessian** (§3b): the closure that computes
  it was changed by issues #278 and #280, and at the current tree every near-zero eigenvalue in
  this table is a small positive number proportional to how far Omega has collapsed. The negative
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
| `validation/random_effect_transforms/metric_degeneracy` | correlation of a fixed-effect metric | 7 | no: all 26 committed spectra agree with `numpy.linalg.eigvalsh` on the committed matrices to 7e-15 |
| `validation/damped_newton_exchangeable_decoys_spike`, `damped_newton_high_omega_spike`, `hidden_markov_eta_search_spike` | conditional eta Hessian | 4, 6, 2 | no |

### 3b. What moved since September, and why (issue #279)

*A record of 12 October 2026. In this subsection "now", "today" and "the current tree" are
`360e4956`, the run issue #279 was resolved on
([`reports/joint_simultaneous_step_spike_360e4956.json`](reports/joint_simultaneous_step_spike_360e4956.json)),
and its tables and figures are not regenerated. Issue #282 then changed where the simultaneous
arms stop and nothing else in this study: §3c sets that run against the one §§1-5 report. Every
statement about RTR below holds for both.*

The same example, starts, tolerances and fixtures; 654 commits apart. Every arm then and now:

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
  every commit before it.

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
nats while Omega collapses five more orders of magnitude, and ends at the iteration cap with 119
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
three curvature-model arms again, in each state, with the objective tolerance at `1e-14`: a fit
can then end only on the gradient tolerance (`.../gradient_test_only`).

<!-- generated:gradient-test:begin -->
| state | curvature model, step control | converged | outer | gap to RTR | gradient over (theta, w) | largest subject gradient in eta | smallest eigenvalue of Omega's correlation matrix | marginal gradient norm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| centered | exact curvature, LM | yes | 46 | +1.41e-4 | 6.0e-5 | 9.7e-2 | 7.2e-6 | 1.7e-1 |
|  | secant, LM | yes | 61 | +1.38e-4 | 1.1e-5 | 1.2e-2 | 3.4e-6 | 1.7e-1 |
|  | secant, trust region | no (iteration cap) | 200 | +1.20e-2 | 2.4e0 | 1.4e-1 | 2.1e-9 | 2.5e0 |
| non-centered | exact curvature, LM | yes | 30 | +1.36e-4 | 7.3e-5 | 1.3e0 | 7.4e-8 | 1.7e-1 |
|  | secant, LM | yes | 65 | +1.37e-4 | 8.4e-5 | 2.5e-1 | 1.9e-6 | 1.7e-1 |
|  | secant, trust region | yes | 64 | +1.36e-4 | 6.4e-5 | 2.4e-1 | 8.9e-7 | 1.7e-1 |
<!-- generated:gradient-test:end -->

Five of the six meet it, in 30 to 65 iterations, and they are at one point: between 1.36e-4 and
1.41e-4 nats above RTR's objective, on an Omega as far collapsed as RTR's (smallest correlation
eigenvalues from 7e-6 to 7e-8; RTR's is 3e-6). The gradient with respect
to `eta` is between 1e-2 and 1.3 at that point, a hundred to ten thousand times the tolerance.
The marginal gradient norm is 0.17 there as it is where every other converged simultaneous arm
stops on this fixture: that is the Laplace-at-current-η merit's own stationary point, which is a
different estimator from the marginal optimum (§1), and on this fixture it lies 1.4e-4 nats
from it. The sixth, the centered trust region, is the subject of the next paragraph.

**The state.** With the test right, the trust region from the conditional modes still does not
converge on Tier 4, and it is the configuration `OptimizerKind::JointSimultaneous` ships (§12).
That is the centered parameterization of a hierarchical model meeting a variance that goes to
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
Simultaneous arms of `360e4956` that take the same iterations in this run for as long as both run (merit, step length and rejection of every iteration, to the bit): 55 of 55. What differs is where each stops.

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
|  | secant, LM | yes | 92 | +1.4e-4 | yes | 42 | +8.9e-4 | 9.1e-3 | 7.5e-1 | yes | 34 | +4.2e-3 | 9.5e-3 |
|  | secant, trust region | no (iteration cap) | 200 | +1.2e-2 | no (iteration cap) | 200 | +1.2e-2 | 2.4e0 | 1.4e-1 | yes | 48 | +4.8e-4 | 7.9e-3 |
| mixed_domain_chart | curvature excluded, LM | yes | 4 | +3.7e-5 | yes | 4 | +3.7e-5 | 4.3e-3 | 2.5e-4 | yes | 13 | +3.7e-5 | 8.1e-3 |
|  | exact curvature, LM | yes | 3 | +3.6e-5 | yes | 3 | +3.6e-5 | 4.8e-5 | 8.0e-6 | yes | 4 | +3.6e-5 | 1.0e-3 |
|  | secant, LM | yes | 4 | +3.6e-5 | yes | 4 | +3.6e-5 | 7.4e-5 | 3.0e-5 | yes | 10 | +3.7e-5 | 2.0e-3 |
|  | secant, trust region | yes | 10 | +3.6e-5 | yes | 10 | +3.6e-5 | 1.6e-4 | 1.1e-4 | yes | 8 | +3.6e-5 | 1.3e-3 |
| near_singular_omega | curvature excluded, LM | yes | 136 | +3.2e-5 | yes | 134 | +3.2e-5 | 1.0e-2 | 1.3e-3 | yes | 55 | +3.5e-5 | 4.9e-3 |
|  | exact curvature, LM | yes | 26 | +3.6e-5 | yes | 25 | +2.4e-5 | 9.6e-3 | 5.3e-3 | yes | 25 | +3.7e-5 | 2.4e-3 |
|  | secant, LM | yes | 26 | +3.8e-5 | yes | 26 | +3.8e-5 | 7.6e-3 | 1.1e-3 | yes | 61 | +3.5e-5 | 9.4e-3 |
|  | secant, trust region | yes | 33 | +3.7e-5 | yes | 33 | +3.7e-5 | 6.3e-4 | 5.7e-4 | yes | 60 | +3.6e-5 | 3.2e-3 |
| tier6_generic_ode_nonlinear | curvature excluded, LM | yes | 11 | -1.2e-8 | yes | 11 | -1.2e-8 | 3.1e-4 | 2.1e-4 | yes | 36 | -2.6e-8 | 1.9e-3 |
|  | exact curvature, LM | yes | 11 | -1.2e-8 | yes | 11 | -1.2e-8 | 2.4e-4 | 1.5e-4 | yes | 32 | -3.2e-8 | 1.3e-3 |
|  | secant, LM | yes | 11 | -1.1e-8 | yes | 11 | -1.1e-8 | 2.4e-4 | 1.5e-4 | yes | 36 | -3.2e-8 | 5.0e-4 |
|  | secant, trust region | yes | 23 | -3.2e-8 | yes | 23 | -3.2e-8 | 3.5e-4 | 1.5e-4 | yes | 56 | -3.2e-8 | 6.8e-6 |
<!-- generated:coordinates:end -->

![the two states, and the gradients on Tier 4](assets/latent_coordinates.png)

The right-hand panel is the exact-curvature arm of the table before last, the one that can end
only on its gradient tolerance, in both states, with the October run's gradient over
`(theta, eta)` on the same fixture and settings behind it.

Reading it:

- **No path changed.** Every simultaneous arm of the October run takes the same iterations in
  this one for as long as both last. Off Tier 4 an arm stops within two iterations of where it
  did; one stops later, the trust region from zero on Tier 4 (47 for 46).
- **On Tier 4 the two Levenberg–Marquardt arms with a curvature model now stop**, the exact
  model at 28 iterations where it ran to the cap and the secant at 42 where it took 92. Their
  gradient over `(theta, w)` is under 1e-2 there, and the largest subject gradient in `eta` is
  0.6 and 0.8. They stop 1.5e-3 and 9e-4 nats above RTR, earlier and so higher than the 1.4e-4
  both reached in the October run. That is the default plateau rule, not the gradient test: it
  ends a fit at an accepted step that gains under `objective_tolerance (1 + |merit|)`, 1.2e-3
  nats here, once the gradient is under a hundred times its tolerance, and the gradient over
  `(theta, eta)` had kept that gate shut. A caller who wants the last 1e-3 nats asks for a
  tighter objective tolerance and gets the table above.
- **Carried non-centered, the shipped configuration converges on Tier 4**: 48 iterations, 5e-4
  nats above RTR, against the iteration cap and 1.2e-2. The exact model converges in 21, 2e-4
  nats above RTR, the closest any arm under the default stopping policy gets on this fixture.
  Without a curvature model the non-centered step does not converge there in 200 iterations,
  and the secant under Levenberg–Marquardt stops early, 4e-3 nats up.
- **Away from the boundary the non-centered state is the slower one.** On Tier 6 it takes 32 to
  36 iterations where the centered state takes 11, and 56 under the trust region for 23. On
  `near_singular_omega` the secant takes 61 for 26 and the trust region 60 for 33, though the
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
| issue21_six_subject_iv | 15 | 16 | +6.0e-14 |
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

## 5. Scope limits, and the next round in order

This list is the record of round 2 (September 2026) and of the order its evidence argued for.
Each of items 1-3 says what held then and what holds at the current tree; September's numbers are
in §3b beside the current ones. Step 5 has since been decided (§12), and there is still no
occasion-level fixture (the IOV substrate is `validation/iov_fitting/`).

1. **Done: the log-determinant curvature in the Laplace-merit model** (`LogDetCurvature::Exact`,
   `subject_half_logdet_jet_at`). On `near_singular_omega` it removes the tail (134 → 25
   iterations, the same fixed point; 136 → 26 in the earlier runs). On Tier 4 it took 189 → 72
   in September, did not converge in 200 iterations in the October run before issue #282, and
   takes 28 since (§3, §3b, §3c). The Hessian-graded
   fourth-order pass per subject per trial costs between about the same as the curvature-free
   pass and three times it (cost table, §3).
2. **Done, and it decided: the per-subject SR1 secant of the log-determinant blocks**
   (`LogDetCurvature::Secant`, `J`'s Hessian exact). In September it matched the exact model's
   iteration count on all six fixtures at the curvature-free cost, which is why it is the default
   curvature for (3) and (4) and for the shipped optimizer (§12). At the current tree it is
   within one iteration of the exact model on five fixtures, takes 42 iterations to its 28 on
   Tier 4, and still costs what the curvature-free arm costs per trial. `Exact` stays as the
   reference model.
3. **Done, and mixed: a Steihaug–Toint trust region on the joint step** (tCG against the arrow
   operator, one `q x q` solve per subject in the preconditioner, `fit_rtr`'s own radius rule)
   converges to the same fixed points as Levenberg–Marquardt everywhere it converges, at more
   iterations (tCG's forcing rule is more conservative). Its win is Tier 6's zero-initialization
   case: a run to the iteration cap becomes a `TrustRegionCollapsed` report (after 88 iterations
   now, 60 in September). Its loss is `tier4_moderate` from the conditional modes, where it does
   not confirm convergence in 200 iterations in any run with the random effects carried as
   `eta`, though it converges from zero (in 47 iterations now, 128 in September) and, with them
   carried non-centered, from the modes in 48 (§3c). The robustness story is therefore
   initialization-dependent, not uniformly better than LM.
4. **Done, at both smoke and full scale.** `--population-optimizer joint-simultaneous` (§6):
   Tiers 0/1/6 match RTR bit-for-bit on bias and coverage at n = 500/500/30. Tier 2's gap is
   confirmed real at n = 500 (72/500 non-converged, systematically low coverage across every
   parameter), not the smoke run's Monte Carlo noise. `TrustRegion` (not step 3's
   `LevenbergMarquardt`) is the harness default: measured 2/20 Tier 2 failures under
   Levenberg-Marquardt against 0/20 under the trust region at smoke scale, the reverse ranking
   from `tier4_moderate` above.
5. **The production question: decided in round 6 (§12).** Tier 2's gap answered (4)'s open
   question: it is a real convergence-budget property of the method on that fixture, not noise.
   `OptimizerKind::JointSimultaneous` shipped opt-in with `Rtr` the default, and Tier-2-like
   regimes documented as where `Rtr` should be preferred. Tier 4 at the current tree is a second
   such regime: an optimum on the boundary of the positive-definite cone (§3a), for which
   `--latent-coordinates non-centered` is the declared alternative within this method (§3c).
   (`fit_rtr`'s ungated plateau convergence, the side discovery, is fixed as #178.)
6. **Only after (1)–(4), the occasion-level version**: the joint row band already exists
   (`conditional_nll_occasion_aware_joint_gradient_hessian`), but the Laplace-at-η merit needs
   third-order occasion derivatives that do not yet exist — issue #52 Stage 4's Research
   Question A is the same gap seen from the other side.

## 6. Monte Carlo on the calibration ladder (issue #21 round 2, step 4)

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
  the single-fixture spike's 28× on the harder nonlinear fixture there (September's run, §3b).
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
`eta`-displacement question from round 1 (§3: 1e-4 to 5e-3 on the single fixtures) remains confirmed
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

*Added by issue #282 (October 2026, §3c).* The shipped optimizer stops on the merit's gradient
over `(theta, w)`, where this section's runs stopped on the gradient over `(theta, eta)`; its
path from a given start is the same. It also takes one declared request this section did not
have, `--latent-coordinates non-centered` (`FitConfig::latent_coordinates`), for a fit whose
Omega is going singular: a second regime, beside the Tier-2-like one, where the default
configuration does not converge and `Rtr` should be preferred.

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
