# Directional (matrix-free) sensitivities for `generic_ode` (issue #128)

## Question

Earlier research (issue #89's adjoint-gradient/optimizer pairing study, and the chart-scale
tensor-magnitude work in `validation/logdet_chart_curvature_spike/`) found that trimming around the
edges of the dense forward-mode-jet architecture for `generic_ode` has real but
dimension-shrinking payoffs: wins vanish as the differentiated-parameter count grows (D ~ 13-19).
Issue #128 asks whether a `k`-direction first-order forward Jacobian-vector product (JVP), which
never materializes the full state-by-parameter sensitivity matrix, can instead become the basic
derivative operation for large-parameter and hyperdimensional models: "the first and lowest-risk
step in a matrix-free roadmap", ahead of #129 (checkpointed adjoints/HVPs) and #130 (matrix-free
stiff integration). Its decision gate asks three things: agreement with current derivatives within
declared tolerances; approximately direction-count rather than parameter-count scaling when few
directions are requested; and clean composition with #129. Per the issue, "it is not necessary to
replace existing exact paths in this issue."

This is a research spike, not a scientific-invariant gate, and is not part of `just validation`.

## Decision and status

- **Positive on all three gate criteria.** Directional sensitivities are worth having as an
  internal primitive, and it is shipped: `simulate_subject_with_directional_sensitivities` and
  `conditional_nll_directional_derivative` in `mantra-engine` (additive, `generic_ode` only, no
  change to existing paths).
- **Agreement**: to oracle/FD precision on linear and nonlinear fixtures, for fixed-effect, eta
  and residual-parameter directions.
- **Scaling**: confirmed by an independent state-count × parameter-count sweep: the
  directional/dense wall-time ratio shrinks from 0.17 to 0.018 as dimension grows from 3 to 25.
- **Composition with #129**: resolved. #129's checkpointed discrete adjoint
  (`conditional_nll_adjoint_gradient`) agrees with `conditional_nll_directional_derivative` to
  8.1e-5/9.4e-7 rel. across a battery of directions, the same directional derivative from opposite
  AD sweeps (`validation/checkpointed_adjoint_spike/`).
- **Not a production proposal**: the issue does not ask for one. #128 is closed.
- **Open, out of scope for this spike, and not tracked by an open issue:** whether the plain-`bdf`
  + block-diagonal-preconditioner construction the directional path uses is worth porting into the
  dense sensitivity path. About 13x of the ~15x batched-vs-dense gap at matched width is
  Newton-iteration count, a property of how the corrector is preconditioned, not of the directional
  primitive's math.

## Architecture

`crates/mantra-engine/src/ode.rs`'s second/third/fourth-order paths
(`solve_ode_segment_second_order`) bypass diffsol's native `_sens` API: they pre-seed
`fixed`/`random` once as dual numbers carrying the *full* joint derivative structure, pack each
compartment's dual into diffsol's *plain* (non-`_sens`) state vector, and use a block-diagonal,
order-broadcast state-Jacobian Newton preconditioner (legitimate because the residual handed to
diffsol's implicit solver is always the exact RHS, evaluated via
`ExecutableModelPlan::ode_derivative_forward`; an approximate Jacobian changes Newton's convergence
rate, not the root it converges to).

**The same pattern generalizes directly to a `k`-direction first-order JVP**, for `k` smaller than
`fixed_parameter_ids.len() + eta_ids.len()`. Seed `fixed`/`random` with a plain `ForwardValue` of
`derivatives: Vec<f64>` of length `k` (one entry per caller-chosen direction, each direction's
fixed-effect components contracted through the same `ParameterDomain::coordinate_derivatives`
chart factor `seed_fixed_and_random` uses) and drive the identical plain-diffsol augmented-state
machinery. Diffsol's native `_sens` API (`solve_ode_segment`'s `bdf_sens`) always integrates one
sensitivity vector *per parameter*; there is no evidence it accepts fewer directions than
parameters, so bypassing it (not bending it) is what makes `k < dimension` possible.

Production code (additive, `generic_ode` only):

- `crates/mantra-engine/src/ode.rs`: `seed_fixed_and_random_directional`,
  `solve_ode_segment_directional`, `solve_ode_run_directional`,
  `simulate_subject_ode_forward_directional`.
- `crates/mantra-engine/src/lib.rs`: `PredictionDirectionalSensitivity`,
  `simulate_subject_with_directional_sensitivities`, `conditional_nll_directional_derivative`.
- `crates/mantra-engine/src/telemetry.rs`: a `SolveOrder::Directional` bucket (a different cost
  profile from `First` even when `k` equals `dimension`, since `First` always pays for the full
  dense sensitivity augmentation, the same reasoning that splits `Value` from `First`), plus two
  diagnostic-only, off-by-default closure-call counters (`record_native_sens_closure_call`,
  `record_directional_jac_closure_call`) used in [the batched-k decomposition](#decomposing-the-batched-k--dimension-speedup).

Bolus/infusion boundaries (`apply_ode_boundary_effect`) need no changes: they are
dimension-generic (they read `dimension` from the seeded `ForwardValue`s' own length), and a dose
amount carries a zero tangent regardless of how many directions are tracked.

**Batched directions (`k > 1`) need no extra code.** `seed_fixed_and_random_directional` takes an
arbitrary-length `directions` slice with no `k=1` special-casing.

**Residual-parameter directions.** `conditional_nll_directional_derivative`'s `directions` are in
the joint `[fixed_log; residual_log; eta]` coordinate `conditional_nll_joint_gradient_hessian` uses
(length `n = p+r+q`); `simulate_subject_with_directional_sensitivities` itself is unaffected, since
residual parameters never enter the `generic_ode` RHS. The function computes a first-order
directional derivative (a JVP of a scalar objective), so the exact update is `gradient . v` in the
wider coordinate, with no cross-Hessian term (`conditional_nll_joint_gradient_hessian`'s cross
block exists only because it differentiates twice). The structural term is
`local_gradient[0] * sensitivity.directional_derivatives[j]`, computed from
`record_nll_joint_derivatives`; each residual parameter `a` adds
`local_gradient[1 + a] * sigma[a] * direction[p + a]` (the post-hoc log-chart multiplier the dense
joint gradient applies); and the eta-prior term reads `direction[p + r..]`.

## Evidence

### Correctness

Independent evaluations, per AGENTS.md's production/reference separation:

| Check | Fixture | Oracle | Directions | Max error |
|---|---|---|---|---|
| `ode_directional_independent_oracle_validation` | `two_compartment_iv_bolus` (linear, bolus dose) | `mantra_reference::ode`'s closed-form matrix-exponential sensitivity, projected onto each direction | 5 standard-basis + 2 mixed | 2.0e-6 abs (gate: 1e-5) |
| `ode_nonlinear_directional_independent_oracle_validation` | `one_compartment_iv_bolus_michaelis_menten` (nonlinear RHS, bolus dose) | `mantra_reference::nonlinear_ode`'s closed-form Lambert-W sensitivity, projected onto each direction | 3 standard-basis + 2 mixed | 2.1e-6 abs (gate: 1e-5) |
| `ode_directional_finite_difference_cross_check` | `one_compartment_iv_bolus_michaelis_menten` | central-FD re-solve of the plain value-only path at `theta +/- h*v` (no dual numbers, no diffsol `_sens`/`jac` at all), also perturbing `SIGMA_ADD` via `with_residual_log_coordinates` | 4 mixed fixed+eta + 1 pure-residual | prediction: 1.3e-7 rel (gate: 1e-4); likelihood (nll): 1.9e-3 rel (gate: 3e-3, see below); pure-residual direction: 6.9e-9 rel |
| `ode_directional_residual_coordinate_oracle_validation` | `one_compartment_iv_bolus_michaelis_menten`, `two_compartment_iv_bolus` | `conditional_nll_joint_gradient_hessian`'s dense gradient dotted with the same direction | standard basis (isolating every residual slot) + 2 mixed | 4.7e-5 rel (MM fixture), 1.3e-8 rel (two-compartment); gate 1e-4 |

The mixed (non-basis) directions are the decisive check: they confirm the augmented-state JVP
construction itself is correct, not just that diffsol can recover a one-hot probe. The
pure-residual direction is exact on both sides (residual parameters do not flow through the ODE,
so its structural sub-direction is zero-seeded), and it catches exactly the bugs a finite/no-panic
assertion would miss: a wrong `local_gradient` index, a missing `sigma[a]` multiplier, or a stale
`direction[p..]` eta-prior offset reading into the residual block instead of eta, all of which
still produce a finite number.

**Calibration of the likelihood-level FD gate.** The FD cross-check's nll-level comparison
plateaus at a fixture-specific ~1e-3 relative gap against raw central FD, independent of step size
`h` from `1e-3` down to `1e-6` (measured, ruling out ordinary truncation/roundoff). This is **not**
specific to the new code: the separately validated `conditional_nll_gradient_hessian` shows the
identical ~9e-4 plateau against the same raw eta-only FD on this fixture, while agreeing with
`conditional_nll_directional_derivative`'s pure-eta-direction output to 1.3e-5 relative (asserted
in the harness). It is a property of this fixture/likelihood's curvature interacting with plain
central differencing. The apples-to-apples cross-check against `conditional_nll_gradient_hessian`
is the real correctness gate for the likelihood chain; the raw-FD bound is a looser sanity check
on top of it.

**Event boundaries:** both oracle fixtures dose via bolus; the FD fixture's re-solve exercises the
same event-lowering/boundary code path production uses at plain `f64` precision, confirming
`apply_ode_boundary_effect`'s zero-tangent-dose accumulation for a mixed fixed+eta tangent, not
just the standard basis.

**Synthetic fixture family** (`crates/mantra-fit/examples/support/synthetic_generic_ode.rs`, a
shared `#[path]`-included module following `support/heap.rs`): a linear compartment-chain
`generic_ode` model with three independently controllable axes, `n_states`, `n_fixed`, `n_eta`,
plus a `stiff` flag reproducing `mm_stiff`'s Michaelis-Menten terminal elimination. Dynamics:
`dS_i/dt = KT_i*S_{i-1} - KT_i*S_i` (or the terminal `-KE_i*S_i`/MM term at `S_n`), so `n_states`
grows the chain without touching parameter count. Parameters/etas beyond the structural floor are
decoy multiplicative fixed effects (`SCALE_i`) / etas (`ETA_i`) chained into the carrier
individual parameter: a deliberate benchmark-design choice, not realistic PK structure.
`synthetic_chain_independent_oracle_validation` checks it against a closed-form
matrix-exponential oracle (the chain is an exact linear ODE when `stiff=false`) at two points, one
deliberately with `n_fixed(5) > n_states(2)` and decoy parameters (the case that would catch an
implementation silently dropping a decoy's derivative instead of chaining it through the
carrier), plus a central-FD cross-check for the `stiff=true` branch (no closed form for
Michaelis-Menten elimination):

| Case | n_states | n_fixed | n_eta | Max rel. error |
|---|---:|---:|---:|---:|
| A (structural floor, no decoys) | 3 | 2 | 1 | 1.3e-7 |
| B (`n_fixed > n_states`, 3 decoy fixed + 2 decoy eta) | 2 | 5 | 3 | 5.7e-7 |
| stiff (FD cross-check) | 1 | 2 | 1 | 3.9e-7 |

### Single direction vs. the dense path, at existing fixtures

`directional_sensitivity_benchmark`: wall time (mean over 50 repeated calls) and
`mantra_engine::telemetry` counters for the dense sensitivity path
(`simulate_subject_with_sensitivities`, diffsol-native `bdf_sens`) against a single (`k=1`)
directional JVP, at three existing `generic_ode` fixtures' own joint dimensions:

| Fixture | n states | dimension | dense mean time (µs) | directional (k=1) mean time (µs) | ratio | dense augmented width | directional augmented width | dense mean steps | directional mean steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `two_compartment_iv_bolus` | 2 | 5 | 7047.8 | 522.4 | **0.074** | 12 | 4 | 290 | 238 |
| `one_compartment_iv_bolus_michaelis_menten` | 1 | 3 | 1119.4 | 164.4 | **0.147** | 4 | 2 | 171 | 168 |
| `tier6_mm_oral_sparse` (calibration ladder) | 2 | 5 | 9468.3 | 774.9 | **0.082** | 12 | 4 | 493 | 383 |

A single direction is **7-13x faster** than materializing the full dense sensitivity matrix, even
at modest joint dimensions (3-5). The augmented state width shrinks as the architecture predicts
(`n*(1+dimension)` for dense vs. `n*2` for `k=1`), and the smaller augmented Newton system also
converges in somewhat fewer steps. Each of these fixtures ties `n_states` and `dimension`
together; the sweep below separates them. Plot: `assets/wall_time_ratio.svg`.

### State-count × parameter-count sweep

`directional_sensitivity_dimension_sweep_benchmark`, on the synthetic chain family, sweeps two axes
independently:

- **`n_states` 1→10 at dimension fixed (5)**: the wall-time ratio stays flat, 0.07-0.13; both
  paths' cost scales the same way with state count.
- **dimension (`n_fixed`) 2→25 at `n_states` fixed (3)**: the wall-time ratio **shrinks** from 0.17
  to 0.018 as dimension grows: directional cost scales with direction count, not parameter count,
  while the dense path's `n*(1+dimension)` augmented width keeps growing.

Plots: `assets/dimension_sweep_states_axis.svg`, `assets/dimension_sweep_dimension_axis.svg`.
`verify_directional_sensitivity_dimension_sweep.py` asserts the ratio shrinks with dimension and
stays below 0.1 at the largest swept dimension, plus the predicted augmented-width formula at
every point.

### Batched directions (`k > 1`)

`directional_sensitivity_batched_k_benchmark` sweeps every `k` in `1..=13` (standard-basis
directions) at one `(n_states=3, n_fixed=12, n_eta=1)` point, comparing one batched solve against
`k` separate `k=1` solves, with the dense path as the `k = dimension` anchor. Batching's advantage
widens with `k`, as the augmented-state architecture predicts (one solve's cost grows slowly with
augmented width; `k` separate solves pay the full per-solve fixed cost `k` times). At
`k = dimension`, batched directional also beats the dense path by ~15x at the same augmented width.
Plot: `assets/batched_k_scaling.svg`; full data:
`reports/directional_sensitivity_batched_k_benchmark.json`.
`verify_directional_sensitivity_batched_k_scaling.py` compares linear-fit slopes (the check that
would fail if batching secretly re-solved the ODE `k` times internally instead of once).

The sweep shows a small, reproducible local dip in speedup at a couple of adjacent `k` values
(stable across a 6x `REPEATS` increase, and tied to a genuine step-count change in the same
report): a minor solver-adaptivity effect, not the "batching secretly re-solves `k` times" failure
mode. The verification script's non-decreasing-speedup check carries a small tolerance for it,
documented in the script.

### Decomposing the batched `k = dimension` speedup

`telemetry::OrderTelemetry` carries `mean_newton_iterations_per_step`/`mean_steps_per_solve` split
by `SolveOrder::First` vs `SolveOrder::Directional` (from issues #112/#116), read at every `k`.
diffsol's `OdeSolverStatistics` has no RHS/Jacobian/sens call-count field, so the two closure-call
counters count diffsol's native per-direction `sens` closure inside `solve_ode_segment`/
`solve_ode_run`, and the block-diagonal Newton preconditioner's `jac` closure inside
`solve_ode_segment_directional`/`solve_ode_run_directional`.

| k | directional Newton iter/step | directional steps/solve | directional jac closure calls/solve |
|---:|---:|---:|---:|
| 1 | 1.126 | 299 | 24 |
| 5 | 1.112 | 304 | 72 |
| 8 | 1.111 | 306 | 108 |
| 13 (= dimension) | 1.126 | 307 | 168 |
| dense anchor | 14.573 | 331 | 4394 (native `sens` calls) |

The directional path's Newton iteration count is flat across every swept `k` (1.11-1.14
iter/step), consistent with the `k=1` stiffness/dosing measurement below (≈1.0-1.4) and with
issues #112/#116's finding for the hand-rolled augmented solves generally. The dense path's native
`bdf_sens` corrector needs ~14.6 iter/step at the same dimension, an **iteration_ratio of
12.94x**. Decomposing the `k=dimension` batched-vs-dense wall-time speedup (14.5-14.8x across
repeated runs):

```
batched_vs_dense_speedup ≈ 14.7x = iteration_ratio (12.94x) x overhead_ratio (~1.1-1.15x)
```

**The gap is almost entirely Newton iteration count**, not a separate per-call closure-rebuild
overhead: the closure_call_ratio (dense's native `sens` closure called ~26x more often per solve
than directional's `jac` closure) does not become an independent multiplicative surcharge once the
iteration-count factor is removed. The residual overhead_ratio is small (~1.1-1.15x), mostly
attributable to more Newton iterations invoking each closure more often, not to the closures being
individually more expensive per call. This is a measurement, not a correctness gate; it changes no
production logic.

### Stiffness / event-density axis

`directional_sensitivity_stiffness_event_density_benchmark` crosses `stiff` (`mm_stiff`'s shape at
`n_states=1`) against dosing density (`synthetic_chain_multidose_subject`, a parameterized
dose-count/spacing helper):

| stiff | dosing | dense (µs) | directional k=1 (µs) | ratio | dense steps | directional steps |
|---|---|---:|---:|---:|---:|---:|
| false | sparse (1 dose) | 755 | 117 | 0.155 | 122 | 138 |
| false | dense (20 doses) | 6261 | 1248 | 0.199 | 1979 | 1948 |
| true | sparse (1 dose) | 1170 | 169 | 0.144 | 168 | 157 |
| true | dense (20 doses) | 8337 | 1083 | 0.130 | 1384 | 1235 |

The directional primitive's advantage holds across all four cells (0.13-0.20): neither stiffness
nor heavier dosing erodes it. Plot: `assets/stiffness_event_density_ratio.svg`.

## Regenerating

Oracles, the single-direction benchmark and its verification:

```sh
just directional-sensitivity-spike
```

runs

```sh
cargo run --release -p mantra-engine --example ode_directional_independent_oracle_validation
cargo run --release -p mantra-engine --example ode_nonlinear_directional_independent_oracle_validation
cargo run --release -p mantra-engine --example ode_directional_finite_difference_cross_check
cargo run --release -p mantra-fit --example directional_sensitivity_benchmark
python3 validation/scripts/verify_directional_sensitivity_scaling.py
```

Residual-coordinate oracle, synthetic-chain oracle, dimension sweep, batched-k and
stiffness/event-density benchmarks and their verifications:

```sh
just directional-sensitivity-spike-round2
```

runs

```sh
cargo run --release -p mantra-engine --example ode_directional_residual_coordinate_oracle_validation
cargo run --release -p mantra-fit --example synthetic_chain_independent_oracle_validation
cargo run --release -p mantra-fit --example directional_sensitivity_dimension_sweep_benchmark
cargo run --release -p mantra-fit --example directional_sensitivity_batched_k_benchmark
cargo run --release -p mantra-fit --example directional_sensitivity_stiffness_event_density_benchmark
python3 validation/scripts/verify_directional_sensitivity_dimension_sweep.py
python3 validation/scripts/verify_directional_sensitivity_batched_k_scaling.py
python3 validation/scripts/verify_directional_sensitivity_stiffness_event_density.py
```

The plots have no recipe; regenerate them from the reports with:

```sh
python3 validation/scripts/plot_directional_sensitivity_scaling.py
python3 validation/scripts/plot_directional_sensitivity_dimension_sweep.py
python3 validation/scripts/plot_directional_sensitivity_batched_k_scaling.py
python3 validation/scripts/plot_directional_sensitivity_stiffness_event_density.py
```

All on demand; none is part of `just validation`.

## History

- 2026-09-12 (`e2d3fa56`): directional primitive, linear/nonlinear oracles, FD cross-check and the
  single-direction benchmark at three existing fixtures; gate positive on agreement, scaling
  suggested but unmeasured.
- 2026-09-12 (`2d00c417`): residual-parameter directions (a breaking, additive-dimension change to
  `conditional_nll_directional_derivative`'s signature, every caller updated), synthetic chain
  family, dimension sweep (scaling confirmed), batched `k > 1` and the stiffness/event-density axis.
  Composition with #129 resolved on the issue by #129's adjoint agreement.
- 2026-09-12 (`bfac63eb`): batched-k sweep widened from `{1,2,3,5,8,13}` to every `k` in `1..=13`,
  with the Newton-iteration decomposition of the `k = dimension` speedup; this sweep supersedes
  the 6-point sweep's table (which reported 6.59x batched-vs-separate and 2165µs vs. 32056µs
  batched-vs-dense at `k = 13`). The current numbers are in
  `reports/directional_sensitivity_batched_k_benchmark.json`.
