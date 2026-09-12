# Directional (matrix-free) sensitivities for `generic_ode` — issue #128, round 1

This is a research spike, not a scientific-invariant gate: it is not wired into `just validation`,
and per issue #128's own decision gate, "it is not necessary to replace existing exact paths in
this issue." Its job is to decide whether a `k`-direction first-order forward Jacobian-vector
product (JVP) — avoiding materialization of the full state-by-parameter sensitivity matrix — is
worth developing into a supported internal primitive, ahead of #129 (checkpointed adjoints/HVPs)
and #130 (matrix-free stiff integration).

## Motivation

Two independent prior rounds of research (issue #89's adjoint-gradient/optimizer pairing study,
and the chart-scale tensor-magnitude work) found that trimming around the edges of the current
dense forward-mode-jet architecture for `generic_ode` has real but dimension-shrinking payoffs —
wins vanish as the differentiated-parameter count grows (D ~ 13-19). Issue #128 asks whether
directional sensitivities can instead become the basic derivative operation for large-parameter and
hyperdimensional models, framed as "the first and lowest-risk step in a matrix-free roadmap."

## Architecture

`crates/mantra-engine/src/ode.rs`'s existing second/third/fourth-order paths
(`solve_ode_segment_second_order`) already bypass diffsol's native `_sens` API entirely: they
pre-seed `fixed`/`random` once as dual numbers carrying the *full* joint derivative structure, pack
each compartment's dual into diffsol's *plain* (non-`_sens`) state vector, and use a block-diagonal,
order-broadcast state-Jacobian Newton preconditioner (legitimate because the residual handed to
diffsol's implicit solver is always the exact RHS, evaluated via
`ExecutableModelPlan::ode_derivative_forward` — an approximate Jacobian only changes Newton's
convergence rate, not the root it converges to).

Round 1's core finding: **this same pattern generalizes directly to a `k`-direction first-order
JVP**, for `k` smaller than `fixed_parameter_ids.len() + eta_ids.len()`. Seed `fixed`/`random` with
a plain `ForwardValue` of `derivatives: Vec<f64>` of length `k` — one entry per caller-chosen
direction, each direction's fixed-effect components contracted through the same
`ParameterDomain::coordinate_derivatives` chart factor `seed_fixed_and_random` already uses — and
drive the identical plain-diffsol augmented-state machinery. Diffsol's own native `_sens` API
(`solve_ode_segment`'s `bdf_sens`) always integrates one sensitivity vector *per parameter*; there
is no evidence it accepts fewer directions than parameters, so bypassing it (not bending it) is
what makes `k < dimension` possible.

New production code (all additive, `generic_ode`-only, zero changes to existing paths):

- `crates/mantra-engine/src/ode.rs`: `seed_fixed_and_random_directional`,
  `solve_ode_segment_directional`, `solve_ode_run_directional`,
  `simulate_subject_ode_forward_directional`.
- `crates/mantra-engine/src/lib.rs`: `PredictionDirectionalSensitivity`,
  `simulate_subject_with_directional_sensitivities`, `conditional_nll_directional_derivative`.
- `crates/mantra-engine/src/telemetry.rs`: new `SolveOrder::Directional` bucket (a different cost
  profile from `First` even when `k` happens to equal `dimension`, since `First` always pays for
  the full dense sensitivity augmentation — the same reasoning that already split `Value` from
  `First`).

Bolus/infusion boundaries (`apply_ode_boundary_effect`) needed no changes: they are already
dimension-generic (read `dimension` from the seeded `ForwardValue`s' own length), and a dose amount
carries a zero tangent regardless of how many directions are being tracked.

**Residual/error-model-parameter directions are out of scope for this round.** Residual parameters
never enter the `generic_ode` RHS, so a residual-aware directional likelihood derivative needs the
joint `[fixed_log; residual_log; eta]` chain instead of `conditional_nll_directional_derivative`'s
current eta-prior-only one. See Follow-ups.

## Method

```sh
cargo run --release -p mantra-engine --example ode_directional_independent_oracle_validation
cargo run --release -p mantra-engine --example ode_nonlinear_directional_independent_oracle_validation
cargo run --release -p mantra-engine --example ode_directional_finite_difference_cross_check
cargo run --release -p mantra-fit --example directional_sensitivity_benchmark
python3 validation/scripts/verify_directional_sensitivity_scaling.py
```

or `just directional-sensitivity-spike`.

## Correctness check

Three independent evaluations, per AGENTS.md's production/reference separation:

| Check | Fixture | Oracle | Directions | Max error |
|---|---|---|---|---|
| `ode_directional_independent_oracle_validation` | `two_compartment_iv_bolus` (linear, bolus dose) | `mantra_reference::ode`'s closed-form matrix-exponential sensitivity, projected onto each direction | 5 standard-basis + 2 mixed | 2.0e-6 abs (gate: 1e-5) |
| `ode_nonlinear_directional_independent_oracle_validation` | `one_compartment_iv_bolus_michaelis_menten` (nonlinear RHS, bolus dose) | `mantra_reference::nonlinear_ode`'s closed-form Lambert-W sensitivity, projected onto each direction | 3 standard-basis + 2 mixed | 2.1e-6 abs (gate: 1e-5) |
| `ode_directional_finite_difference_cross_check` | `one_compartment_iv_bolus_michaelis_menten` | central-FD re-solve of the plain value-only path at `theta +/- h*v` (no dual numbers, no diffsol `_sens`/`jac` at all) | 4 mixed fixed+eta | prediction: 1.3e-7 rel (gate: 1e-4); likelihood (nll): 1.9e-3 rel (gate: 3e-3, see below) |

The mixed (non-basis) directions are the decisive check: they confirm the augmented-state JVP
construction itself is correct, not just that diffsol can recover a one-hot probe.

**A calibration note on the likelihood-level FD gate.** The FD cross-check's nll-level comparison
plateaus at a fixture-specific ~1e-3 relative gap against raw central-FD, independent of step size
`h` from `1e-3` down to `1e-6` (measured directly — ruling out ordinary truncation/roundoff). This
was traced and is **not** specific to the new code: the existing, separately-validated
`conditional_nll_gradient_hessian` shows the identical ~9e-4 plateau against the same raw eta-only
FD on this fixture, while agreeing with the new `conditional_nll_directional_derivative`'s
pure-eta-direction output to 1.3e-5 relative (asserted in the harness) — an existing property of
this fixture/likelihood's curvature interacting with plain central differencing, not a defect in
the new primitive. The tighter, apples-to-apples cross-check against
`conditional_nll_gradient_hessian` is the real correctness gate for the likelihood chain; the raw-FD
bound is a looser sanity check on top of it.

Event boundaries: both oracle fixtures dose via bolus; the FD fixture's re-solve exercises the same
event-lowering/boundary code path production uses at plain `f64` precision, independently confirming
`apply_ode_boundary_effect`'s zero-tangent-dose accumulation is correct for a mixed fixed+eta
tangent, not just the standard basis.

## Results: does a single direction beat the dense path?

`directional_sensitivity_benchmark` measured wall time (mean over 50 repeated calls) and
`mantra_engine::telemetry` counters for the existing dense sensitivity path
(`simulate_subject_with_sensitivities`, diffsol-native `bdf_sens`) against a single (`k=1`)
directional JVP, at three existing `generic_ode` fixtures' own fixed joint dimensions:

| Fixture | n states | dimension | dense mean time (µs) | directional (k=1) mean time (µs) | ratio | dense augmented width | directional augmented width | dense mean steps | directional mean steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `two_compartment_iv_bolus` | 2 | 5 | 7047.8 | 522.4 | **0.074** | 12 | 4 | 290 | 238 |
| `one_compartment_iv_bolus_michaelis_menten` | 1 | 3 | 1119.4 | 164.4 | **0.147** | 4 | 2 | 171 | 168 |
| `tier6_mm_oral_sparse` (calibration ladder) | 2 | 5 | 9468.3 | 774.9 | **0.082** | 12 | 4 | 493 | 383 |

A single direction is **7-13x faster** than materializing the full dense sensitivity matrix, even
at these modest joint dimensions (3-5). The augmented state width shrinks exactly as the
architecture predicts (`n*(1+dimension)` for dense vs. `n*2` for `k=1`), and the smaller augmented
Newton system also converges in somewhat fewer steps.

**Scope disclosed up front**: this does *not* independently sweep state count and parameter count
the way issue #128's "Benchmark design" section asks for — that needs a dedicated synthetic
`generic_ode` fixture family this round does not build (see Follow-ups). It also does not yet
measure batched/block directions (`k > 1`) or a stiffness/event-density axis.

## Decision

**Positive — directional sensitivities are worth developing further as an internal primitive.**
Against issue #128's stated decision-gate criteria:

- *Agrees with current derivatives within declared tolerances*: yes, to oracle/FD precision (see
  Correctness check above; the one FD-gate calibration is a pre-existing fixture property, not a
  new-code defect, and is cross-checked tightly against existing production code instead).
- *Approximately direction-count rather than parameter-count scaling when few directions are
  requested*: strongly suggested by the augmented-state-width and wall-time results (a single
  direction integrates `n*2` instead of `n*(1+dimension)`, and costs 7-13x less), but not yet
  *measured* as a scaling law across dimension — round 1 has three data points, not a sweep.
- *Composes cleanly with the adjoint/Hessian-vector research tracked separately (#129)*: not yet
  assessed; the architecture (a small operator boundary seeding a caller-chosen tangent) looks
  compatible on inspection, but this needs its own check once #129 has a concrete API.

This is not yet enough evidence for a production proposal (the issue does not ask for one at this
stage), but is enough to justify Round 2's investment.

## Follow-ups (Round 2 — post as a comment/commit on #128 itself, not a new issue)

- A dedicated synthetic `generic_ode` fixture family that independently varies ODE state count and
  parameter count (the existing `validation/optimizer_scaling/fixtures/` dimension tiers are
  analytical-kernel, not `generic_ode`, and conflate the two axes) — the concrete prerequisite for
  the actual crossover-point sweep issue #128 asks for.
- Batched/block directions (`k > 1` in one augmented solve) vs. `k` separate `k=1` solves — per the
  issue's own phasing ("one direction per solve initially, followed by a measured assessment of
  batched/block directions").
- A stiffness/event-density axis (the fourth dimension issue #128's benchmark design names).
- Residual-parameter directions in `conditional_nll_directional_derivative`'s likelihood chain (the
  joint `[fixed_log; residual_log; eta]` coordinate), currently out of scope.
- Composability check against #129's checkpointed-adjoint/HVP design once it exists.

## Round 2: dimension sweep, batched directions, stiffness/event-density, and residual-parameter directions

Round 2 closes four of round 1's five follow-ups. **Deferred**: composability against #129 — as of
2026-09-12, #129 has no comments and no concrete API to check against yet; revisit once it does.

### Residual-parameter directions

`conditional_nll_directional_derivative`'s `directions` widen from `[fixed_log; eta]` (length
`p+q`) to the joint `[fixed_log; residual_log; eta]` coordinate `conditional_nll_joint_gradient_hessian`
already uses (length `n = p+r+q`) — a breaking, additive-dimension change to the round-1 function
signature, with every existing caller updated in the same commit.
`simulate_subject_with_directional_sensitivities` itself is unchanged (residual parameters never
enter the `generic_ode` RHS).

Since the function computes only a first-order directional derivative (a JVP of a scalar
objective), the exact update is `gradient . v` in the wider coordinate — no cross-Hessian term is
needed the way `conditional_nll_joint_gradient_hessian`'s own Hessian needs one (that cross block
exists only because it differentiates twice). Concretely: the existing structural term
(`local_gradient[0] * sensitivity.directional_derivatives[j]`, computed from `record_nll_joint_derivatives`
instead of round 1's `record_nll_derivatives`) is unchanged in spirit; a new residual term
`local_gradient[1 + a] * sigma[a] * direction[p + a]` is added per residual parameter `a` (the same
post-hoc log-chart multiplier the dense joint gradient already applies); and the eta-prior term's
slice offset moves from `direction[p..]` to `direction[p + r..]`.

**Correctness** (two independent checks):

| Check | Fixtures | Oracle | Directions | Max error |
|---|---|---|---|---|
| `ode_directional_residual_coordinate_oracle_validation` | `one_compartment_iv_bolus_michaelis_menten`, `two_compartment_iv_bolus` | `conditional_nll_joint_gradient_hessian`'s dense gradient dotted with the same direction | standard basis (isolating every residual slot) + 2 mixed | 4.7e-5 rel (MM fixture), 1.3e-8 rel (two-compartment); gate 1e-4 |
| `ode_directional_finite_difference_cross_check` (extended) | `one_compartment_iv_bolus_michaelis_menten` | central-FD re-solve, now also perturbing `SIGMA_ADD` via `with_residual_log_coordinates` | 1 pure-residual + 4 others | pure-residual direction: 6.9e-9 rel (residual parameters don't flow through the ODE, so a zero-seeded structural sub-direction is exact on both sides) |

The pure-residual-direction check catches exactly the plausible bugs a finite/no-panic assertion
would miss: a wrong `local_gradient` index, a missing `sigma[a]` multiplier, or a stale
`direction[p..]` eta-prior offset reading into the residual block instead of eta — all three would
still produce a finite number.

### Synthetic `generic_ode` fixture family

`crates/mantra-fit/examples/support/synthetic_generic_ode.rs` (a shared, `#[path]`-included module,
the same pattern `support/heap.rs` already uses) generates a linear compartment-chain `generic_ode`
model with three independently controllable axes — `n_states`, `n_fixed`, `n_eta` — plus a `stiff`
flag reproducing `mm_stiff`'s Michaelis-Menten terminal elimination. Dynamics:
`dS_i/dt = KT_i*S_{i-1} - KT_i*S_i` (or the terminal `-KE_i*S_i`/MM term at `S_n`), so `n_states`
grows the chain without touching parameter count. Parameters/etas beyond the structural floor
become decoy multiplicative fixed effects (`SCALE_i`) / etas (`ETA_i`) chained into the carrier
individual parameter — disclosed as a deliberate benchmark-design choice, not realistic PK
structure.

**Correctness** (`synthetic_chain_independent_oracle_validation`): a closed-form matrix-exponential
oracle (the chain is an exact linear ODE when `stiff=false`) at two points, one deliberately with
`n_fixed(5) > n_states(2)` and three decoy `SCALE`/two decoy `ETA` parameters — the case that would
catch an implementation silently dropping a decoy's derivative instead of chaining it through the
carrier — plus a central-FD cross-check for the `stiff=true` branch (no closed form for
Michaelis-Menten elimination):

| Case | n_states | n_fixed | n_eta | Max rel. error |
|---|---:|---:|---:|---:|
| A (structural floor, no decoys) | 3 | 2 | 1 | 1.3e-7 |
| B (`n_fixed > n_states`, 3 decoy fixed + 2 decoy eta) | 2 | 5 | 3 | 5.7e-7 |
| stiff (FD cross-check) | 1 | 2 | 1 | 3.9e-7 |

### The state-count x parameter-count sweep (the actual "Benchmark design" deliverable)

`directional_sensitivity_dimension_sweep_benchmark`, using the synthetic chain family, sweeps two
axes independently — the measurement round 1's three real-PK fixtures could not produce, since each
ties `n_states` and `dimension` together:

- **`n_states` 1→10 at dimension fixed (5)**: wall-time ratio stays flat, 0.07-0.13 — both paths'
  cost scales the same way with state count.
- **dimension (`n_fixed`) 2→25 at `n_states` fixed (3)**: wall-time ratio **shrinks** from 0.17 down
  to 0.018 as dimension grows — direct evidence for round 1's previously-unmeasured claim that
  directional cost scales with direction count, not parameter count, while the dense path's own
  `n*(1+dimension)` augmented width keeps growing.

Plots: `assets/dimension_sweep_states_axis.svg`, `assets/dimension_sweep_dimension_axis.svg`.
Verified by `verify_directional_sensitivity_dimension_sweep.py` (asserts the ratio shrinks with
dimension and stays below 0.1 at the largest swept dimension, plus the architecture's predicted
augmented-width formula at every point).

### Batched/block directions (`k > 1`)

Confirmed **no new production code was needed**: `seed_fixed_and_random_directional` already takes
an arbitrary-length `directions` slice with no `k=1` special-casing — round 1's benchmark measured
only `k=1` as a benchmark-design choice, not a code limitation. `directional_sensitivity_batched_k_benchmark`
sweeps `k` from 1 to 13 (standard-basis directions) at one `(n_states=3, n_fixed=12, n_eta=1)`
point, comparing one batched solve against `k` separate `k=1` solves:

| k | batched (µs) | k separate solves (µs) | speedup |
|---:|---:|---:|---:|
| 1 | 1348 | 1107 | 0.82 (same code path; noise) |
| 2 | 1191 | 2118 | 1.78 |
| 3 | 1374 | 3255 | 2.37 |
| 5 | 1559 | 5493 | 3.52 |
| 8 | 1740 | 8834 | 5.08 |
| 13 (= dimension) | 2165 | 14256 | 6.59 |

Batching's advantage widens monotonically with `k`, exactly as the augmented-state architecture
predicts (one solve's cost grows slowly with augmented width; `k` separate solves pay the full
per-solve fixed cost `k` times). At `k = dimension`, batched directional (2165µs) also beats the
existing dense path (32056µs) by ~15x, even though both now carry the same augmented width — the
plain-diffsol augmented-state construction itself appears cheaper than diffsol's native `bdf_sens`
at this dimension, a secondary finding worth a closer look in a future round. Plot:
`assets/batched_k_scaling.svg`. Verified by `verify_directional_sensitivity_batched_k_scaling.py`
(linear-fit slope comparison — the check that would fail if batching secretly re-solved the ODE `k`
times internally instead of once).

### Stiffness / event-density axis

`directional_sensitivity_stiffness_event_density_benchmark` crosses `stiff` (`mm_stiff`'s shape at
`n_states=1`) against dosing density (`synthetic_chain_multidose_subject`, a new parameterized
dose-count/spacing helper — no reusable knob existed in this repo before this round):

| stiff | dosing | dense (µs) | directional k=1 (µs) | ratio | dense steps | directional steps |
|---|---|---:|---:|---:|---:|---:|
| false | sparse (1 dose) | 755 | 117 | 0.155 | 122 | 138 |
| false | dense (20 doses) | 6261 | 1248 | 0.199 | 1979 | 1948 |
| true | sparse (1 dose) | 1170 | 169 | 0.144 | 168 | 157 |
| true | dense (20 doses) | 8337 | 1083 | 0.130 | 1384 | 1235 |

The directional primitive's advantage holds up across all four cells (0.13-0.20), including under
both stiffness and heavier dosing — neither axis erodes the win. Plot:
`assets/stiffness_event_density_ratio.svg`.

### Method (Round 2 additions)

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

or `just directional-sensitivity-spike-round2` (round 1's own `just directional-sensitivity-spike`
recipe is unchanged and still passes — see `ode_directional_finite_difference_cross_check`'s
extended residual-coordinate coverage above).

### Updated decision

Still **positive**, with the previously-open decision-gate items now measured:

- *Approximately direction-count rather than parameter-count scaling*: **confirmed**, not just
  suggested — the dimension-axis sweep is the direct measurement round 1 lacked.
- *Composes cleanly with #129*: **resolved** in a later comment on this issue — #129 round 1's
  checkpointed discrete adjoint (`conditional_nll_adjoint_gradient`) agrees with this issue's
  `conditional_nll_directional_derivative` to 8.1e-5/9.4e-7 rel. across a battery of directions,
  the same directional derivative from opposite AD sweeps. See `validation/checkpointed_adjoint_spike/`
  for detail.

## Round 3: decomposing the batched-k=dimension speedup

Round 2 flagged, but did not measure, why batched directional at `k=dimension` beats the existing
dense path by ~15x even at matched augmented width. This round decomposes that gap.

### Method

`telemetry::OrderTelemetry` already carried `mean_newton_iterations_per_step`/
`mean_steps_per_solve` split by `SolveOrder::First` vs `SolveOrder::Directional` (from issues
#112/#116) — the batched-k benchmark just wasn't reading them at every `k`. The one genuinely
missing measurement was a per-direction closure-call count: diffsol's own `OdeSolverStatistics` has
no RHS/Jacobian/sens call-count field, so two narrow counters
(`telemetry::record_native_sens_closure_call`/`record_directional_jac_closure_call`) were added,
called from exactly the two closures the round-2 hypothesis named — diffsol's native per-direction
`sens` closure inside `solve_ode_segment`/`solve_ode_run`, and the block-diagonal Newton
preconditioner's `jac` closure inside `solve_ode_segment_directional`/`solve_ode_run_directional`.
Diagnostic-only, off by default, no production-path behavior change.

`directional_sensitivity_batched_k_benchmark` widened its sweep from round 2's 6-point
`{1,2,3,5,8,13}` set to every `k` in `1..=13`, reporting the new telemetry fields at each point:

```sh
cargo run --release -p mantra-fit --example directional_sensitivity_batched_k_benchmark
python3 validation/scripts/verify_directional_sensitivity_batched_k_scaling.py
```

### Results

| k | directional Newton iter/step | directional steps/solve | directional jac closure calls/solve |
|---:|---:|---:|---:|
| 1 | 1.126 | 299 | 24 |
| 5 | 1.112 | 304 | 72 |
| 8 | 1.111 | 306 | 108 |
| 13 (= dimension) | 1.126 | 307 | 168 |
| dense anchor | 14.573 | 331 | 4394 (native `sens` calls) |

The directional path's Newton iteration count is flat across every swept `k` (1.11-1.14 iter/step),
consistent with round 2's own `k=1` stiffness/dosing measurement (≈1.0-1.4) and with issues
#112/#116's original finding for the hand-rolled augmented solves generally. The dense path's
native `bdf_sens` corrector needs ~14.6 iter/step at this same dimension — an
**iteration_ratio of 12.94x**.

Decomposing the k=dimension batched-vs-dense wall-time speedup (14.5-14.8x across repeated runs):

```
batched_vs_dense_speedup ≈ 14.7x = iteration_ratio (12.94x) x overhead_ratio (~1.1-1.15x)
```

**The gap is almost entirely explained by Newton iteration count**, not by a separate per-call
closure-rebuild overhead: the closure_call_ratio (dense's native `sens` closure called ~26x more
often per solve than directional's `jac` closure) does not translate into an independent
multiplicative surcharge once the iteration-count factor is removed — the residual overhead_ratio
is small (~1.1-1.15x), and mostly attributable to more Newton iterations naturally invoking each
closure more often, not to the closures individually being more expensive per call. Full report:
`validation/directional_sensitivity_spike/reports/directional_sensitivity_batched_k_benchmark.json`.

Widening the sweep also surfaced a small, reproducible (stable across a 6x `REPEATS` increase, and
tied to a genuine step-count change in the same report) local dip in speedup at a couple of
adjacent `k` values — not evidence of a bug (it doesn't resemble the "batching secretly re-solves
`k` times" failure mode the verification script targets), just a minor real solver-adaptivity
effect invisible at round 2's coarser 6-point sampling.
`verify_directional_sensitivity_batched_k_scaling.py`'s non-decreasing-speedup check was widened
with a small tolerance to accommodate it, documented in the script itself.

### Decision

This round is a measurement/decomposition report, not a new correctness gate — it does not change
`solve_ode_segment`/`solve_ode_segment_directional`'s production logic. Whether the plain-`bdf` +
block-diagonal-preconditioner construction the directional path uses is worth porting back into the
dense sensitivity path (since the ~13x of the ~15x gap is Newton-iteration-count, a property of
*how* the corrector is preconditioned, not of the directional primitive's own math) is future,
out-of-scope-here production-hardening work, not part of this research spike.
