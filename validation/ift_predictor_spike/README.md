# IFT predictor-corrector eta warm starts (issue #138)

## Context

Issue #118 warm-starts each subject's conditional-mode ("EBE") search from the
last *accepted* outer-iteration `eta_hat` (`SubjectModeCache`,
`crates/mantra-engine/src/lib.rs`). That seed is coordinate-agnostic: every
line-search trial within one outer iteration, and the first gradient
evaluation of the next outer iteration, reuses the identical seed regardless
of how far the trial coordinate has actually moved from the point that
`eta_hat` was solved at. Issue #138 proposes a first-order Taylor correction
instead:

```text
eta_pred = eta_hat_accepted + (D eta_hat / D theta) * delta_theta
```

using the mode-sensitivity Jacobian `D eta_hat / D theta = -H_eta_eta^-1
Q_eta_theta` that `mantra-information`'s implicit-function-theorem (IFT)
closure already derives as a byproduct of computing the exact population
gradient under the default `LaplaceGradientBackend::FullImplicitClosure`.
**This is a decision-gated spike, not a default-on behavior change**: the
existing damped-Newton stationarity/curvature checks remain the sole
authority over convergence; the predictor only proposes a starting point, and
falls back to the plain last-accepted `eta_hat` (or cold start) on any
non-finite or otherwise unusable prediction.

## Implementation summary

- `crates/mantra-information/src/population_conditional_nll_closure.rs`:
  `SubjectLaplaceImplicitFunctionTheoremClosure` now carries
  `eta_theta_sensitivity` (previously computed internally and discarded), and
  a new `population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`
  aggregates it into a `SubjectSensitivityMap` alongside the existing
  gradient/Hessian — reusing the same per-subject closure evaluations, not a
  second solve.
- `crates/mantra-engine/src/lib.rs`: `SubjectModeCache` gained
  `record_predictor_state`/`predicted_seed_for`. The latter returns `None`
  (never a panic, never a clamped value) when no predictor state has been
  recorded yet, the coordinate dimension doesn't match, or any predicted
  coordinate is non-finite — callers fall back to the plain accepted-`eta_hat`
  seed in every such case. `crates/mantra-engine/src/telemetry.rs` gained
  `predictor_seed_attempts`/`predictor_seed_used`/`predictor_seed_fallback_*`
  counters in the same process-global, off-by-default pattern as the rest of
  that module.
- `crates/mantra-model/src/lib.rs`: new `RuntimePolicy.eta_predictor: EtaPredictorMode`
  (`Off` default, `AcceptedStep`, `AcceptedStepAndLineSearch`). Rejected
  explicitly (`MantraError::Validation`, not a silent no-op) when combined
  with `LaplaceGradientBackend::ImplicitAdjoint` (which deliberately never
  forms `D eta_hat / D theta` — that is the entire point of the adjoint
  trick) or with an optimizer this spike didn't wire (`Rtr`/`Rbfgs`).
- `crates/mantra-fit/src/lib.rs` (`run_descent`, shared by `NaturalGradient`/
  `Fisher`/`Euclidean`) and `crates/mantra-fit/src/bfgs.rs` (`Bfgs`/`Lbfgs`):
  wired both evaluation scopes. `AcceptedStep` predicts only each outer
  iteration's first (undamped) line-search trial from the last accepted
  point's sensitivity; `AcceptedStepAndLineSearch` predicts every serial
  backtracked trial from that same accepted base — never from a rejected
  trial, preserving the thread-count-determinism invariant issue #118
  established.
- A real, easy-to-miss ordering hazard: `mantra-fit`'s `JointCoordinates::to_vec()`
  is `[fixed; omega; residual]` order, but the IFT closure's `theta`
  (`eta_theta_sensitivity`'s columns) is `[fixed_log; residual_log;
  omega_log_cholesky]` order. A new `JointCoordinates::to_theta_order_vec()`
  performs the correct reordering; `to_theta_order_vec_reorders_omega_and_residual_relative_to_to_vec`
  (`crates/mantra-fit/src/lib.rs`) pins this down directly.
- `mantra fit --eta-predictor {off,accepted-step,accepted-step-and-line-search}`
  (default `off`) exposes the policy from the CLI, alongside the existing
  `--eta-optimizer`/`--laplace-gradient-backend` flags.

## Correctness evidence

- `crates/mantra-engine/src/lib.rs`: `predicted_seed_for_matches_hand_computed_linear_taylor_prediction`
  checks the linear-algebra result against a hand-computed value exactly (not
  a tolerance — this is arithmetic, not a numerical solve);
  `predicted_seed_for_rejects_non_finite_predictions` confirms the fallback
  contract; `evaluate_population_with_predicted_seed_is_bitwise_identical_across_thread_counts_and_matches_cold_start`
  extends issue #118's own cold-vs-warm test pattern to the predictor path.
- `crates/mantra-fit/src/lib.rs`: `predictor_corrector_accepted_step_only_matches_baseline_fit`
  and `predictor_corrector_line_search_continuation_matches_baseline_fit` run
  a full `fit_natural_gradient` to convergence on a synthetic recovery
  fixture with the predictor off vs. on and require the final objective and
  every fixed/Omega/residual estimate to agree to `1e-6` — not just
  "qualitatively similar," since both runs share the identical exact
  convergence test and no randomness, so any disagreement beyond solver noise
  would indicate a predictor bug (a corrupted sensitivity, the
  `to_theta_order_vec` reordering, or a fallback-path defect).
  `eta_predictor_with_implicit_adjoint_backend_is_an_explicit_error` and
  `eta_predictor_is_rejected_for_unwired_optimizers` cover the explicit-error
  safeguards. All pass; `just check` (fmt/clippy/full workspace test suite)
  and `just schemas-check` are clean with this change.

## Cost evidence: Tier 6 calibration-ladder fixture

`crates/mantra-fit/examples/eta_predictor_spike.rs` reproduces
`calibration_ladder.rs`'s Tier 6 harness for one seeded simulated replicate
(`generic_ode` Michaelis-Menten, 8 subjects, the fixture #112/#118 were
originally measured against — `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse*`),
fitting with `eta_predictor` off vs. `AcceptedStep` vs.
`AcceptedStepAndLineSearch` at two iteration budgets, with
`mantra_engine::telemetry` enabled. `FitConfig.initial_step = 0.1` throughout
(Tier 6's documented requirement, `validation/calibration_ladder/README.md`).

### 30-iteration budget (matches #117/#118's original measurement regime)

| eta_predictor | objective | converged | mean eta it. | BDF steps | predictor used | wall (ms) |
|---|---:|---|---:|---:|---:|---:|
| `Off` | 24.7073 | false | 2.27 | 1,298,196 | 0 | 2,692 |
| `AcceptedStep` | 24.7073 | false | 1.82 | 940,138 | 232 | 2,346 |
| `AcceptedStepAndLineSearch` | 24.7073 | false | 1.82 | 940,138 | 232 | 2,343 |

At this budget: **19.8% fewer mean conditional-mode iterations, 27.6% fewer
BDF steps, ~13% less wall time**, with the identical objective (to the
printed precision) across all three policies. `AcceptedStep` and
`AcceptedStepAndLineSearch` are indistinguishable here — the first
(undamped) trial each outer iteration was evidently accepted without
backtracking often enough on this fixture/budget that the extra
backtracked-trial predictions `AcceptedStepAndLineSearch` adds were rarely
exercised beyond what `AcceptedStep` already covers.

### 250-iteration budget (matches `calibration_ladder.rs`'s real study budget; Tier 6 still doesn't fully converge within it — a known, separately filed gap, issue #133)

| eta_predictor | objective | converged | mean eta it. | BDF steps | predictor used | wall (ms) |
|---|---:|---|---:|---:|---:|---:|
| `Off` | 10.8673 | false | 1.86 | 13,979,655 | 0 | 27,703 |
| `AcceptedStep` | 10.8673 | false | 1.81 | 22,431,916 | 1,992 | 29,897 |
| `AcceptedStepAndLineSearch` | 10.8673 | false | 1.81 | 22,431,916 | 1,992 | 29,877 |

At this longer budget the picture **reverses**: mean eta iterations only
drops marginally (2.7%), while total BDF steps **increase 60.5%** and wall
time is **~8% worse**. The objective still agrees across all three policies
to the printed precision, so this is not a correctness regression or a
different stationary point — the predictor is not free, and over a long,
still-not-converged trajectory it is plausibly proposing starting points
that, while each individually accepted by the fallback/non-finite
safeguards, sit farther from the true mode than the cheap last-accepted
`eta_hat` would on later iterations of this particular ridge-y fixture (see
`validation/calibration_ladder/README.md`'s own discussion of Tier 6's
identifiability ridge and #133's still-open non-convergence-within-250-iterations
gap) — each such prediction still has to be corrected by the same
damped-Newton solver, and a worse starting point costs more, not fewer, BDF
steps to correct.

### Reproducing

```sh
cargo run --release -p mantra-fit --example eta_predictor_spike
```

Edit `FitConfig.max_iterations` in that file to reproduce either budget row
above (currently checked in at 250; the 30-iteration row was captured by
temporarily setting `max_iterations: 30, objective_tolerance:
FitConfig::default().objective_tolerance`).

## Decision

**Conditionally useful, not yet a default-on recommendation.** The predictor
delivers a real, measurable reduction in conditional-mode iterations and BDF
solve cost in the early-iteration regime the original #112/#117/#118 cost
problem was measured in, with zero observed effect on the converged
objective or mode selection on every fixture tested (both the Tier 6
replicate here and the synthetic multi-subject recovery fixture in
`crates/mantra-fit/src/lib.rs`'s unit tests). But the same fixture shows the
predictor's cost can **reverse** — a net BDF-step and wall-time regression —
once the outer loop runs long enough on a poorly-identified/ridge-y model,
which is exactly the decision gate's "adopt only if it reduces exact
correction work without degrading ... reproducibility" condition failing to
hold uniformly.

This is why `eta_predictor` ships **opt-in and default `Off`**: the evidence
supports offering it as a policy choice (e.g. for short/early-stage fits, or
well-identified models where the linear Taylor prediction stays valid across
the whole trajectory), not switching every `mantra fit` call onto it. Closing
this issue's decision gate in favor of a default-on recommendation needs the
follow-up work below.

## Consequences / follow-ups (not resolved by this spike)

- **File**: "Characterize when the IFT predictor-corrector helps vs. hurts" —
  run the full `calibration_ladder` Monte Carlo study (not one replicate)
  across Tiers 0-2 (well-identified, closed-form-adjacent) and Tier 6
  (ridge-y `generic_ode`) with `eta_predictor` on vs. off, at the real
  250-iteration/`1e-9`-tolerance budget, to see whether the 30-iteration win
  and 250-iteration regression measured here are a general early-vs-late
  pattern or specific to Tier 6's identifiability ridge (#113/#133).
- **File**: "Wire issue #138's predictor into `rtr.rs`/`rbfgs.rs`" — this
  spike scoped the initial wiring to `run_descent`'s optimizer family and
  `bfgs.rs`/`lbfgs.rs`; `EtaPredictorMode` is explicitly rejected for
  `Rtr`/`Rbfgs` today (`validate_eta_predictor_policy`,
  `crates/mantra-fit/src/lib.rs`) rather than silently ignored.
- Not attempted: continuation from one rejected line-search candidate into
  another (explicitly out of scope per the issue text); a partial-sensitivity
  path for `LaplaceGradientBackend::ImplicitAdjoint` (would need its own cost
  justification, since forming the full sensitivity there defeats the
  adjoint backend's own reason to exist).
