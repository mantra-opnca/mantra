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
  counters, recorded like the rest of that module (by a `telemetry::Recorder`
  since issue #174).
- `crates/mantra-model/src/lib.rs`: new `RuntimePolicy.eta_predictor: EtaPredictorMode`
  (`Off` default, `AcceptedStep`, `AcceptedStepAndLineSearch`). Rejected
  explicitly (`MantraError::Validation`, not a silent no-op) when combined
  with `LaplaceGradientBackend::ImplicitAdjoint` (which deliberately never
  forms `D eta_hat / D theta` — that is the entire point of the adjoint
  trick). Issue #142 wired the remaining two optimizers this spike
  originally left rejected (`Rtr`/`Rbfgs` — see below), so this is now the
  only restriction left.
- `crates/mantra-fit/src/lib.rs` (`run_descent`, shared by `NaturalGradient`/
  `Fisher`/`Euclidean`) and `crates/mantra-fit/src/bfgs.rs` (`Bfgs`/`Lbfgs`):
  wired both evaluation scopes. `AcceptedStep` predicts only each outer
  iteration's first (undamped) line-search trial from the last accepted
  point's sensitivity; `AcceptedStepAndLineSearch` predicts every serial
  backtracked trial from that same accepted base — never from a rejected
  trial, preserving the thread-count-determinism invariant issue #118
  established.
- **Issue #142 update**: `crates/mantra-fit/src/rtr.rs` and
  `crates/mantra-fit/src/rbfgs.rs` now wire the same two scopes. R-BFGS has a
  genuine backtracking line search, so it gets the identical
  `AcceptedStep`/`AcceptedStepAndLineSearch` distinction as `bfgs.rs`. RTR
  proposes exactly one trust-region candidate per outer iteration (no serial
  backtracking), so the two modes are behaviorally identical for RTR — both
  predict that single candidate from the last accepted base; there is no
  separate "line-search continuation" scope for a trust-region method to
  exercise differently. `validate_eta_predictor_policy` no longer rejects
  any `OptimizerKind`. `rtr_predictor_corrector_matches_baseline_fit`,
  `rbfgs_predictor_corrector_line_search_continuation_matches_baseline_fit`,
  and `rbfgs_predictor_corrector_accepted_step_only_matches_baseline_fit`
  (`crates/mantra-fit/src/lib.rs`) extend the existing `< 1e-6`
  predictor-on-vs-off convergence-agreement tests to both optimizers.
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
  `eta_predictor_with_implicit_adjoint_backend_is_an_explicit_error` covers
  the remaining explicit-error safeguard (the `Rtr`/`Rbfgs`-rejection test
  this section used to cite was replaced by the `rtr_predictor_corrector_*`/
  `rbfgs_predictor_corrector_*` convergence-agreement tests once issue #142
  wired those optimizers — see below). All pass; `just check` (fmt/clippy/
  full workspace test suite) and `just schemas-check` are clean with this
  change.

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

## Broader evaluation: full calibration-ladder Monte Carlo sweep (issue #141)

The 250-iteration regression above was measured with `fit_natural_gradient`
(`NaturalGradient`) — the optimizer `eta_predictor_spike.rs` uses, and the
*only* optimizer #138's original wiring supported. Both budget rows above
show `converged: false`: per issue #133, `NaturalGradient` never actually
reaches Tier 6's optimum within 250 iterations on its stiff `generic_ode`
Michaelis-Menten surface at all, predictor on or off. That is a materially
different regime from `calibration_ladder.rs` itself, which (per issue
#152/#133's own findings) has used `Rtr` as every tier's population optimizer
since before this spike — `Rtr`'s exact implicit-function-theorem Hessian
reaches Tier 6's optimum where `NaturalGradient` does not.

Issue #142 wired `eta_predictor` into `Rtr`/`Rbfgs` specifically so this
question could be re-measured against the optimizer the ladder — and by
extension #141's decision gate — actually cares about, at Monte Carlo scale
instead of one replicate. `validation/scripts/summarize_eta_predictor_sweep.py`
compares three full `calibration_ladder` runs (`--eta-predictor
off|accepted-step|accepted-step-and-line-search`, same seed `20260910`,
smoke-scale replicate counts — 20/tier for Tiers 0-2, 5 for Tier 6 — but the
*same real* `max_iterations: 250, objective_tolerance: 1e-9` budget every
mode uses; smoke vs. full only changes replicate count/CI width, not this
budget):

| Tier | policy | n | converged | mean objective | mean eta it. | total BDF steps | fallback rate | mean wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 (`normal_intercept`) | `Off` | 20 | 20 | 281.545 | 1.443 | 24,340,543 | — | 225.4 |
| 0 | `AcceptedStep` / `AcceptedStepAndLineSearch` | 20 | 20 | 281.545 | 1.389 | 23,260,472 | 0.111 | 223.9 / 220.6 |
| 1 (`1cmt_iv_rich`) | `Off` | 20 | 20 | 137.275 | 1.955 | 0 | — | 174.9 |
| 1 | `AcceptedStep` / `AcceptedStepAndLineSearch` | 20 | 20 | 137.275 | 1.770 | 0 | 0.094 | 176.0 / 179.0 |
| 2 (`1cmt_oral_sparse`) | `Off` | 20 | 20 | 61.147 | 1.950 | 0 | — | 221.2 |
| 2 | `AcceptedStep` / `AcceptedStepAndLineSearch` | 20 | 20 | 61.147 | 1.785 | 0 | 0.081 | 222.1 / 222.5 |
| 6 (`mm_oral_sparse`) | `Off` | 5 | 5 | 6.862 | 4.722 | 79,917,869 | — | 6,951.6 |
| 6 | `AcceptedStep` / `AcceptedStepAndLineSearch` | 5 | 5 | 6.862 | 4.409 | 72,714,525 | 0.036 | 5,819.3 / 5,801.9 |

(Tiers 1/2 use analytical one-compartment kernels — zero BDF steps
regardless of predictor policy; only Tiers 0/6 route through `generic_ode`'s
BDF stepper.) `AcceptedStep` and `AcceptedStepAndLineSearch` land on
identical numbers in every tier here, confirming the RTR-specific design
note above in practice: every tier uses `Rtr`, and RTR's single
trust-region candidate per iteration makes the two modes the same policy.
Objective agreement between `Off` and either predictor mode is exact to
6 decimal places on every tier including Tier 6 — the predictor changes
*only* the path, never the destination, at Monte Carlo scale, not just in
the two hand-picked unit-test fixtures above.

**Both #141 questions have clean answers under `Rtr`, the ladder's actual
production optimizer:**

1. **The 30-vs-250-iteration reversal does not generalize — it does not even
   reproduce under `Rtr`.** At the real 250-iteration/`1e-9` budget, every
   tier (including Tier 6) shows the predictor reducing mean eta iterations
   (3.8-9.5%), reducing total BDF steps where any are used (4.4-9.0%), and
   reducing wall time on the two tiers where cost is `generic_ode`-bound
   (Tier 0: ~2%; Tier 6: ~16.5%) — the opposite of the spike's
   `NaturalGradient`-measured regression, with zero replicates left
   unconverged (5/5, not 0/5, on Tier 6). The most likely explanation,
   consistent with issue #133's own diagnosis: the original regression was
   an artifact of measuring a *never-converging* long `NaturalGradient`
   trajectory on Tier 6's ridge, where the predictor kept proposing
   Taylor-corrected seeds along a path that was itself not converging to
   anything, each needing its own correction — not a fundamental
   early-vs-late-iteration property of the predictor itself. `Rtr` reaches
   the optimum instead, and the predictor helps monotonically along the way.
2. **Well-identified Tiers 0-2 show no regression at the real budget either**
   — small, consistent wins (fewer eta iterations everywhere; wall-time
   differences on Tiers 1/2 are within noise, since neither tier's cost is
   BDF-bound to begin with).

This is smoke-scale evidence (n=20/tier, n=5 for Tier 6) restricted to `Rtr`
— it does not re-measure `NaturalGradient`/`Fisher`/`Euclidean`/`Bfgs`/
`Lbfgs` at Monte Carlo scale, so #138's own `NaturalGradient` finding above
stands unchallenged for that optimizer family; it only shows the reversal
does not carry over to `Rtr`. The full 500/30-replicate study
(`just calibration-ladder`, sweeping `--eta-predictor`) remains available
on demand for tighter coverage CIs if this needs firming up further.

## Decision

**Conditionally useful; `Off` remains the crate-wide default, but `Rtr`
fits now have real Monte Carlo evidence to opt in.** The predictor delivers
a real, measurable reduction in conditional-mode iterations and BDF solve
cost in the early-iteration regime the original #112/#117/#118 cost problem
was measured in, with zero observed effect on the converged objective or
mode selection on every fixture tested. The one place a regression was
observed — `NaturalGradient` at the real 250-iteration budget on Tier 6 — is
now understood to be entangled with that optimizer's own non-convergence on
this fixture (#133), not a property of the predictor generalizing across
tiers or budgets: issue #141's broader `Rtr`-based sweep above found the
opposite (a consistent, uniform win) across every tier at the identical real
budget once paired with an optimizer that actually converges.

`eta_predictor` still ships **opt-in and default `Off`** crate-wide, because
the decision gate asks for uniformity *across the optimizers it is wired
for*, and `NaturalGradient`/`Fisher`/`Euclidean`/`Bfgs`/`Lbfgs` have not
been re-measured at Monte Carlo scale (only the original single-replicate
`NaturalGradient` evidence above, which showed a real regression at the long
budget). But for `Rtr` (and, by the same single-trust-region-candidate
argument, `Rbfgs`'s line-search-driven cost profile once similarly
Monte-Carlo-validated) specifically, the applicability boundary is now
**recommended for adoption**, not merely "short/early-stage fits only" —
`calibration_ladder.rs` itself is the reference case, and could reasonably
turn `eta_predictor` on for its own `Rtr`-based tiers now that this evidence
exists, as a separate follow-up decision from this crate-wide default.

## Consequences / follow-ups

- **#141 "Characterize when the IFT predictor-corrector helps vs. hurts"** —
  addressed above at smoke scale (n=20/tier, n=5 Tier 6) for `Rtr`; the
  30-vs-250-iteration reversal does not generalize to the ladder's actual
  production optimizer. Left open: the same Monte Carlo sweep for
  `NaturalGradient`/`Fisher`/`Euclidean`/`Bfgs`/`Lbfgs` (calibration_ladder.rs
  only exercises `Rtr` today, per `TierSpec::optimizer`), and the full
  500/30-replicate scale if tighter CIs are ever needed.
- **#142 "Wire issue #138's predictor into `rtr.rs`/`rbfgs.rs`"** — done; see
  the Implementation summary's "#142 update" bullet above.
- Not attempted: continuation from one rejected line-search candidate into
  another (explicitly out of scope per the issue text); a partial-sensitivity
  path for `LaplaceGradientBackend::ImplicitAdjoint` (would need its own cost
  justification, since forming the full sensitivity there defeats the
  adjoint backend's own reason to exist).
