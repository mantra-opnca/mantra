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

## Implementation

- `crates/mantra-information/src/population_conditional_nll_closure.rs`:
  `SubjectLaplaceImplicitFunctionTheoremClosure` carries
  `eta_theta_sensitivity`, and
  `population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`
  aggregates it into a `SubjectSensitivityMap` alongside the existing
  gradient/Hessian — reusing the same per-subject closure evaluations, not a
  second solve.
- `crates/mantra-engine/src/lib.rs`: `SubjectModeCache` has
  `record_predictor_state`/`predicted_seed_for`. The latter returns `None`
  (never a panic, never a clamped value) when no predictor state has been
  recorded yet, the coordinate dimension doesn't match, or any predicted
  coordinate is non-finite — callers fall back to the plain accepted-`eta_hat`
  seed in every such case. `crates/mantra-engine/src/telemetry.rs` has
  `predictor_seed_attempts`/`predictor_seed_used`/`predictor_seed_fallback_*`
  counters, recorded like the rest of that module (by a `telemetry::Recorder`
  since issue #174).
- `crates/mantra-model/src/lib.rs`: `RuntimePolicy.eta_predictor: EtaPredictorMode`
  (`Off` default, `AcceptedStep`, `AcceptedStepAndLineSearch`). Rejected
  explicitly (`MantraError::Validation`, not a silent no-op) when combined
  with `LaplaceGradientBackend::ImplicitAdjoint` (which deliberately never
  forms `D eta_hat / D theta` — that is the entire point of the adjoint
  trick). That is the only restriction: `validate_eta_predictor_policy`
  rejects no `OptimizerKind`.
- `crates/mantra-fit/src/lib.rs` (`run_descent`, shared by `NaturalGradient`/
  `Fisher`/`Euclidean`) and `crates/mantra-fit/src/bfgs.rs` (`Bfgs`/`Lbfgs`)
  wire both evaluation scopes. `AcceptedStep` predicts only each outer
  iteration's first (undamped) line-search trial from the last accepted
  point's sensitivity; `AcceptedStepAndLineSearch` predicts every serial
  backtracked trial from that same accepted base — never from a rejected
  trial, preserving the thread-count-determinism invariant issue #118
  established.
- `crates/mantra-fit/src/rtr.rs` and `crates/mantra-fit/src/rbfgs.rs` wire the
  same two scopes (issue #142). R-BFGS has a genuine backtracking line search,
  so it gets the identical `AcceptedStep`/`AcceptedStepAndLineSearch`
  distinction as `bfgs.rs`. RTR proposes exactly one trust-region candidate
  per outer iteration (no serial backtracking), so the two modes are
  behaviorally identical for RTR — both predict that single candidate from
  the last accepted base.
- An easy-to-miss ordering hazard: `mantra-fit`'s `JointCoordinates::to_vec()`
  is `[fixed; omega; residual]` order, but the IFT closure's `theta`
  (`eta_theta_sensitivity`'s columns) is `[fixed_log; residual_log;
  omega_log_cholesky]` order. `JointCoordinates::to_theta_order_vec()`
  performs the reordering; `to_theta_order_vec_reorders_omega_and_residual_relative_to_to_vec`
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
  `rtr_predictor_corrector_matches_baseline_fit`,
  `rbfgs_predictor_corrector_line_search_continuation_matches_baseline_fit`
  and `rbfgs_predictor_corrector_accepted_step_only_matches_baseline_fit`
  extend the same `< 1e-6` agreement test to `Rtr` and `Rbfgs`.
  `eta_predictor_with_implicit_adjoint_backend_is_an_explicit_error` covers
  the remaining explicit-error safeguard. These run in `just check`.

## Monte Carlo sweep under `Rtr` (issue #141)

`validation/scripts/summarize_eta_predictor_sweep.py` compares three full
`calibration_ladder` runs (`--eta-predictor
off|accepted-step|accepted-step-and-line-search`, same seed `20260910`,
smoke-scale replicate counts but the *same real* `max_iterations: 250,
objective_tolerance: 1e-9` budget every mode uses; smoke vs. full only
changes replicate count/CI width, not this budget). Every tier's population
optimizer there is `Rtr`, the ladder's own. The table is rendered from that
script's summary, `validation/calibration_ladder/reports/eta_predictor_sweep_summary_smoke.json`;
the runs it reads are that directory's `calibration_ladder_smoke.json`
(`Off`), `calibration_ladder_smoke_accepted_step.json` and
`calibration_ladder_smoke_accepted_step_and_line_search.json`.

<!-- sweep:start -->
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
<!-- sweep:end -->

(Tiers 1/2 use analytical one-compartment kernels — zero BDF steps
regardless of predictor policy; only Tiers 0/6 route through `generic_ode`'s
BDF stepper. Where the two predictor modes land on identical numbers they
share a row, the RTR design note above in practice: RTR's single
trust-region candidate per iteration makes the two modes the same policy.)

<!-- sweep-findings:start -->
- Mean conditional-mode iterations fall by 3.7-9.5% in every tier and predictor mode.
- Total BDF steps, on the tiers that use any, fall by 4.4-9.0%.
- Mean wall time on the BDF-bound tiers falls by (`AcceptedStep`, `AcceptedStepAndLineSearch`) Tier 0: 0.6%, 2.1%; Tier 6: 16.3%, 16.5%.
- Replicates left unconverged, all tiers and policies: 0.
- Largest difference in the converged replicates' mean objective between `Off` and a predictor mode: 6.6e-07.
- `AcceptedStep` and `AcceptedStepAndLineSearch` agree on every field but wall time in every tier.
<!-- sweep-findings:end -->

The predictor changes the path, not the destination, at Monte Carlo scale,
not just in the unit-test fixtures above. Under `Rtr`:

1. **The single-replicate `NaturalGradient` reversal below does not
   reproduce.** At the real 250-iteration/`1e-9` budget the predictor
   reduces mean eta iterations on every tier and BDF steps where any are
   used, and every replicate converges. The likely explanation, consistent
   with issue #133's own diagnosis: the `NaturalGradient` regression came
   from a *never-converging* long trajectory on Tier 6's ridge, where the
   predictor kept proposing Taylor-corrected seeds along a path that was
   itself not converging, each needing its own correction — not an
   early-vs-late-iteration property of the predictor itself. `Rtr` reaches
   the optimum instead.
2. **Well-identified Tiers 0-2 show no regression at the real budget** —
   fewer eta iterations everywhere; wall-time differences on Tiers 1/2 are
   within noise, since neither tier's cost is BDF-bound to begin with.

This is smoke-scale evidence restricted to `Rtr` — it does not re-measure
`NaturalGradient`/`Fisher`/`Euclidean`/`Bfgs`/`Lbfgs` at Monte Carlo scale,
so the `NaturalGradient` finding below stands for that optimizer family. The
full-scale study (`just calibration-ladder`, sweeping `--eta-predictor`)
remains available on demand for tighter coverage CIs.

## Single-replicate `NaturalGradient` cost (issue #138)

`crates/mantra-fit/examples/eta_predictor_spike.rs` reproduces
`calibration_ladder.rs`'s Tier 6 harness for one seeded simulated replicate
(`generic_ode` Michaelis-Menten, 8 subjects, the fixture #112/#118 were
originally measured against — `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse*`),
fitting with `fit_natural_gradient` and `eta_predictor` off vs.
`AcceptedStep` vs. `AcceptedStepAndLineSearch`, with telemetry recorded.
`FitConfig.initial_step = 0.1` throughout (Tier 6's documented requirement,
`validation/calibration_ladder/README.md`). The example fits at two iteration
budgets, 30 (the fit's default objective tolerance) and 250 (`1e-9`, the ladder's
own), and writes `reports/eta_predictor_spike.json`, stamped with the revision it
ran at; the table and the two readings below are rendered from it.

<!-- single-table:start -->
| max iterations | eta_predictor | objective | converged | outer it. | mean eta it. | BDF steps | predictor seeds used | wall (ms) |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 30 | `Off` | 24.7073 | no | 30 | 2.08 | 457,482 | 0 | 229 |
| 30 | `AcceptedStep` | 24.7073 | no | 30 | 1.75 | 399,513 | 232 | 214 |
| 30 | `AcceptedStepAndLineSearch` | 24.7073 | no | 30 | 1.75 | 399,513 | 232 | 211 |
| 250 | `Off` | 10.8673 | no | 250 | 1.69 | 3,730,360 | 0 | 2,039 |
| 250 | `AcceptedStep` | 10.8673 | no | 250 | 1.38 | 2,816,837 | 1,992 | 1,918 |
| 250 | `AcceptedStepAndLineSearch` | 10.8673 | no | 250 | 1.38 | 2,816,837 | 1,992 | 1,902 |
<!-- single-table:end -->

<!-- single-30:start -->
- At a 30-iteration budget (the regime #117/#118 measured in) the predictor cut mean conditional-mode iterations by about 16%, cut BDF steps by about 13% and cut wall time by about 7% (`AcceptedStep`) and wall time by about 8% (`AcceptedStepAndLineSearch`), with the same objective to the printed precision under all three policies and no fit converged. `AcceptedStep` and `AcceptedStepAndLineSearch` were indistinguishable.
<!-- single-30:end -->
<!-- single-250:start -->
- At the 250-iteration budget (`calibration_ladder.rs`'s real study budget, within which `NaturalGradient` does not converge on Tier 6, issue #133) the predictor cut mean eta iterations by about 18%, cut total BDF steps by about 24% and cut wall time by about 6% (`AcceptedStep`) and wall time by about 7% (`AcceptedStepAndLineSearch`). The objective still agreed across the three policies to the printed precision.
<!-- single-250:end -->

The objective agrees across the three policies at each budget, so a difference in cost
is not a different stationary point. The fit does not converge at either budget
(`validation/calibration_ladder/README.md` on Tier 6's identifiability ridge).

## Decision

**Conditionally useful; `Off` remains the crate-wide default, but `Rtr`
fits have Monte Carlo evidence to opt in.** The predictor reduces
conditional-mode iterations and BDF solve cost in the early-iteration regime
the original #112/#117/#118 cost problem was measured in, with no observed
effect on the converged objective or mode selection on any fixture tested.
The `NaturalGradient` single-replicate fit on Tier 6 does not converge at either
budget, so its cost is read at a fixed number of iterations (#133); the
`Rtr`-based sweep found a consistent win across every tier at the 250-iteration
budget with an optimizer that converges.

`eta_predictor` ships **opt-in and default `Off`** crate-wide, because the
decision gate asks for uniformity *across the optimizers it is wired for*,
and `NaturalGradient`/`Fisher`/`Euclidean`/`Bfgs`/`Lbfgs` have not been
measured at Monte Carlo scale (only the single-replicate `NaturalGradient`
evidence above). For `Rtr`
(and, by the same single-trust-region-candidate argument, `Rbfgs` once
similarly Monte-Carlo-validated) the predictor is **recommended for
adoption**, not merely for short/early-stage fits — `calibration_ladder.rs`
itself is the reference case, and turning `eta_predictor` on for its own
`Rtr`-based tiers is a separate follow-up decision from this crate-wide
default.

## Consequences / follow-ups

- **#141 "Characterize when the IFT predictor-corrector helps vs. hurts"** —
  addressed above at smoke scale for `Rtr`. Left open: the same Monte Carlo
  sweep for `NaturalGradient`/`Fisher`/`Euclidean`/`Bfgs`/`Lbfgs`
  (`calibration_ladder.rs` only exercises `Rtr` today, per
  `TierSpec::optimizer`), and the full replicate scale if tighter CIs are
  ever needed.
- **#142 "Wire issue #138's predictor into `rtr.rs`/`rbfgs.rs`"** — done; see
  the Implementation section.
- Not attempted: continuation from one rejected line-search candidate into
  another (explicitly out of scope per the issue text); a partial-sensitivity
  path for `LaplaceGradientBackend::ImplicitAdjoint` (would need its own cost
  justification, since forming the full sensitivity there defeats the
  adjoint backend's own reason to exist).

## Reproducing

```sh
just ift-predictor-spike    # cargo run --release -p mantra-fit --example eta_predictor_spike
python3 validation/scripts/render_ift_predictor_spike.py .
```

The example runs both budgets in one invocation and writes the single-replicate report. The sweep is
three `calibration_ladder` runs (`--eta-predictor
off|accepted-step|accepted-step-and-line-search`, seed `20260910`) followed by
`python3 validation/scripts/summarize_eta_predictor_sweep.py . --mode smoke`;
`just ift-predictor-spike` does not run it.

## History

- 2026-10-17 (issue #174): at the 250-iteration budget the single-replicate `NaturalGradient` fit under
  the predictor used more BDF steps and more wall time than `Off` (the regression this page cited for
  keeping `Off` the crate default; measured at bfdc688f, figures not kept); rerun at the current tree it
  uses fewer of both (the block above). The default stays `Off` for the reason in the decision, the
  optimizers not measured at Monte Carlo scale; the regression is no longer part of the evidence.
- bfdc688f (2026-09-10): the single-replicate `NaturalGradient` tables (30-
  and 250-iteration budgets, objective, eta iterations, BDF steps, predictor
  uses and wall time per policy), pasted from the example's stdout; replaced
  by the table rendered from the example's report; see git history at
  3640be2e for the pasted tables.
