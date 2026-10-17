# `generic_ode` stepper default and the accuracy gap (issue #251)

Issue #251 found that on the FeRx Michaelis-Menten model the default `bdf` stepper was far less accurate than
`tsit45`: at the reported conditional mode `bdf`'s worst Q error is 3.3e-05 against `tsit45`'s 6.2e-07 (53x) and the true score
there is 7.1e-03 against 9.9e-05 (72x; the mode table below). Its first half, a tolerance
knob, landed with issue #253. This directory answers the second half: **why is `bdf` that much worse, and what should
the default be?** Everything below is scored against an independent oracle (SciPy DOP853 at rtol 1e-12, atol 1e-14, which
shares no code with MANTRA), and accuracy is judged first; wall time only breaks ties and bounds the damage on stiff models.

## Result

1. **The confounder is `bdf`'s error per `rtol`, not an absolute-tolerance floor.** At `rtol` 1e-8, `bdf`'s global
   error is 21x to 29x `tsit45`'s on `mm_oral_ode` (over the four scored quantities) and 1.0x to 116x on
   `warfarin_ode_laplace` (the first table), so `bdf` at `rtol` 1e-10 lands where `tsit45` does at 1e-8: Q error at the mode 7.2e-07 against 6.2e-07
   (the mode table). Shrinking `atol` from 1e-10 to 1e-14 changes no column of the conditional-mode error by more than 1.5x (it only matters for predictions below `atol`, which carry no
   weight in the mode).
2. **All of the conditional mode's solver error enters through the second-order solve.** Swapping *only* `second_order` to `tsit45`
   reproduces every `tsit45`-default number in the mode table to the last digit; swapping value-only, first order or higher order alone reproduces
   every `bdf`-default number (the script asserts both). In the fits, the shipped default (`auto` at second order) moves the fitted parameters from a
   3.5e-04 relative deviation from the reference to 1.5e-06 on `mm_oral_ode`
   (3.2e-07 to 6.5e-08 on `warfarin_ode_laplace`) at wall times of
   80 s and 79 s (the fit table).
3. **The shipped default is now `second_order = auto`**: `GenericOdeSolverMethod::Auto` runs `tsit45` and falls back to `bdf`
   when `tsit45` fails with a typed stiffness symptom (`StepBudgetExceeded` or `MinimumStepSizeReached`). Everything else stays `bdf`.
   `tsit45` is not safe as an unconditional default: on a TMDD binding-rate ladder it exceeds its step budget from kon = 1000 at value-only and
   second order, and at first order it succeeds but crawls (2.4 s against 48 ms). `auto` recovers (the stiffness table); its
   second-order wall time over `bdf`'s is 0.4x at kon = 0.03, 0.5x at kon = 1, 0.8x at kon = 10, 2.0x at kon = 100, 3.6x at kon = 1000, 3.0x at kon = 10000.
4. **The population gradient still differs from FeRx with the shipped default**, and this is by decision; the size of the difference and which orders it needs are
   the FeRx study's, in [`validation/ferx/README.md`](../ferx/README.md) and the known finding `mantra-default-higher-order-bdf-population-gradient`
   in `validation/ferx/known_findings.json`. Making `higher_order` `auto` too (`auto_second_and_higher`, the fit table) costs 1.60x the default's fit wall time on
   `mm_oral_ode` and 1.67x on `warfarin_ode_laplace` and leaves the maximum relative parameter deviation at 1.5e-06
   (1.5e-06 for the default) and 1.0e-07 (6.5e-08), so it
   was not made the default; `--generic-ode-solver-higher-order auto` selects it.

## Raw-solve accuracy against the oracle (non-stiff cases)

Worst relative error over subjects, one stepper applied at every order. Value-only is scored on the prediction, first order on the gradient,
second and higher order on the Hessian (the higher-order solve's Hessian block); the oracle's gradient is by complex step and its Hessian by a
4th-order difference of that gradient. Predictions that have decayed far below `atol` are excluded from scoring only in the engine unit test; here
they are included, which is why the late-time `atol` floor shows up at value-only.

![accuracy vs rtol](accuracy_vs_rtol.png)

| case | order | scored quantity | bdf err @1e-8 | tsit45 err @1e-8 | bdf err @1e-10 | bdf ms @1e-8 | tsit45 ms @1e-8 | bdf ms @1e-10 |
|---|---|---|---|---|---|---|---|---|
| `mm_oral_ode` | value_only | prediction | 1.3e-05 | 6.1e-07 | 3.6e-07 | 0.3 ms | 0.4 ms | 0.5 ms |
| `mm_oral_ode` | first_order | gradient | 1.5e-05 | 5.9e-07 | 3.8e-07 | 5.9 ms | 12.9 ms | 11.5 ms |
| `mm_oral_ode` | second_order | hessian | 3.9e-05 | 1.3e-06 | 1.0e-06 | 6.7 ms | 3.4 ms | 12.9 ms |
| `mm_oral_ode` | higher_order | hessian | 4.7e-06 | 2.0e-07 | 2.4e-07 | 223.2 ms | 409.0 ms | 440.0 ms |
| `warfarin_ode_laplace` | value_only | prediction | 1.5e-07 | 1.3e-09 | 6.8e-09 | 0.2 ms | 0.4 ms | 0.4 ms |
| `warfarin_ode_laplace` | first_order | gradient | 4.3e-08 | 4.1e-10 | 1.3e-09 | 4.5 ms | 11.1 ms | 9.1 ms |
| `warfarin_ode_laplace` | second_order | hessian | 1.4e-07 | 7.3e-08 | 7.3e-08 | 5.5 ms | 3.2 ms | 9.7 ms |
| `warfarin_ode_laplace` | higher_order | hessian | 7.3e-08 | 7.3e-08 | 7.3e-08 | 196.9 ms | 345.3 ms | 349.5 ms |

Reproduce: `just generic-ode-stepper-grid` (`reports/stepper_grid.json`).

## Where the conditional mode lands (`mm_oral_ode`, 21 subjects, 2 points)

For each policy MANTRA finds every subject's conditional mode; the oracle finds the true mode by Newton on its own score and Hessian. "True score" is the
oracle's score at MANTRA's reported mode, which is what a "converged" mode with a wrong stationary point looks like.

![mode accuracy](mode_accuracy.png)

| arm | policy (method:rtol:atol[:order=method]) | converged | mode distance | true score at mode | Q error at mode | log-det error |
|---|---|---|---|---|---|---|
| `shipped_default` | `default:1e-8:1e-10` | 40/40 | 5.6e-09 | 9.9e-05 | 6.2e-07 | 2.8e-06 |
| `bdf_default` | `bdf:1e-8:1e-10` | 40/40 | 1.2e-07 | 7.1e-03 | 3.3e-05 | 3.9e-06 |
| `bdf_atol_1e-14` | `bdf:1e-8:1e-14` | 40/40 | 1.2e-07 | 4.7e-03 | 3.2e-05 | 3.1e-06 |
| `bdf_rtol_1e-10` | `bdf:1e-10:1e-12` | 40/40 | 5.2e-09 | 1.0e-04 | 7.2e-07 | 2.8e-06 |
| `bdf_rtol_1e-10_atol_1e-14` | `bdf:1e-10:1e-14` | 40/40 | 5.0e-09 | 1.2e-04 | 6.9e-07 | 2.8e-06 |
| `tsit45_default` | `tsit45:1e-8:1e-10` | 40/40 | 5.6e-09 | 9.9e-05 | 6.2e-07 | 2.8e-06 |
| `tsit45_atol_1e-14` | `tsit45:1e-8:1e-14` | 40/40 | 5.7e-09 | 5.3e-05 | 4.8e-07 | 2.8e-06 |
| `bdf+tsit45_value` | `bdf:1e-8:1e-10:value_only=tsit45` | 40/40 | 1.2e-07 | 7.1e-03 | 3.3e-05 | 3.9e-06 |
| `bdf+tsit45_first` | `bdf:1e-8:1e-10:first_order=tsit45` | 40/40 | 1.2e-07 | 7.1e-03 | 3.3e-05 | 3.9e-06 |
| `bdf+tsit45_second` | `bdf:1e-8:1e-10:second_order=tsit45` | 40/40 | 5.6e-09 | 9.9e-05 | 6.2e-07 | 2.8e-06 |
| `bdf+tsit45_higher` | `bdf:1e-8:1e-10:higher_order=tsit45` | 40/40 | 1.2e-07 | 7.1e-03 | 3.3e-05 | 3.9e-06 |
| `bdf+tsit45_value_second` | `bdf:1e-8:1e-10:value_only=tsit45:second_order=tsit45` | 40/40 | 5.6e-09 | 9.9e-05 | 6.2e-07 | 2.8e-06 |

The log-determinant column is the oracle's own finite-difference Hessian floor (identical across every arm that resolves the mode), not solver error.
Reproduce: `just generic-ode-mode-accuracy`.

## Stiffness (TMDD ladder, rtol 1e-8)

Full target-mediated drug disposition (free drug, free target, complex; amounts, with IIV on elimination and target synthesis); `kon` is the stiffness knob.
Rungs up to kon = 100 are scored against the SciPy oracle; 1000 and 10000 are cost-only (no oracle at that stiffness, scored against `bdf` at rtol 1e-12 where it
completes). A failure is a result, not a harness error.

![stiffness ladder](stiffness_ladder.png)

| kon | value bdf | value tsit45 | value auto | second bdf | second tsit45 | second auto |
|---|---|---|---|---|---|---|
| 0.03 | 0.2 ms | 0.2 ms | 0.2 ms | 8.1 ms | 2.7 ms | 3.0 ms |
| 1 | 0.4 ms | 0.7 ms | 0.7 ms | 20.3 ms | 10.0 ms | 9.3 ms |
| 10 | 0.7 ms | 2.0 ms | 2.0 ms | 32.0 ms | 26.7 ms | 26.6 ms |
| 100 | 0.9 ms | 7.0 ms | 7.0 ms | 46.1 ms | 95.4 ms | 94.6 ms |
| 1000 | 1.0 ms | FAIL: StepBudgetExceeded | 14.5 ms | 59.1 ms | FAIL: StepBudgetExceeded | 212.1 ms |
| 10000 | 1.2 ms | FAIL: StepBudgetExceeded | 14.3 ms | 71.6 ms | FAIL: StepBudgetExceeded | 213.7 ms |

`esdirk34` is 4.5x to 14x slower than `bdf` at value-only, first and second order wherever both complete, and stops at higher order from kon = 10; `rodas4` times out (240 s cap) on every case, including the non-stiff ones
(`reports/stepper_grid.json`). Neither is a candidate default. The grid reports `esdirk34`'s stop as `NonlinearSolverDiverged`; it was diffsol's limit of 50 Newton
retries over a whole solve, lifted since (issue #270), and the grid has not been re-run with it lifted.

## Whole fits

`mantra fit` (one thread, default `rtr`), reference = `tsit45` at every order and rtol 1e-10 (the `bdf` optimum is itself solver-error-shifted, so it cannot be the
yardstick). `default` is the shipped policy (`auto` at second order); `bdf_everywhere` is the previous default.

![fit cost](fit_cost.png)

| case | policy | converged | wall (s) | iterations | max rel. parameter deviation | abs objective difference |
|---|---|---|---|---|---|---|
| `mm_oral_ode` | `default` | yes | 79 | 21 | 1.5e-06 | 3.0e-07 |
| `mm_oral_ode` | `bdf_everywhere` | yes | 80 | 21 | 3.5e-04 | 9.5e-06 |
| `mm_oral_ode` | `bdf_rtol_1e-10` | yes | 153 | 21 | 1.0e-05 | 2.9e-07 |
| `mm_oral_ode` | `auto_second_and_higher` | yes | 127 | 21 | 1.5e-06 | 3.0e-07 |
| `mm_oral_ode` | `tsit45_all_orders` | yes | 136 | 21 | 1.5e-06 | 3.0e-07 |
| `mm_oral_ode` | `tsit45_all_orders_rtol_1e-10` | yes | 316 | 21 | 0.0e+00 | 0.0e+00 |
| `warfarin_ode_laplace` | `default` | yes | 61 | 28 | 6.5e-08 | 2.6e-08 |
| `warfarin_ode_laplace` | `bdf_everywhere` | yes | 62 | 28 | 3.2e-07 | 1.3e-06 |
| `warfarin_ode_laplace` | `bdf_rtol_1e-10` | yes | 108 | 28 | 2.1e-08 | 4.4e-08 |
| `warfarin_ode_laplace` | `auto_second_and_higher` | yes | 102 | 28 | 1.0e-07 | 2.6e-08 |
| `warfarin_ode_laplace` | `tsit45_all_orders` | yes | 107 | 28 | 6.5e-08 | 2.6e-08 |
| `warfarin_ode_laplace` | `tsit45_all_orders_rtol_1e-10` | yes | 248 | 28 | 0.0e+00 | 0.0e+00 |

Tightening `bdf`'s rtol (`bdf_rtol_1e-10`) costs 1.9x (`mm_oral_ode`) and 1.8x (`warfarin_ode_laplace`) the wall time of the shipped default and is mixed on accuracy
(7.1x the default's parameter deviation on `mm_oral_ode`, 0.32x on warfarin); `tsit45` at every order (`tsit45_all_orders`) costs
1.7x and 1.8x the shipped default's wall time for the same deviation at the optimum.
Reproduce: `just generic-ode-stepper-fit-cost` (the arms' fit wall times sum to 26 minutes).

## What is not covered

- A nonlinear stiff model with an independent oracle beyond the TMDD ladder's kon = 100, and models with more than three states.
- First-order `auto`: it is accepted (and tested to fall back) but crawls on stiff models rather than failing, so it is not a default. The checkpointed adjoint
  still requires `bdf` at first order and is unaffected by the new default.
- `auto` inside window-integral and output-integral solves is rejected explicitly (those paths accumulate into a caller-owned integral and cannot retry).

## Evidence in the test suite

`ode.rs`: `auto_runs_tsit45_first_and_falls_back_to_bdf_only_on_stiffness_symptoms` (fallback only on the two typed symptoms, other failures propagate),
`default_second_order_policy_is_more_accurate_than_bdf_against_the_lambert_w_oracle` (second-order prediction, gradient and Hessian against the closed-form
Lambert-W solution; fails if `auto` is not actually `tsit45`), `auto_second_order_falls_back_to_bdf_bitwise_on_a_stiff_system` (explicit `tsit45` hits
`StepBudgetExceeded` and `auto` equals `bdf` bit for bit). `mantra-model`: `generic_ode_solver_policy_defaults_to_auto_at_second_order_only`. `mantra-cli`:
`omitted_generic_ode_solver_flags_keep_the_per_order_default`. The FeRx cross-validation gates the shipped default through `mm_oral_ode_default_solver`.

## History

- 2026-10-02 (`e31d099e`, #251): a temporary patch tested whether the dense-output interpolation causes `bdf`'s error: on `mm_oral_ode`, a final
  observation reached by a direct step to the stop time had the same error as one reached by interpolation, so it does not; no report, and the
  patch is not in the tree.
- 2026-10-03 (`e31d099e`, #251): the change of `second_order` to `auto`. Every analytical, matrix-exponential and mammillary fixture was
  checked byte-identical against a binary from the commit before it with `validation/scripts/noise_floor_analytical_invariance.py` (the `generic_ode`
  controls differing, as they must for the comparison to detect anything), and the bitwise occasion/IOV golden
  (`crates/mantra-engine/tests/golden/occasion_dose_paths.json`) changed only in its second-order `generic_ode_bolus` entries; those runs wrote no report
  and are not repeated here. The full `just validation` and `just ferx-optimizer-benchmark` were scheduled after #254.
