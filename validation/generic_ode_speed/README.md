# generic_ode fit cost (issue #253)

Research evidence for "generic_ode fitting is ~40-100x slower than FeRx at matched tolerance". Measure-and-rank
only: no production default changes here. Case: `validation/ferx/cases/warfarin_ode_laplace`, `rtr`, one thread,
from the case starting point (28 iterations to convergence, 1170 subject evaluations).

Regenerate: `just generic-ode-speed-profile` (builds a `profiling` binary, samples one fit with macOS `sample(1)`,
about 2 min) and `just generic-ode-speed-plots`. Both are on-demand and not part of `just validation`. The
tolerance sweep and stepper-policy tables were produced by one-off runs recorded in `reports/`; the sweep used a
throwaway build with `rtol` read from an environment variable, which is not in the tree.

## 0. Largest finding: the conditional-mode line search spends most of its solves at the ODE noise floor

The profile below measures cost per solve. The larger lever is the *number* of solves. `lbfgs`, FeRx's algorithm class,
is as slow as `rtr` here, so the gap is not an `rtr` artifact, and it is dominated by the per-subject conditional
mode search (`damped_newton_eta_search` and `backtracking_line_search` in `mantra-engine/src/lib.rs`).

Tracing every line search in the first 8 `lbfgs` iterations on `warfarin_ode_laplace` (2,183 searches; this trace is in
the patch, not in `reports/`):

| line-search outcome | searches | value-only solves each |
|---|---|---|
| accepted at the full step | 921 | 2 |
| accepted after backtracking | 391 | 3-20 |
| **failed all 20 halvings** | **871** | **21** |

The failing searches are the same point retried: gradient norm 4.5e-4, predicted decrease `g.d` about 1e-11. That is
far below what the objective can resolve, because the ODE is solved at rtol 1e-8 and the objective carries solver noise
of that order, while `eta_tolerance` is an absolute gradient norm of 1e-5. The Armijo test cannot pass, so the search
shrinks the radius by 4x and retries up to about 20 times, 21 whole-subject solves per attempt. About 77% of the
line-search solves (19k of 25k) were in failed searches. 25% of mode searches in the whole fit end unconverged anyway,
which is the `generic_ode` mode-not-converged finding (#250).

### Landed (issue #253, stage 1)

The experiment below is now real code, with no switch. `ode::objective_noise_floor` gives the resolution of the
conditional objective, `10 x rtol x max(1, |obj|)` for a `generic_ode` plan and exactly `0.0` for every other kernel,
from the one `GENERIC_ODE_RTOL` every solve uses. `backtracking_line_search` takes the full Newton step without
evaluating the objective when the predicted decrease is below it (`LineSearchOutcome::noise_step`), and
`damped_newton_eta_search` (`DampedNewton` and `FisherScoring`) stops once such a step no longer at least halves the
gradient norm, reporting `converged` **and** `SubjectEvaluation::stopped_at_noise_floor`, which `fit`'s boundary
diagnostics count separately. `trust_region_eta_search` is untouched (a failed step there costs one solve, not 21).
`validation/scripts/generic_ode_speed_mode_search.py` (`just generic-ode-mode-search BASELINE_BINARY`) runs the landed
build against a release `mantra` built from the commit before the change, one thread, each arm alone, from the case's
starting point. Parameter deviations are against the baseline `lbfgs` fit; `mm_oral_ode` uses the case's `tsit45`
value-only stepper.

![mode search](mode_search.png)

`reports/noise_floor_<case>.json`:

| case | arm | wall (s) | outer iter. | converged | unconverged mode searches | value-only solves | objective | max param. dev. |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | baseline lbfgs | 127 | 41 | yes | 242 / 954 | 115,359 | -43.372738 | 0.0e+00 |
|  | baseline rtr | 97 | 28 | yes | 201 / 1170 | 92,756 | -43.372738 | 9.6e-06 |
|  | lbfgs | 93 | 43 | yes | 4 / 1284 | 4,460 | -43.372738 | 1.7e-05 |
|  | lbfgs+adjoint | 18 | 39 | yes | 4 / 1234 | 4,136 | -43.372738 | 1.1e-05 |
|  | rtr | 65 | 28 | yes | 0 / 1170 | 1,985 | -43.372738 | 3.0e-05 |
| mm_oral_ode | baseline lbfgs | 285 | 40 | no | 659 / 2327 | 298,485 | -59.478824 | 0.0e+00 |
|  | lbfgs | 196 | 51 | no | 7 / 5767 | 15,213 | -59.478824 | 7.5e-05 |
|  | lbfgs+adjoint | 33 | 41 | no | 7 / 2427 | 9,021 | -59.478826 | 3.1e-05 |
|  | rtr | 84 | 21 | yes | 0 / 1780 | 3,797 | -59.478821 | 7.2e-05 |

The solve counts are those of the patched experiment, so the production code does what the experiment did. Same
optimum throughout (objective within 3e-6, parameters within 6e-5 relative). `lbfgs` with the default backend improves
less than the experiment's headline because the second-order solves (about 4,300 on warfarin) now dominate; the
existing `implicit-adjoint` backend is what turns the saved solves into 18 s and 33 s. On `mm_oral_ode` the outer
`lbfgs` still reports `converged=no` before and after, while `rtr` now converges there in 84 s.

Evidence the change must carry, and where it is:

* **Issue #250.** All eight FeRx cells that failed on `mode_converged` (`warfarin_ode_laplace` perturbed subjects 4 and 7,
  `mm_oral_ode` init subject 15 and perturbed subject 4, at both `eta_at` settings) now converge (at the warfarin perturbed point, checked through
  `evaluate-population`, none is flagged `stopped_at_noise_floor`: the noise step carries those modes past the 1e-5
  gradient tolerance; the fixed-point rows do not record the flag). The `mantra-generic-ode-mode-not-converged` known finding is removed (`verify_ferx_report.py` requires that),
  `reports/*.rows.jsonl` and the FeRx report are regenerated (1374 cells, 0 failed, six negative controls trip), and
  other quantities moved by at most 1.7e-7 in mode eta and 1e-8 in the Laplace terms. A unit test,
  `generic_ode_perturbed_point_modes_converge_at_the_noise_floor`, reproduces the warfarin case: the pre-change binary
  leaves subjects 4 and 7 unconverged at gradient norms 1.5e-5 and 1.7e-5.
* **Non-`generic_ode` kernels are bitwise unchanged** (`reports/noise_floor_analytical_invariance.json`,
  `validation/scripts/noise_floor_analytical_invariance.py`): eight analytical, matrix-exponential, mammillary,
  Michaelis-Menten and zero-order fixture pairs, each through `evaluate-population` (full-dimension and
  identifiability-subspace searches) and a 30-iteration `lbfgs` fit, byte-identical to the baseline binary. The two
  `generic_ode` fixtures in the same list are positive controls and do differ in their fits, so the comparison can
  detect a change.
* **Unit tests that fail under the wrong implementation:** a stalled line search spends 21 objective solves without the
  floor and one with it; a floor 1000x too loose swallows a resolvable decrease; the search on an objective with
  solver-sized noise converges and flags the stop, while without the floor it spends over five times the solves
  and ends unconverged.

Not done in stage 1: a looser tolerance (stage 4, issue #251), the default gradient backend (stage 2, below) and the
dual-number storage (stage 3). The patch in `experiments/` and `reports/mode_search_*.json` are the history of the experiment and the
source of the tolerance and allocation tables below, which were measured with it.

### Landed (issue #253, stage 2): the gradient backend is `auto`

With the line search fixed, the existing `implicit-adjoint` gradient backend (third-order jets, state width 112 instead of
310) turns the saved solves into wall time, but only for optimizers that need a gradient and no Hessian. Landed-binary
runs, one thread, each arm alone (`reports/noise_floor_backend_<case>.json`, `reports/noise_floor_auto_<case>.json`):

| case | optimizer | closure (s) | adjoint (s) | closure / adjoint | converged (closure / adjoint) | `auto` picks |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | `rtr` | 67 | 281 | 0.24x | yes / yes | closure |
|  | `rbfgs` | 114 | 28 | 4.06x | yes / yes | adjoint |
|  | `bfgs` | 86 | 27 | 3.14x | yes / yes | adjoint |
|  | `lbfgs` | 95 | 19 | 5.08x | yes / yes | adjoint |
| mm_oral_ode | `rtr` | 84 | 293 | 0.29x | yes / yes | closure |
|  | `rbfgs` | 148 | 40 | 3.67x | yes / yes | adjoint |
|  | `bfgs` | 101 | 40 | 2.54x | no / no | adjoint |
|  | `lbfgs` | 198 | 33 | 5.93x | no / no | adjoint |

`rtr` builds a matrix-free Hessian action from the adjoint backend, which needs 6.6x (warfarin) and 6.8x (`mm_oral_ode`)
as many higher-order solves, so the adjoint is 4.2x and 3.5x *slower* there; the gradient-only optimizers are 2.5x-6x faster
and reach the same optimum (objectives agree to 3e-6). So `RuntimePolicy`'s default is now `LaplaceGradientBackend::Auto`
(`mantra_fit::resolve_gradient_backend`, applied once in `fit_with_optimizer`): `implicit_adjoint` for a `generic_ode` plan
under `bfgs`, `lbfgs` or `rbfgs`, and `full_implicit_closure` for everything else (`rtr`, `natural-gradient`, `fisher`,
`euclidean`, `joint-simultaneous`, `eta_predictor != off`, a `population_mixture` plan, every non-`generic_ode` kernel). An
explicit backend is never overridden, the concrete one is written to `FitResult::laplace_gradient_backend`, and information,
uncertainty and geometry treat `auto` as the closure. With no backend flag, `mantra fit --optimizer lbfgs` now takes 18.6 s
on warfarin and 33.4 s on `mm_oral_ode` (the explicit-adjoint arms' times); `rtr`, still the default optimizer, is unchanged
at 67 s and 85 s. `mm_oral_ode`'s outer `lbfgs` and `bfgs` still report `converged=no` with either backend, so that is the outer
loop, not the backend; `rbfgs` and `rtr` converge there. Whether the default optimizer for `generic_ode` should
change is a separate decision, deliberately not taken here.

Evidence: `auto_gradient_backend_resolves_to_the_adjoint_only_where_it_is_faster` (each optimizer on a `generic_ode` and an
analytical plan, a predictor, explicit choices) and `fit_result_reports_the_resolved_gradient_backend` (end to end); the
non-`generic_ode` invariance check above passes unchanged under `auto` (the report's one new field is removed before
comparing). `just validation` regenerates reports that echo the policy, which now show `"auto"`.

### Landed (issue #253, stage 3): `SecondOrderDual` stores its Hessian flat

`SecondOrderDual::hessian` was a `Vec<Vec<f64>>`, `n + 1` allocations per tape operation in every second-order solve.
It is now `FlatSquare` (`mantra-model/src/flat_square.rs`), one row-major buffer whose `Index<usize>` returns a row slice, so
`hessian[i][j]` is unchanged at the call sites; the packed ODE state copies it as one slice, and the arithmetic builds
flat data directly. Boundary types that expose `Vec<Vec<f64>>` (prediction sensitivities, carriers) convert once with
`to_rows()`. Warfarin, one thread, default policy, same machine as the stage 2 table (`reports/noise_floor_flat_warfarin_ode_laplace.json`):

| arm | before (s) | after (s) | saved | objective and solve counts |
|---|---|---|---|---|
| `lbfgs` | 18.6 | 15.4 | 17% | identical |
| `lbfgs+closure` | 94.5 | 90.3 | 4% | identical |
| `rtr` | 66.6 | 63.7 | 4% | identical |

Every objective and solve count is bit-for-bit identical, so this is a pure storage change. Re-profiling `lbfgs` with the
adjoint (`reports/profile_warfarin_ode_laplace_lbfgs_adjoint_flat.json`, a 14 s window of a 17.9 s fit under the sampler):
allocation falls from 34% to 27% of self time and the second-order solves from 58% to 43% of samples, while the width-112
higher-order solves (52%, jet products and tensor indexing) are now the largest share. That leaves the best arm at 15.4 s
against 13.1 s for the earlier global-allocator throwaway (which also removed the remaining per-operation `gradient`
`Vec`s and the allocations in `HigherOrderDual`'s tensors), and 6x from FeRx's 2.4 s.

### Landed (issue #253, stage 4): the tolerance is a policy field

`RuntimePolicy::generic_ode_solver.tolerances` (`GenericOdeTolerances` with `rtol` and `atol`, issue #251) is the one tolerance pair every
`generic_ode` solve runs at, at every derivative order, passed to the integrator as an argument instead of a constant, and
`ode::objective_noise_floor` derives the mode search's floor from the same `rtol`. The CLI has `--generic-ode-rtol` and
`--generic-ode-atol` (global flags), the FeRx fixed-point harness has `MANTRA_ODE_RTOL`/`MANTRA_ODE_ATOL`. Defaults are `1e-8`
and `1e-10`, so every result is bit-for-bit what it was; a policy file without the field reads as the default. A value outside
`0 < rtol <= 1e-2`, or `atol <= 0`, or a non-finite one, is rejected by name at `fit_with_optimizer` and
`evaluate_population*` before any solve. `conditional_nll_adjoint_gradient`'s checkpointed adjoint (issue #128) keeps its own,
tighter tolerances and ignores the setting.

![tolerance knob](tolerance_knob.png)

Landed build, one thread, `atol = 1e-2 x rtol`, default backend resolution (`lbfgs` runs the adjoint), each row against the same
optimizer at rtol 1e-8 (`reports/noise_floor_rtol_<case>.json`; the earlier sweep did not record parameter deviations):

| case | optimizer | rtol | wall (s) | outer iter. | converged | objective | objective shift (nats) | max param. dev. |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | `lbfgs` | 1e-8 | 15.5 | 39 | yes | -43.372738 | reference | reference |
|  | `lbfgs` | 1e-7 | 10.7 | 36 | yes | -43.372742 | 4.2e-06 | 1.4e-05 |
|  | `lbfgs` | 1e-6 | 8.4 | 37 | no | -43.372725 | 1.3e-05 | 1.3e-04 |
|  | `lbfgs` | 1e-5 | 6.7 | 38 | no | -43.372429 | 3.1e-04 | 8.4e-04 |
|  | `lbfgs` | 1e-4 | 5.1 | 28 | no | -43.369437 | 3.3e-03 | 3.4e-03 |
|  | `rtr` | 1e-8 | 63.7 | 28 | yes | -43.372738 | reference | reference |
|  | `rtr` | 1e-7 | 48.9 | 28 | yes | -43.372744 | 6.2e-06 | 1.2e-06 |
|  | `rtr` | 1e-6 | 38.6 | 41 | yes | -43.372728 | 1.1e-05 | 1.3e-05 |
|  | `rtr` | 1e-5 | 28.1 | 52 | yes | -43.372457 | 2.8e-04 | 3.2e-04 |
|  | `rtr` | 1e-4 | 24.0 | 42 | yes | -43.369781 | 3.0e-03 | 6.4e-03 |
| mm_oral_ode | `lbfgs` | 1e-8 | 28.7 | 41 | no | -59.478826 | reference | reference |
|  | `lbfgs` | 1e-7 | 24.3 | 44 | no | -59.478688 | 1.4e-04 | 1.2e-03 |
|  | `lbfgs` | 1e-6 | 15.4 | 29 | no | -59.452005 | 2.7e-02 | 9.0e-03 |
|  | `lbfgs` | 1e-5 | 7.2 | 11 | no | -51.160462 | 8.3e+00 | 3.6e-02 |
|  | `lbfgs` | 1e-4 | 6.6 | 12 | no | -46.983871 | 1.2e+01 | 2.4e-01 |
|  | `rtr` | 1e-8 | 81.5 | 21 | yes | -59.478821 | reference | reference |
|  | `rtr` | 1e-7 | 68.1 | 46 | yes | -59.478719 | 1.0e-04 | 1.1e-03 |
|  | `rtr` | 1e-6 | 47.8 | 34 | yes | -59.477963 | 8.6e-04 | 2.9e-03 |
|  | `rtr` | 1e-5 | 431.1 | 300 | no | -58.815934 | 6.6e-01 | 8.4e-02 |
|  | `rtr` | 1e-4 | 25.4 | 85 | no | -58.086012 | 1.4e+00 | 1.2e-01 |

**The accuracy cost is case-dependent, so the default stays at 1e-8.** On warfarin the optimum moves smoothly: 4e-6 nats at
1e-7 (1.4x faster `lbfgs`, 1.3x `rtr`), 1e-5 at 1e-6, 3e-4 at 1e-5 and 3e-3 at 1e-4 (3x faster `lbfgs`, 2.7x `rtr`). On `mm_oral_ode`
(a nonlinear model on the explicit `tsit45` stepper) rtol 1e-7 already moves it by 1e-4 nats, rtol 1e-6 by 0.03 (`lbfgs`), and
rtol 1e-5 and 1e-4 land on a wrong optimum (objective -51 and -47 for `lbfgs`, -58.8 and -58.1 for `rtr`, against -59.4788); `rtr` at
1e-5 runs to its 300-iteration limit in 431 s. So a looser tolerance is an explicit, per-model trade that must be checked, not a
free speedup, and no looser default is proposed. rtol 1e-7 is the only looser value that moved the optimum by at most 1e-4 nats on both cases (parameters by up to 1.2e-3 relative on `mm_oral_ode`).

**Why the outer `lbfgs` reports `converged=no` there (open question 5).** It is the same noise floor one level up. `mm_oral_ode`'s
`lbfgs` ends at iteration 40 with `step 0.0` after 25 objective trials that all fail Armijo, at gradient norm 0.034 against a
`gradient_tolerance` of 1e-5, and at an objective within 4.9e-6 of the optimum `rtr` converges to, which is inside the objective's
resolution (10 x 1e-8 x 60 = 6e-6). The ODE objective cannot certify a decrease that small, so the outer line search gives up. The
same happens on warfarin from rtol 1e-6 up, where the floor rises with rtol. Making the outer fit stop at the noise floor, as the inner
mode search now does, would be a semantics decision of its own (when is a fit `converged`?); it is left open and not built.

**Experiment (history)** (`experiments/mode_search_noise_step.patch`, not in the tree): when the predicted decrease is below the
objective's noise (`|g.d| < 10 x 1e-8 x max(1, |obj|)`), take the full Newton step without evaluating the objective,
and stop when the next gradient norm is not at least halved. Gradients come from the sensitivity equations and are
better behaved than the objective at this tolerance. Two simpler variants tell why the step matters: stopping at the
first failed search, or declaring convergence at the stall, left the outer `lbfgs` struggling (44 and 73 iterations,
`converged=False`), because the mode was then less precise than the retries had made it.

![mode search](mode_search.png)

`reports/mode_search_<case>.json`, one thread, each arm run alone from the case starting point:

| case | arm | wall (s) | outer iterations | converged | unconverged mode searches | value-only solves | max parameter dev. vs first arm |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | `lbfgs` (default backend) | 128 | 41 | yes | 242 / 954 | 115,359 | reference |
| | `lbfgs` + noise step | 96 | 43 | yes | 4 / 1284 | 4,460 | 1.7e-5 |
| | `lbfgs`, `implicit-adjoint` (stalls) | 67 | 42 | **no** | 283 / 1504 | 137,853 | 2.2e-6 |
| | `lbfgs`, `implicit-adjoint` + noise step | **18.5** | 39 | yes | 4 / 1234 | 4,136 | 1.1e-5 |
| | `rtr` | 98 | 28 | yes | 201 / 1170 | 92,756 | 9.6e-6 |
| | `rtr` + noise step | 67 | 28 | yes | 0 / 1170 | 1,985 | 3.0e-5 |
| mm_oral_ode | `lbfgs` | 290 | 40 | no | 659 / 2327 | 298,485 | reference |
| | `lbfgs` + noise step | 200 | 51 | no | 7 / 5767 | 15,213 | 7.5e-5 |
| | `lbfgs`, `implicit-adjoint` + noise step | **34** | 41 | no | 7 / 2427 | 9,021 | 3.1e-5 |

Final objectives agree to 3e-7 on warfarin (-43.372738) and 3e-6 on `mm_oral_ode` (-59.47882), and parameters to
7.5e-5 relative or better, so the fits reach the same optimum. The `implicit-adjoint` gradient backend (third-order jets only, width 112 instead of 310) is already
available but looks slower or unconverged by itself, because its extra mode searches hit the same stall; with the
noise step it is the fastest arm. FeRx's `nlopt_lbfgs` takes 2.4 s and 3.6 s on these cases, so the gap on the
`lbfgs` arms goes from 54x and 81x to 8x and 9x. `mm_oral_ode`'s outer `lbfgs` still reports `converged=no`
with or without the change; that is a separate outer-loop question not examined here.

After the change the profile (`profile_warfarin_ode_laplace_lbfgs_adjoint_noisestep.png`, 22 s fit) is second-order
solves 58%, higher-order (width 112) 37%, value-only 5%. Allocation is now the largest self-time family (34%), then jet
tensor indexing/products (31%).

**Allocation.** In that profile, `malloc`/`free` is 46% of the time inside second-order solves (9% in higher-order,
15% in value-only), concentrated in `SecondOrderDual` tape execution, whose Hessian is a `Vec<Vec<f64>>` allocated per
operation. A throwaway swap of the CLI's global allocator for `mimalloc` (bitwise-identical objectives and solve
counts, `reports/mode_search_warfarin_ode_laplace_mimalloc.json`) gives:

| arm | system allocator | mimalloc |
|---|---|---|
| `lbfgs` | 128 s | 112 s |
| `lbfgs`, `implicit-adjoint` + noise step | 18.5 s | **13.1 s** |
| `rtr` | 98 s | 84 s |

That is another 1.15x-1.4x for a one-line, numerically neutral change, and it leaves the best arm 5.5x from FeRx
(2.4 s). The remaining allocation is a design issue (nested `Vec`s per dual), which flat or stack storage would remove
rather than make cheaper.

**Tolerance, revisited.** Section 2's sweep found rtol 1e-5 and looser breaks the fit. With the noise step that is no
longer so (`reports/mode_search_tolerance_warfarin_ode_laplace.json`, throwaway `rtol` from an environment variable,
`atol` = 1e-2 x rtol, noise threshold scaled to rtol; objective difference is against the same arm at rtol 1e-8):

| rtol | `lbfgs` + adjoint + noise step | converged | `rtr` + noise step | converged | objective shift (nats) |
|---|---|---|---|---|---|
| 1e-8 | 18.5 s | yes | 67 s | yes | reference |
| 1e-7 | 14.0 s | yes | 51 s | yes | 4e-6 |
| 1e-6 | 10.4 s | no | 41 s | yes | 1e-5 |
| 1e-5 | 8.4 s | no | 29 s | yes | 3e-4 |
| 1e-4 | 6.6 s | no | 25 s | yes | 3e-3 |

So the earlier "breaks the fit" was largely the same line-search stall, and a tolerance knob (#251) now buys up to
another 1.8x (rtol 1e-6, 1e-5 nats) to 2.8x (rtol 1e-4, 3e-3 nats) on top, at a cost in the optimum that the user must
choose. The outer `lbfgs` reports unconverged from rtol 1e-6 up (the objective noise then reaches its own
tolerance); `rtr` converges throughout. Parameter deviations were not recorded for these runs.

Caveats: two cases, one thread, single runs. The patch is the experiment; the landed code is described above, and reports
a noise-floor stop as `converged` with an explicit flag. The noise threshold is derived from the solver `rtol`, so it will
follow the tolerance knob (#251) when that lands.

## 1. Where the time goes

![profile](profile_warfarin_ode_laplace.png)

Sampled inclusive time over the first 60 s of the fit, attributed to the solve order that owns it
(`reports/profile_warfarin_ode_laplace.json`):

| order | solves | BDF steps | steps/solve | state width | sampled time | time per step vs value-only |
|---|---|---|---|---|---|---|
| value | 92,756 | 32.96M | 355 | 2 | 17% | 1x |
| first | 880 | 0.38M | 435 | 14 | 4.7% | 24x |
| second | 7,285 | 3.09M | 424 | 28 | 23.6% | 15x |
| higher | 290 | 0.15M | 519 | 310 | **54.6%** | **701x** |

Self time by code family: jet tensor indexing/products 52%, allocation 18%, tape execution 7%, solver and linear
algebra 5%, other 18%. `sample` is statistical: shares are good to a few points.

**The issue's framing is incomplete.** Value-only solves are 91% of solves and steps but 17% of time. The 290
higher-order solves (the Laplace Hessian's third/fourth derivatives) are over half of wall time, and each BDF step
there costs about 700 value-only steps although the state is only 155x wider.

## 2. Hypotheses, measured

| | hypothesis | result | speedup available |
|---|---|---|---|
| H1 | per-step jet overhead | **Supported, and the dominant cost; attribution below.** Higher-order step cost grows faster than width (155x wider, 701x per step); tensor index arithmetic is 52% of self time. | the lever, but see below |
| H2 | jet width | **Supported, measured (section below).** The fit already uses the `Hessian` grading; cost per step grows as width^1.4, so halving the width saves about 2.6x per step. | ~2x-4x on the 55% share, only with a narrower grading that still yields the Hessian |
| H3 | value-only step control | **Measured, does not pay (section below).** Per fit iteration it is 1.5x faster, but the loosened derivative accuracy costs 45 iterations instead of 28, so wall time is 105 s against 97 s. | none as tried |
| H4 | Newton mode search second-order solves | Second-order solves are 23.6% of time, about one per mode iteration (mean 5.8 iterations per subject evaluation). A first-order mode search cannot remove more than that share. | <= ~1.3x |
| H5 | stepper default | **Negative** (table below). `bdf` everywhere is fastest. | none |
| H6 | tolerance policy | Helps once, then breaks the fit (table below). | ~1.8x at best |

### Inside the higher-order solve

The profile figure's fourth panel and `reports/profile_warfarin_ode_laplace.json` split each solve order's
inclusive call tree by what the subtree is (a node goes to the first matching category):

| order | RHS tape execution | Jacobian build | block LU | other solver glue |
|---|---|---|---|---|
| value | 48% | 6% | 0% | 46% |
| first | 71% | 0.5% | 0% | 28% |
| second | 51% | 17% | 17% | 15% |
| higher | **92%** | 1.6% | 1.0% | 5.5% |

Drilling into the 92% (higher order): essentially all of the tape time is the jet operation itself, and of the
jet operations 73% is `leibniz_sum` (the product), 11% `compose_scalar_owned`, 8% `Tensor4` indexing and 4%
`Grading::offset`. Roughly `0.92 x 0.73` = two thirds of every higher-order solve, about **36% of the fit's wall
time**, is `HigherOrderDual` products. The Jacobian and the linear solve together are under 3% there, so no
solver-side change (Jacobian reuse, a different LU, a different stepper) can move the dominant cost. At second
order the Jacobian and LU matter more (34% together) but that bucket is 23% of the fit. `sample` is statistical:
shares are good to a few points, and the two runs used for this table agree on the higher-order share
(54.6% and 54.3%).

Inside `leibniz_sum` itself (self time by function, three runs agree to a few points):

| function | share of `leibniz_sum` time |
|---|---|
| `tensor::binomial` | 40% |
| `Grading::offset` | 19% |
| the multiply-add loop (`leibniz_sum` self) | 18% |
| `get` (order dispatch) | 16% |
| `Grading::eta_len` | 6% |

So about 80% of the product is index arithmetic: each of the 2^k terms per canonical index reads both operands
through `get`, and every `Tensor3`/`Tensor4` read recomputes a colex rank with binomials. Removing it entirely
would save about `0.36 x 0.8` = 29% of fit wall time, **about 1.4x overall, as an upper bound**. The earlier
static-table `binomial` micro-experiment recovered 8% of that. That bounds the structural tensor-access fix:
real, no numerical change, but not a path to the 40-100x gap.

### H3: value-only error control

A throwaway change gave every derivative slot an `atol` of 1e30 at the second- and higher-order run sites, so
only each compartment's value slot controls the step (not in the tree; `reports/h3_value_only_error_norm.json`):

| | baseline | value-only error norm |
|---|---|---|
| wall (s) | 97 | 105 |
| iterations | 28 | 45 |
| second-order steps per solve | 424 | 304 |
| higher-order steps per solve | 519 | 263 |
| second-order error-test failures | 58,182 | 1,589 |
| objective at the end | -43.37274 | -43.37280 |

Per iteration it is faster (3.5 s against 2.3 s): the derivative components were forcing the higher-order solve to
take twice the steps, more than the earlier 1.2x bound allowed for. But the less accurate derivatives
weaken the exact-Hessian trust-region steps, so the fit takes 45 iterations and ends up no faster overall.
The same optimum is reached. This mirrors H6's finding that derivative accuracy is load-bearing for this
optimizer. A middle setting (derivative `atol` loose but finite) was not tried.

### H5: stepper policy

![stepper policy](stepper_policy.png)

Each fit run alone to convergence (`reports/stepper_policy_warfarin_ode_laplace.json`):

| policy | wall (s) | iterations | converged | max relative parameter deviation vs default |
|---|---|---|---|---|
| bdf everywhere (default) | 100 | 28 | yes | reference |
| value-only: rodas4 | 119 | 28 | yes | 2.0e-5 |
| higher-order: rodas4_jet | 384 | 28 | yes | 2.0e-5 |
| higher-order: esdirk34 | 659 | 28 | yes | 2.0e-5 |
| second- and higher-order: rodas4_jet | 763 | 29 | yes | 1.5e-5 |

All policies reach the same optimum. The stepper is not the bottleneck; this agrees with the issue's own finding
that swapping steppers did not help. Telemetry step counts for the `rodas4` family are not comparable to BDF's
(they omit some solves), which is the missing-counter item in the plan.

### H6: tolerance

![tolerance sweep](tolerance_sweep.png)

(`reports/tolerance_sweep_warfarin_ode_laplace.json`; atol = 1e-2 x rtol, single runs.)

| rtol | converged | iterations | max relative parameter deviation vs 1e-8 | wall (s) |
|---|---|---|---|---|
| 1e-4 | no | 81 | 1.3e-2 | 141 |
| 1e-5 | no (hit the 300 cap) | 300 | 3.4e-4 | 764 |
| 1e-6 | yes | 28 | 3.4e-5 | 58 |
| 1e-7 | yes | 29 | 1.4e-5 | 106 |
| 1e-8 | yes | 28 | reference | 104 |

Loosening to 1e-4 or 1e-5 makes the fit fail, not just run faster: derivative error from the solver breaks the
exact-Hessian trust-region search. Only 1e-6 helps (about 1.8x). A tolerance knob is therefore worth having
(coordinate with #251, which owns the knob) but cannot close a 40-100x gap.

### H1 micro-experiment: a cheaper `binomial`

`tensor::binomial` is the top self-time symbol. A throwaway change replacing it with a static Pascal table cut the
3-iteration fit from 11.0 s (11.96, 11.02, 11.08) to 10.2 s (10.98, 10.15, 10.17), about 8%
(`reports/binomial_table_experiment.json`); reverted. Index arithmetic is smeared across the whole
`Grading::offset`/`colex_rank`/`get` path: every Leibniz product reads each operand through a sort and rank per
access, so a real fix is structural (rank-ordered iteration, or avoiding per-access ranking), not a micro-optimization.
This is consistent with #123's earlier lookup-table regression noted at `Grading::offset`.

### H2: jet width

![higher-order width](higher_order_width.png)

`just generic-ode-width-sweep` runs one joint higher-order solve on a 2-state linear
chain (`reports/higher_order_width_sweep.json`, bdf, mean of 5 solves) against parameter count, for each
`GradingPolicy`:

| policy | dimension 3 | dimension 5 | dimension 9 | fitted cost-per-step exponent in width |
|---|---|---|---|---|
| dense: width / us per step | 70 / 32 | 252 / 149 | 1430 / 1503 | 1.29 |
| hessian: width / us per step | 44 / 18 | 102 / 56 | 290 / 254 | 1.41 |
| hessian_vector: width / us per step | 32 / 10 | 62 / 20 | 146 / 52 | 1.10 |

Findings:

- The fit's higher-order width (310) matches the `Hessian` grading at dimension 9 (290), so production already
  runs the graded jet, not the dense one. H2 is therefore about going narrower than `Hessian`, not about
  adopting grading.
- Step counts do not move with width (330-360 steps per solve), so width acts only through cost per step.
- Cost per step is superlinear in width (exponent about 1.4 for `Hessian`), which is consistent with the tensor
  index cost in H1: more slots, and more index arithmetic per slot.
- `hessian_vector` at dimension 9 costs 52 us/step against 254 for `hessian`, 4.9x less. It yields Hessian-vector
  products, not the full Hessian, so it is the lever only if the Laplace Hessian can be assembled from
  `d` such products (issue #129 explored this for the log-determinant gradient). Whether that nets out cheaper
  is not measured here: `d` solves at width 146 cost about `9 x 52 = 470 us/step`, against 254 us/step for one
  `Hessian` solve, so at this dimension the vector route loses unless the directions are batched.

The sweep is a synthetic chain, not warfarin, and wall time includes everything inside the solve call.

## 3. Ranking and decision gates

Measured speedup potential on this case, largest first:

0. **Mode-search line search at the noise floor** (section 0): 1.3x alone (`lbfgs`), 7x together with the existing `implicit-adjoint`
   backend on `lbfgs` (130 s to 18.5 s), 8.6x on `mm_oral_ode`; `rtr` 1.5x. Also explains #250.

1. **Reduce higher-order cost per step** (H1/H2): over half of wall time, 700x per step, and about 36% of the fit is `leibniz_sum`-based jet products alone. Either restructure the
   tensor access (structural, no numerical change), or narrow the differentiated width below the `Hessian`
   grading (changes the derivative chart; the obvious narrow grading loses once its `d` solves are counted).
   Neither is built.
2. **Tolerance knob** (H6): up to ~1.8x alone, but 1.8x-2.8x more once the line search is noise-aware (section 0); shared with #251.
3. **First-order mode search** (H4): <= ~1.3x, and a larger change to the mode search.
4. **Derivative components out of the error norm** (H3): measured, no net gain (1.5x per iteration, 1.6x more iterations).
5. **Different stepper** (H5): none for speed. Issue #251 later showed it matters for *accuracy*: `second_order` now defaults to `auto` (`tsit45` with a `bdf` fallback) at no wall-time cost on these cases (`validation/generic_ode_stepper_default/README.md`).

Decision gates for the user (none taken):

- Whether to pursue structural tensor-access work in `HigherOrderDual`/`Grading` now.
- Whether to pursue a narrower-width design (H2); the sweep says the obvious candidate does not pay at this dimension.
- Whether to add the tolerance knob under #251 and what default. (Decided: the knob landed with default 1e-8/1e-10 unchanged; the stepper question of #251 is closed in `validation/generic_ode_stepper_default/README.md`.)

Not done: `rodas4`/`rodas4_jet` RHS and Jacobian counters (they would not change the ranking) and a middle H3
setting (finite loose derivative `atol`).

## 4. Closing the remaining gap to FeRx (issue #254)

Same fits, one thread, each arm run alone, before this series (release binary of `e31d099e`) and after it. Objectives
and solve counts are identical (bitwise) through stages 1, 3 and 5; stage 4 changes only where an outer fit stops.

![fit gap](fit_gap_254.png)

| case | arm | before (s) | after (s) | FeRx `nlopt_lbfgs` (s) | evidence |
|---|---|---|---|---|---|
| warfarin_ode_laplace | `rtr` (closure) | 61.9 | 14.5 | 2.4 | `reports/jet_product_plans_*`, `tape_allocation_*`, `rtr_product_reuse_*` |
|  | `lbfgs` (`auto` = adjoint) | 13.7 | 6.4 | | `reports/outer_noise_floor_warfarin_ode_laplace.json` |
|  | `rtr` + adjoint | 275.9 | 30.7 | | `reports/rtr_product_reuse_warfarin_ode_laplace.json` |
| mm_oral_ode (tsit45) | `rtr` | 80.1 | 24.0 | 3.6 | `reports/tape_allocation_mm_oral_ode.json` |
|  | `rtr` + adjoint | 293.8 | 42.5 | | `reports/rtr_product_reuse_mm_oral_ode.json` |
|  | `lbfgs` | 42.2 (not converged) | 24.1 (converged) | | `reports/outer_noise_floor_mm_oral_ode.json` |
|  | `bfgs` | 41.6 (not converged) | 27.0 (converged) | | |

The default `rtr` path went from about 27x FeRx's time to about 6x (warfarin) and from 23x to 6.7x (`mm_oral_ode`); the
best arm is now 2.7x and 6.7x.

### What FeRx does (read from the pinned source, commit `4a9510f`; not run)

* **Sensitivities:** forward AD through the RK45 stages with `Dual2<N>` (value, gradient and dense Hessian over the `N`
  individual parameters: 13 doubles per state for warfarin). Step control reads values only, so every jet solve takes the
  value solve's step sequence. The inner mode gradient is a first-order `Dual1` walk.
* **The structural difference:** FeRx never builds a third-order sensitivity. The `d log|H| / dx` term central-differences
  the second-order jets in eta (`1 + 2 n_eta` second-order solves per subject, step `cbrt(rtol)`), and it documents the
  result as carrying about 1e-4 relative noise (its own ODE test asserts agreement to 5e-3). MANTRA's term is exact, through
  width-310 jets (closure) or width-112 jets (adjoint). That is an accuracy choice, not an inefficiency, and it is the main
  algorithmic cost.
* **Inner search:** warm-started dense BFGS seeded with the exact conditional Hessian, `inner_tol` 1e-5, an
  objective-stall stop at the ODE noise floor. **Outer:** NLopt L-BFGS with `xtol_rel` 1e-4 and `ftol_rel` 1e-6, loosened
  on purpose because its gradient has that noise floor. Stack-allocated duals, RK45, threads matched at one.
* Both tools' times are gross process wall (`wall_seconds`), one run for the ODE cases. MANTRA's includes a fixed per-fit cost (`mantra_fixed_overhead_seconds`: 1.5 s on warfarin, 3.7 s on `mm_oral_ode`) that the benchmark also reports net; the earlier statement here that the figures exclude about 6 s was wrong. Section 5.3 shows the "fixed" cost is mostly one iteration's work, not setup (the true fixed part is 0.07-0.17 s).

### What was built, and what each stage bought

1. **Slot plans for jet products** (`mantra-model/src/tensor.rs`, `higher_order_dual.rs`, `mantra-engine/src/ode.rs`).
   `leibniz_sum`, scalar composition and the ODE state packing resolved every packed offset (sort, colex rank, `binomial`,
   theta-degree) on every read; they now replay precomputed `(f_slot, g_slot)` lists keyed by the operands' gradings, in the
   same term order. Warfarin `rtr` 61.9 -> 18.3 s, `mm_oral_ode` `rtr` 80.1 -> 29.7 s, `lbfgs`+adjoint 13.7 -> 9.2 s. This is
   well past the 1.4x upper bound estimated in section 1, because the same arithmetic also fed `compose_scalar_owned` and
   the state packing. Tests: planned products, sums and compositions equal the indexed algorithm bit for bit for every
   operand-grading pair a solve produces (reversing the term order fails them), and `pack`/`unpack` match indexed reads
   for a graded and a dense (literal right-hand side) dual.
2. **Not built: dropping the closure's second joint second-order solve.** The Hessian-graded higher-order jet already
   holds the same `d1`/`d2`, but it comes from the `bdf` higher-order solve, which issue #251 measured about 100x less
   accurate than the `auto` second-order solve the closure uses today, and the saving is 290 of 2,582 second-order solves
   on warfarin (11%; the rest are the mode search). Trading accuracy for that was the opposite of the #251 decision.
3. **Buffer reuse in the tape evaluator and the jet right-hand sides.** Each tape op recycles the slot it overwrites
   (`DualNumber::duplicate_into`), the higher-order and second-order right-hand sides keep their unpacked state and output
   buffers between calls, a state-independent forcing is computed once, and `add`/`subtract` of equally graded duals zip the
   packed buffers. Bit-identical. `rtr` 18.3 -> 15.3 s, `lbfgs`+adjoint 9.2 -> 6.8 s (`reports/profile_*_after_plans.json`
   and `_after_allocation.json` are the profiles either side).
4. **The outer line search stops at the objective's resolution** (`NoiseFloorStop`, `bfgs`, `lbfgs`, `rbfgs`, and the
   descent optimizers sharing `run_descent`). Once the decrease Armijo predicts, `-alpha g.p`, is below
   `10 x rtol x max(1, |objective|)` the remaining halvings cannot change the verdict. The fit is reported `converged` with
   `FitResult::stopped_at_noise_floor` and a boundary diagnostic, mirroring the inner search. It engages only after a first
   evaluated trial and only while every trial was a resolved evaluation, and the floor is exactly zero off `generic_ode`.
   `mm_oral_ode` `lbfgs` and `bfgs` now report `converged` (they did not). Optimum: `bfgs` agrees with the old fit to
   1.1e-6 in objective; `lbfgs` stops 9.0e-6 above the old (itself unconverged) fit and 2.2e-5 above the `rtr` optimum, with
   parameters within 9.4e-5 relative, which is inside the spread already between `bfgs`, `rbfgs` and `rtr` (7.5e-5) and
   about four floors. This is a looser agreement than the 3e-6 of earlier stages, and it is the price of stopping where
   the objective cannot resolve more. On warfarin `bfgs` and `rbfgs` are bit-identical to before and `lbfgs` stops two
   iterations earlier (objective +6e-8). Non-`generic_ode` kernels are bitwise unchanged
   (`reports/outer_noise_floor_invariance.json`).
5. **`rtr` + adjoint: Hessian products reused and the third-order jet shared.** The curvature check's product
   `H grad_riemann` seeds tCG's first iteration (`p_0 = -grad_riemann`), and tCG returns `H eta` accumulated from the
   products it formed, instead of one more solve for the predicted reduction. Applied only where an `apply` costs ODE
   solves (matrix-free), so the default dense closure is unchanged. The adjoint gradient and the Hessian-vector operator
   also each solved the same `Gradient`-graded third-order jet at the same conditional mode; a `ThirdOrderJetMemo`,
   created per accepted point in `full_gradient_and_hessian_action` and passed to both, makes the second reuse the
   first's (guarded by the mode's bit pattern and the coordinate dimension, so a moved mode or an omega-folded plan
   recomputes). Higher-order solves on warfarin 1,920 -> 1,360 (products) -> 1,070 (shared jets); on `mm_oral_ode`
   2,980 -> 1,700. Objectives are identical to the last bit to the baseline's. Wall time 275.9 -> 30.7 s on warfarin and
   293.8 -> 42.5 s on `mm_oral_ode` (with stages 1-3); the shared jet is the narrow (width-112) one, so it bought 3% of
   wall time, and the Hessian-vector solves (width 362) dominate what is left. The adjoint still loses to the closure for
   `rtr` (30.7 vs 14.5 s, 42.5 vs 24.0 s), so `auto` still picks the closure
   (`reports/rtr_product_reuse_*.json`; tests: `tracked_tcg_reuses_the_seed_and_returns_the_hessian_product_of_the_step`,
   `a_jet_is_reused_only_at_the_same_mode_dimension_and_subject`).

### Answers to the issue's questions

* **Why does the closure's Hessian action not get cheaper by batching directions?** It already is the batched form: one
  wide solve per subject per build, cached across the tCG iterations. The `HessianVector` jet is *narrower* only for
  `p >= 5`; at the real fits it is wider (telemetry, warfarin: gradient-graded jets width 112, HessianVector 362, Hessian 310; mean
  `higher` width 255 over the adjoint arm's 1,360 solves, 310 for the closure's 290). The "4.9x cheaper per step" of section 2 is
  the d = 9 synthetic chain and does not transfer to p = 3-4.
* **How many solves per FeRx objective/gradient, and of what order?** About one warm inner solve (first-order `Dual1`),
  one `Dual2` base jet and `2 n_eta` perturbed `Dual2` jets per subject: second order throughout, no third order. MANTRA
  pays one width-310 fourth-order jet per subject per build for an exact `log|H|` gradient. FeRx's own wall time was not profiled.
* **Algorithmic vs implementation share of the gap.** Implementation (slot arithmetic, allocation) accounted for most of the
  measured improvement: 4.2x on warfarin `rtr`. The remaining ~6x to FeRx is mostly algorithmic, namely exact third/fourth-order
  jets against a finite difference of second-order ones, plus Newton-with-exact-Hessian against warm BFGS. Any further large
  step would trade the exactness of that term, which is a decision, not an optimization.
* **Is a noise-floor-aware outer rule acceptable?** Built as `converged` plus `stopped_at_noise_floor` (stage 4).

Final gates, run once after the last stage: `just check`, `just schemas-check`, `just check-heavy` and `just validation`
pass, and `just ferx-optimizer-benchmark` was regenerated (`validation/ferx/`): warfarin_ode_laplace `rtr` 14.5 s,
`lbfgs` 6.5 s against FeRx's 2.4 s; `mm_oral_ode` `rtr` 23.9 s, `lbfgs` 23.2 s against 3.6 s, with every MANTRA arm
reported converged. `just validation` first stopped on `verify_higher_order_dual_scaling.py` (the slot plans are built on
first use, so the example now warms the owned chain before measuring its zero-allocation claim), and was then rerun in full.

## 5. Research: what is left of the gap to FeRx (issue #256)

Nothing in this section changes the tree. Instruments are patches under `experiments/` (`ferx_instrumentation.patch`,
`fixed_cost_phase_timers.patch`, `derivative_atol.patch`, `mode_search_quasi_newton.patch`); every number comes from a report in `reports/` and a script in
`validation/scripts/` (`ferx_instrumented.py`, `ferx_profile_shares.py`, `generic_ode_deriv_atol.py`, `generic_ode_qn_mode.py`, `generic_ode_gap_256.py`).
FeRx is the pinned commit `4a9510f`, run, for the first time, under count-only instrumentation (one thread, ODE tolerance
1e-8/1e-10, dense Omega, as `bench_optimizers.py` runs it; the instrumented fit reproduces the stock harness's iteration
count and objective exactly: 48 / -288.9118932317233 on `warfarin_ode_laplace`, 34 / -455.2885469415306 on `mm_oral_ode`).

![gap 256](gap_256.png)

### 5.1 The gap is cost per step, not solves or steps (items 1, 2, 3)

Time per jet order, MANTRA `lbfgs` (adjoint) against FeRx `nlopt_lbfgs`. FeRx's seconds are the wall time of its own
`integrate_resolved_g` calls. MANTRA's are the sampled share of solve time (a window over the front of the fit,
good to a few points) times gross wall less the measured non-solve time of section 5.3.

**warfarin_ode_laplace** (MANTRA `lbfgs` + adjoint, FeRx `nlopt_lbfgs`; one thread; gross wall 6.4 s vs 2.4 s)

| tool | jet | solves | steps/solve | width | seconds | us/step |
|---|---|---|---|---|---|---|
| FeRx | first-order (Dual1, mode gradient) | 6,200 | 189 | 3 | 0.56 | 0.48 |
| FeRx | second-order (DualMixed, outer jets) | 4,410 | 185 | 3, 3 | 0.87 | 1.07 |
| FeRx | value-only (f64) | 11,139 | 217 | 1 | 0.70 | 0.29 |
| MANTRA | value-only | 3,820 | 354 | 2 | 0.53 | 0.39 |
| MANTRA | second-order | 2,872 | 192 | 26 | 4.40 | 7.96 |
| MANTRA | higher-order | 370 | 468 | 112 | 1.44 | 8.29 |

**mm_oral_ode** (MANTRA `lbfgs` + adjoint, FeRx `nlopt_lbfgs`; one thread; gross wall 23.2 s vs 3.6 s)

| tool | jet | solves | steps/solve | width | seconds | us/step |
|---|---|---|---|---|---|---|
| FeRx | first-order (Dual1, mode gradient) | 9,953 | 161 | 4 | 0.97 | 0.61 |
| FeRx | second-order (DualMixed, outer jets) | 4,900 | 162 | 2, 4 | 1.06 | 1.33 |
| FeRx | value-only (f64) | 18,161 | 232 | 1 | 1.43 | 0.34 |
| MANTRA | value-only | 8,723 | 362 | 2 | 5.48 | 1.74 |
| MANTRA | second-order | 6,950 | 328 | 14 | 16.38 | 7.18 |
| MANTRA | higher-order | 920 | 626 | 88 | 1.17 | 2.04 |

* **Step counts match on warfarin, not on `mm_oral_ode`.** MANTRA's second-order solves take 192 steps against FeRx's 185 on
  warfarin; on `mm_oral_ode` they take 328 against 162 and the value-only solves 362 against 232 (`tsit45` with derivative
  error control against RK45 on values). The `bdf` higher-order solves have no FeRx counterpart (468 and 626 steps).
* **MANTRA does two to three times fewer solves.** 7,000 against 22,000 on warfarin (16,600 against 33,000 on `mm_oral_ode`): the item 2 hypothesis (seven
  second-order solves per subject per iteration) is true as a count but is not where the time goes.
* **Per step, MANTRA is much more expensive at equal width.** A warfarin second-order solve carries 26 doubles for two
  states (13 per state), which is the width of FeRx's `Dual2` (README section 4 cites 13 doubles per state): 7.96 against 1.07
  microseconds per step, 7.4x. This is what the tape interpreter over run-time-sized jets costs against stack-allocated
  const-generic duals. On `mm_oral_ode` it is 7.2 against 1.3 us. Even the value-only solve is 5x slower there
  (1.74 against 0.34 us/step), and it is a quarter of MANTRA's time.
* **FeRx's own split** (sampled, `reports/ferx_profile_*.json`): warfarin, the `log|H|` finite difference 31%, the first-order mode
  gradient 24%, the value-only line search 24%, other `Dual2` jets 12%, the exact-Hessian seed 5%, other 4%; `mm_oral_ode`
  22 / 29 / 32 / 10 / 5 / 3. FeRx's finite difference makes 9 `DualMixed` solves per subject per gradient (90 for the 10
  warfarin subjects), not the 7 (`1 + 2 n_eta`) that reading the source suggested; the cause was not chased.
* **`auto` at higher order, width 112:** steps per solve fall from 468 to 213, but the higher-order solves take 2.8x more
  time (44% of solve time against 23%, `reports/profile_warfarin_ode_laplace_post256_lbfgs_higher_auto.json`). The
  telemetry cannot say why: the solve was 92% right-hand-side tape execution against 60% under `bdf`, which fits an
  explicit method evaluating the width-112 tape at every stage (about 6x the cost per step), but stage counts and the
  `bdf` fallback rate were not counted, so that is an inference. `bdf` stays the default.

### 5.2 A looser derivative tolerance (item 3, the untried middle H3 setting)

The absolute tolerance of every derivative slot of the second- and higher-order state (value slots keep `atol` 1e-10, the
relative tolerance is untouched) is set to the value shown; H3 (section 2) took 1e30.

![derivative atol](derivative_atol_256.png)

**Derivative-slot absolute tolerance, warfarin_ode_laplace** (value slots keep atol; baseline = unset)

| optimizer | higher-order | deriv. atol | wall (s) | iterations | 2nd steps/solve | higher steps/solve | objective shift | max rel. param dev |
|---|---|---|---|---|---|---|---|---|
| rtr | bdf | none | 15.7 | 28 | 193 | 519 | +0.0e+00 | 0.0e+00 |
| rtr | bdf | 1e-8 | 12.6 | 28 | 157 | 398 | -5.8e-08 | 9.1e-08 |
| rtr | bdf | 1e-7 | 11.7 | 28 | 147 | 351 | -3.5e-07 | 1.8e-07 |
| rtr | bdf | 1e-6 | 10.9 | 28 | 138 | 310 | -1.5e-06 | 7.6e-07 |
| rtr | bdf | 1e-5 | 10.3 | 28 | 133 | 278 | -2.6e-06 | 3.8e-06 |
| rtr | auto | none | 17.7 | 28 | 193 | 233 | +5.4e-11 | 3.6e-08 |
| rtr | auto | 1e-8 | 14.5 | 28 | 157 | 178 | -5.8e-08 | 6.4e-08 |
| rtr | auto | 1e-7 | 13.3 | 28 | 147 | 154 | -3.5e-07 | 1.8e-07 |
| rtr | auto | 1e-6 | 12.3 | 28 | 138 | 133 | -1.5e-06 | 7.6e-07 |
| rtr | auto | 1e-5 | 12.0 | 28 | 133 | 120 | -2.6e-06 | 3.9e-06 |
| lbfgs | bdf | none | 6.6 | 37 | 192 | 468 | +0.0e+00 | 0.0e+00 |
| lbfgs | bdf | 1e-8 | 5.6 | 39 | 158 | 368 | -1.1e-07 | 1.6e-05 |
| lbfgs | bdf | 1e-7 | 4.9 | 35 | 148 | 334 | -2.3e-07 | 1.3e-05 |
| lbfgs | bdf | 1e-6 | 4.5 | 34 | 138 | 302 | -1.5e-07 | 7.6e-05 |
| lbfgs | bdf | 1e-5 | 4.6 | 37 | 134 | 284 | +7.8e-06 | 2.2e-04 |
| lbfgs | auto | none | 7.5 | 39 | 192 | 213 | -6.1e-08 | 3.9e-06 |
| lbfgs | auto | 1e-8 | 6.1 | 39 | 158 | 166 | -1.2e-07 | 2.9e-06 |
| lbfgs | auto | 1e-7 | 5.7 | 39 | 148 | 147 | -4.1e-07 | 2.8e-06 |
| lbfgs | auto | 1e-6 | 5.0 | 35 | 138 | 132 | -1.6e-06 | 1.3e-05 |
| lbfgs | auto | 1e-5 | 5.2 | 39 | 134 | 123 | -2.7e-06 | 6.7e-06 |


**Derivative-slot absolute tolerance, mm_oral_ode** (value slots keep atol; baseline = unset)

| optimizer | higher-order | deriv. atol | wall (s) | iterations | 2nd steps/solve | higher steps/solve | objective shift | max rel. param dev |
|---|---|---|---|---|---|---|---|---|
| rtr | bdf | none | 24.2 | 21 | 222 | 740 | +0.0e+00 | 0.0e+00 |
| rtr | bdf | 1e-8 | 21.0 | 21 | 177 | 549 | -5.3e-07 | 1.7e-05 |
| rtr | bdf | 1e-7 | 19.5 | 21 | 169 | 466 | +1.7e-06 | 7.5e-06 |
| rtr | bdf | 1e-6 | 18.4 | 21 | 167 | 398 | +4.8e-07 | 7.2e-06 |
| rtr | bdf | 1e-5 | 17.7 | 21 | 166 | 357 | +5.5e-07 | 1.3e-05 |
| rtr | auto | none | 27.3 | 21 | 222 | 300 | -9.2e-14 | 4.3e-08 |
| rtr | auto | 1e-8 | 22.4 | 21 | 177 | 219 | -5.3e-07 | 1.7e-05 |
| rtr | auto | 1e-7 | 20.5 | 21 | 169 | 181 | +1.7e-06 | 7.5e-06 |
| rtr | auto | 1e-6 | 19.3 | 21 | 167 | 151 | +4.8e-07 | 7.2e-06 |
| rtr | auto | 1e-5 | 18.9 | 21 | 166 | 135 | +5.5e-07 | 1.3e-05 |
| lbfgs | bdf | none | 23.5 | 46 | 328 | 626 | +0.0e+00 | 0.0e+00 |
| lbfgs | bdf | 1e-8 | 19.8 | 42 | 296 | 475 | +4.0e-05 | 3.9e-04 |
| lbfgs | bdf | 1e-7 | 17.9 | 36 | 305 | 418 | +2.2e-05 | 2.4e-04 |
| lbfgs | bdf | 1e-6 | 18.1 | 39 | 295 | 378 | +7.8e-05 | 9.1e-04 |
| lbfgs | bdf | 1e-5 | 19.0 | 42 | 282 | 362 | +8.2e-04 | 2.9e-03 |
| lbfgs | auto | none | 23.3 | 41 | 332 | 260 | -2.1e-05 | 4.3e-04 |
| lbfgs | auto | 1e-8 | 20.5 | 42 | 293 | 192 | -7.9e-06 | 7.9e-04 |
| lbfgs | auto | 1e-7 | 19.7 | 41 | 286 | 166 | -2.0e-05 | 4.5e-04 |
| lbfgs | auto | 1e-6 | 20.2 | 47 | 279 | 152 | -2.1e-05 | 4.7e-04 |
| lbfgs | auto | 1e-5 | 19.1 | 42 | 286 | 145 | -1.6e-05 | 6.6e-04 |


* `rtr` (the default): wall falls monotonically, 15.7 to 10.9 s at 1e-6 on warfarin (-31%) and 24.2 to 18.4 s on `mm_oral_ode`
  (-24%), with the iteration count unchanged (28 and 21), the objective moving by 1.5e-6 and 4.8e-7. Over all `rtr` cells no parameter moves by more than 3.9e-6 (warfarin) or
  1.7e-5 (`mm_oral_ode`) relative, and every objective shift is inside the 3e-6 gate; at 1e-5 the
  warfarin shift is 2.6e-6, the edge. Unlike H3 the loosening is finite, and the exact-Hessian steps survive it.
* `lbfgs` is not a clean reference here: its outer noise-floor stop (#254 stage 4) already moves the optimum 2e-5 between
  `bdf` and `auto` on `mm_oral_ode`, and its iteration count wanders (34-39, 36-46) with the tolerance. The
  `bdf` shifts on `mm_oral_ode` reach 8e-4 (parameters 2.9e-3) at 1e-5, outside the gate. Treat the `lbfgs` rows as
  the noise of that optimizer, not as a gain.
* Not run: the #250 perturbed-point cells, other starting points, a bitwise check of non-`generic_ode` kernels (the
  patch is not in the tree and reads an environment variable only at the second- and higher-order `generic_ode` sites).
  A default would be a **decision**: the knob would be a `GenericOdeTolerances` field next to `rtol` and `atol`.

### 5.3 The "fixed per-fit cost" is mostly not fixed (item 4)

`bench_optimizers.py` takes the fixed cost to be a `max_iterations = 1` `rtr` fit. That run contains an `rtr` iteration. Phase
timers (`experiments/fixed_cost_phase_timers.patch`, not in the tree), `--no-uncertainty`, one thread, release build:

| phase | warfarin | `mm_oral_ode` |
|---|---|---|
| load + compile | 0.003 s | not recorded |
| `finalize_result`: final population evaluation (warm cache) | 0.012 s | 0.022 s |
| `finalize_result`: diagnostics and the rest | 0.06 s | 0.15 s |
| `finalize_result` total | **0.07 s** | **0.17 s** |
| `fit --max-iterations 0` (`lbfgs` / `rtr`; objective + gradient at the start, cold caches) | 0.49 / 1.08 s | 1.30 / 2.71 s |
| `fit --max-iterations 1` (`rtr`) = the benchmark's "fixed cost" | 1.50 s | 3.61 s |
| full fit (`lbfgs` / `rtr`) | 6.7 / 14.9 s | 23.4 / 24.1 s |

The true fixed part is about 0.07 s and 0.17 s, 1% and 0.7% of the `lbfgs` wall, not the 24% and 16% that the issue and
`mantra_fixed_overhead_seconds` imply; the rest of "fixed" is the first iteration's work (the start-point evaluation, its
line search, one `rtr` step), which a converged fit also pays. The gross walls in section 4 are the honest numbers; the
"net of fixed cost" column over-corrects. Nothing in `finalize_result` or the CLI is worth trimming; after the fit
returns the CLI adds nothing measurable (one 0.7 s excess was the first run of a freshly built binary).

### 5.4 Remaining jet cost (item 5)

Post-#254 self-time families on the `lbfgs` + adjoint fit (`reports/profile_*_post256_*.json`, sampled window): warfarin
other 38%, allocation 26%, jet products 19%, tape execution 11%, linear algebra 5%; `mm_oral_ode` other 47%, tape execution
25%, allocation 21%. Solve time by order, same fits: warfarin `value` 8%, `second` 69%, `higher` 23%; `mm_oral_ode`
`value` 24%, `second` 71%, `higher` 5%. `rtr` (closure): warfarin `first` 24%, `second` 33%, `higher` 40%; `mm_oral_ode`
30 / 34 / 32. The second-order jets are the cost to attack in the `lbfgs` arm; the exact `d log|H|/dx`, which is what a
finite-difference term would replace, is the higher-order share only: at most 23% and 5% of solve time under
`lbfgs` + adjoint and 40% and 32% under the `rtr` closure. **Not done:** the count of structurally zero Leibniz terms and
the per-solve allocation count; the profile above says allocation is still a quarter of self time, so both remain open.

### 5.5 A quasi-Newton conditional-mode search (item 2): built, and slower

`experiments/mode_search_quasi_newton.patch` (not in the tree; `MANTRA_EXPERIMENT_QN_MODE=1` on the full-dimension `DampedNewton`
search; `validation/scripts/generic_ode_qn_mode.py`) copies FeRx's inner search: one exact gradient and Hessian at the warm seed,
then first-order gradients with a BFGS inverse update (same Armijo search and noise-floor step), and the exact Hessian once at
the end. Same optimum where the fit converges; much slower everywhere.

**Quasi-Newton conditional-mode search against damped Newton** (one thread, each fit run alone)

| case | first-order stepper | optimizer | mode search | wall (s) | outer iterations | value / first / second / higher solves | mode iterations per search | objective shift | max rel. param dev |
|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | default (`bdf` first order) | rtr | baseline | 15.4 | 28 | 1,928 / 880 / 2,582 / 290 | 1.95 | +0.0e+00 | 0.0e+00 |
| warfarin_ode_laplace | default (`bdf` first order) | rtr | quasi newton | 60.8 | 28 | 11,556 / 11,072 / 2,640 / 290 | 8.71 | +1.4e-07 | 9.0e-06 |
| warfarin_ode_laplace | default (`bdf` first order) | lbfgs | baseline | 6.5 | 37 | 3,820 / 10 / 2,872 / 370 | 3.35 | +0.0e+00 | 0.0e+00 |
| warfarin_ode_laplace | default (`bdf` first order) | lbfgs | quasi newton | 52.8 | 35 | 13,045 / 10,227 / 1,640 / 350 | 12.52 | +3.3e-08 | 1.6e-05 |
| warfarin_ode_laplace | first order `tsit45` | rtr | baseline | 20.4 | 28 | 1,964 / 880 / 2,586 / 290 | 1.95 | +0.0e+00 | 0.0e+00 |
| warfarin_ode_laplace | first order `tsit45` | rtr | quasi newton | 40.8 | 28 | 3,296 / 2,822 / 1,820 / 290 | 2.36 | -1.1e-12 | 1.4e-08 |
| mm_oral_ode | first order `tsit45` | rtr | baseline | 33.7 | 21 | 3,794 / 1,340 / 4,233 / 440 | 2.12 | +0.0e+00 | 0.0e+00 |
| mm_oral_ode | first order `tsit45` | rtr | quasi newton | 155.0 | 76 (not converged) | 11,803 / 10,350 / 5,917 / 440 | 3.23 | -3.5e-08 | 4.1e-06 |

* **Warm-started Newton is already short.** It needs 1.95 iterations per search on warfarin and 2.12 on `mm_oral_ode`
  (`rtr`). The "7.6 second-order solves per subject per iteration" of the issue is many searches per outer iteration (line
  search trials, gradient and Hessian evaluations), not many iterations per search. With a good seed the exact Hessian is
  needed at the start and the end anyway, so the quasi-Newton search removes only about 0.65 second-order solves per search
  (2,586 to 1,820 on warfarin with `tsit45` first order) and adds about 2.4 first-order and 0.5 value-only solves.
* **The first-order solve is the legacy path and costs more than a second-order one.** Timing the solve-count differences
  (second-order about 1.5 ms, from section 5.1's seconds per solve) puts a first-order solve near 10 ms: warfarin `rtr`
  gains 1,942 first-order solves and loses 766 second-order ones and takes 20 s longer. That path goes through diffsol's native
  sensitivity closure, which builds a `BTreeMap` of state values on every call (`ode.rs:999`; 7,014 closure calls per
  solve in telemetry), whereas the second-order path is the tape jet with the slot plans and buffer reuse of #254. This is an
  inference from timings; section 5.10 profiles the first-order solve.
* **With the default `bdf` first order the gradients are poor.** The search then needs 8.7 (`rtr`) and 12.5 (`lbfgs`)
  iterations per search, and `lbfgs` has 17 unconverged searches against 4. FeRx also takes about 13 first-order steps
  per search (6,200 `Dual1` solves for 480 searches), but at 0.48 us per step.
* **`mm_oral_ode` is worse still:** the outer `rtr` fit does not converge in 76 iterations (21 with Newton) although every mode
  search converges and the objective ends 3.5e-8 below the baseline's. Why the outer path changes was not diagnosed.
* **Could a fast first-order path rescue it?** Break-even against the numbers above: the 0.65 second-order solves saved
  (about 1 ms per search) must pay for 2.4 first-order and 0.5 value-only solves, so a first-order solve would have to cost under
  about 0.35 ms, 23% of a second-order solve; a tape jet half the width of the second-order one would plausibly cost half. A rough
  estimate, not a measurement; it says the idea is likely a loss at 2-3 etas even with a fast path, and that a first-order
  jet path is worth building only for its own sake (the `rtr` closure runs 880-1,340 of these solves).
* **Not run:** the mode-level oracle (`generic_ode_mode_accuracy.py`) on the quasi-Newton modes, and `lbfgs` with a
  non-`bdf` first-order stepper (the checkpointed adjoint requires `bdf` at first order).

### 5.6 Not done, and the gates

* **The first-order / quasi-Newton mode search (item 2 experiment) was built and loses**: section 5.5.
* **Gate A, a cheaper curvature model for `rtr`** (measured in section 5.13: -39% wall on the `generic_ode` cases, not safe as a default without a guard): `rtr` spends 24-30% of its solve time in 880 / 1,340 first-order
  solves and 32-40% in 290 / 440 higher-order solves, against 10 / 20 first-order solves for `lbfgs`; removing the
  higher-order work entirely would save at most that 32-40% at a fixed iteration count, which cannot be predicted.
* **Gate B, a finite-difference third-order term** (measured in section 5.16: accurate to the solver-noise floor, but it only reaches 0.51-0.65x of the jet's cost, so it is not built): bounded above by the higher-order shares of 5.4, and it would trade the exact
  `d log|H|/dx` for FeRx's documented ~1e-4 relative noise. At the `lbfgs` + adjoint arm that is at most 23% / 5% of solve time.
* **Gate C, the derivative-slot tolerance** of 5.2: -24% to -31% of default-path wall time inside the objective gate on
  both cases. **Decided: landed as a relative `deriv_atol_factor`, default 100** (section 5.12: 1e3 failed the oracle error table, so the default is 1e2; the `lbfgs` caveat is recorded there).
* **Gate D (new), per-step cost of the jet right-hand sides** (7x FeRx at equal width): the user chose to stage it. Stage 1 (the
  interpreter fixes of section 5.7) cut the gap to 4.0-6.6x at bitwise-identical fits, and stage 2a/2b (fixed-width second-order
  jets, section 5.8) to 1.9-5.0x, again bitwise-identical, and stage 2c (unrolled higher-order product kernels, section 5.9) to 1.8-4.7x with
  fits that are still bit-identical. Stage 3 (section 5.10) batched the first-order sensitivity matrix, still bit-identical; stage 4 (section 5.11)
  serves the Jacobian-vector products from a dense Jacobian, which changes bits (gate E, landed).

### 5.7 Gate D, stage 1: interpreter fixes, bitwise-invariant (issue #256)

Five commits changed how the `generic_ode` tape is walked and nothing it computes: `feb67d25` (`SecondOrderDual` gets in-place
`*_owned` operations that reuse the consumed operand's gradient and Hessian buffers), `c5670cf4` (the same for `ForwardValue`, and a
branchless finiteness scan the compiler can vectorize), `9fa117a6` (the diffsol right-hand-side and Jacobian closures keep one
state-leaf `BTreeMap` per closure and overwrite its values, rather than building a map of freshly cloned ids per call) and
`fd0e5b06` (tape constants, leaf copies and negations are written into the slot being recycled instead of a new allocation).
Every owned operation evaluates the same floating-point expressions in the same order as the allocating one, reading the old value
before it is overwritten, and a unit test per carrier compares owned against allocating results bit for bit. Independence is
unaffected: the change is production-side carrier code, `mantra-reference`'s `Jet3` is untouched, and the seven ODE oracle examples
(`ode_independent`, `ode_second_order_independent`, `ode_higher_order_independent`, `ode_nonlinear_independent`,
`ode_nonlinear_second_order_independent`, `michaelis_menten_second_order_independent`, `generic_ode_transit_independent`) all exit 0.

**Invariance and wall time** (`reports/stage1_256_invariance.json`, `scripts/generic_ode_stage1_invariance.py`; one thread, 300
iterations, median of 3 alternating runs of a release build of `27727328` against the landed build). Compared bit for bit: the
per-iteration objective and gradient norm, the fitted model, and the solves / steps / Newton iterations / linear-solver setups of
every solve order. A change that flipped one bit in one floating-point expression would show in a fit this long.

| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 6.58 | 5.12 | -22.1% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 14.58 | 11.63 | -20.3% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 22.53 | 17.07 | -24.2% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 23.28 | 17.85 | -23.3% |

**Self-time families and where the solve time sits** (`reports/profile_*_stage1_256_*.json` against the pre-stage
`profile_*_post256_*.json`; sampled window, so good to a few points; the `lbfgs` rows use the adjoint backend, the `rtr` rows the
closure):

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 19% | 11% | 26% | 5% | 38% | 8 / 0 / 69 / 23 |
| warfarin_ode_laplace | lbfgs | after | 27% | 21% | 5% | 4% | 43% | 8 / 0 / 62 / 29 |
| warfarin_ode_laplace | rtr | before | 36% | 12% | 24% | 5% | 23% | 3 / 24 / 33 / 40 |
| warfarin_ode_laplace | rtr | after | 42% | 13% | 6% | 7% | 32% | 2 / 20 / 30 / 48 |
| mm_oral_ode | lbfgs | before | 3% | 25% | 21% | 4% | 47% | 24 / 0 / 71 / 5 |
| mm_oral_ode | lbfgs | after | 15% | 26% | 5% | 8% | 47% | 9 / 0 / 74 / 16 |
| mm_oral_ode | rtr | before | 26% | 15% | 24% | 5% | 30% | 5 / 30 / 34 / 32 |
| mm_oral_ode | rtr | after | 32% | 17% | 6% | 9% | 36% | 3 / 26 / 31 / 40 |

**What is left of the gap** (second-order microseconds per step; MANTRA's is the sampled solve-time share x median wall / steps,
FeRx's from section 5.1; `reports/stage1_256_tables.md`, `stage1_256.png`):

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 5.63 | 1.07 | 5.3x |
| warfarin_ode_laplace | rtr | 7.06 | 1.07 | 6.6x |
| mm_oral_ode | lbfgs | 5.37 | 1.33 | 4.0x |
| mm_oral_ode | rtr | 5.90 | 1.33 | 4.4x |


![stage 1 wall, self-time families and second-order us per step](stage1_256.png)

* **The allocation family fell from 21-26% to 5-6% of self time** and the wall fell 20-24% on all four fits. The per-step cost
  of the second-order jet is down from 7.96 and 7.18 us (section 5.1) to 5.6 and 5.4 us under `lbfgs`; the FeRx ratio goes from 7.4x
  and 5.4x to 5.3x and 4.0x.
* **What remains is compute, not bookkeeping.** After the change the jet product kernel (`higher_order_dual::plan_sum`, the ordered
  Leibniz product) is the largest named family, 27-42% of self time on warfarin and 15-32% on `mm_oral_ode`, and its share of solve
  time under `rtr` is the higher-order solve at 40-48%. Tape execution is 13-26% and "other" (the unattributed remainder of the
  sampled leaf frames, not broken down further here) 32-47%. None of this is allocation any more, so another interpreter fix has no large single target.
* **Not built: slot-indexed leaves** (the original plan's step 3: resolve `Fixed` / `RandomEffect` / `State` leaves to indices into
  flat arrays at tape build time). It would change every caller of `ode_tape_forward` for an estimated 4-5% (the `memcmp` of the
  `BTreeMap` lookups in the sampled profile), so it is left as an optional small win.
* **Not changed:** the per-op `select_branch_starts` lookup, which is a lookup on an empty map and negligible in the profile.
* **The decision for the user (stage 2).** The remaining ratio is 4.0x (`mm_oral_ode`) to 6.6x (warfarin `rtr`, whose higher-order
  solve is 36 us per step because it is wide), and what is left is the arithmetic of a 26- to 112-wide jet evaluated by a generic
  interpreter over packed tensors. A compiled or fixed-width jet carrier would attack that directly, but it is a new numerical
  kernel beside `HigherOrderDual` and `SecondOrderDual` that has to stay bit-compatible with them or be validated as a separate
  algorithm. The data above is the input to that choice; nothing is built.

### 5.8 Gate D, stage 2: fixed-width second-order jets (issue #256)

The user chose to build the compiled / fixed-width jet after section 5.7. Stage 2a adds `SecondOrderFixed<N>`
(`crates/mantra-model/src/fixed_jet.rs`): the same value / gradient / Hessian as `SecondOrderDual`, stored in `[f64; N]` and
`[[f64; N]; N]`, so it is `Copy`, lives on the stack and its loops unroll. Every operation evaluates the same floating-point
expressions in the same order as the dynamic carrier's, with no FMA, no reassociation and both Hessian triangles computed
(the existing kernels are not bitwise symmetric, so computing one triangle and mirroring it would change bits; that is a separate
gate, not taken). `fixed_second_order_matches_the_dynamic_carrier_bit_for_bit` compares every `DualNumber` operation, owned and
allocating, error cases included, against `SecondOrderDual` at N = 1, 2, 3, 4, 6 and 8. Stage 2b (`SecondOrderRhsEvaluator` in
`mantra-engine/src/ode.rs`) converts the seeded `fixed` / `random` leaves once per solve and, for a seeded width of 1 to 8, runs the
augmented right-hand side of both second-order solves (`solve_ode_segment_second_order`, `solve_ode_run_second_order`) and their
finite-difference coupling probes on `SecondOrderFixed<N>`. A wider jet and a solve with a `Smooth` covariate override keep the
dynamic path (the override changes the `fixed` leaves per call), which stays the reference.

**Go / no-go before touching the solver** (`examples/fixed_jet_tape_bench.rs`; `reports/fixed_jet_tape_bench_*.json`): one
`ode_tape_forward` over the real tape, best of 5 x 200,000 evaluations, leaf lookups included, after asserting every compartment
derivative is bit-identical between the two carriers.

| case | width | dynamic ns | fixed ns | speedup |
|---|---|---|---|---|
| warfarin_ode_laplace | 3 | 565 | 356 | 1.59x |
| mm_oral_ode | 2 | 498 | 223 | 2.24x |

The plan's bar was 1.5x on both; both cleared it, so stage 2b was built.

**Invariance and wall time** (`reports/stage2_256_invariance.json`; same harness as 5.7, the baseline now a release build of the last
stage-1 commit `3d8a5a39`; one thread, 300 iterations, median of 3 alternating runs). The per-iteration objective and gradient norm,
the fitted model and every solve order's solves / steps / Newton iterations / linear-solver setups are bit-identical. The seven ODE
oracle examples exit 0.

| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 5.24 | 4.49 | -14.4% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 11.86 | 11.23 | -5.3% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 17.17 | 11.93 | -30.5% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 17.97 | 16.54 | -8.0% |

Cumulative against the pre-#256 build (`27727328`, the baseline of 5.7): warfarin `lbfgs` 6.58 s to 4.49 s (-32%), `mm_oral_ode`
`lbfgs` 22.53 s to 11.93 s (-47%); `rtr` 14.58 s to 11.23 s (-23%) and 23.28 s to 16.54 s (-29%).

**Self-time families and solve-time shares** (`reports/profile_*_stage2_256_*.json` against the stage-1 `profile_*_stage1_256_*.json`;
sampled window, good to a few points):

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 27% | 21% | 5% | 4% | 43% | 8 / 0 / 62 / 29 |
| warfarin_ode_laplace | lbfgs | after | 32% | 31% | 11% | 8% | 19% | 12 / 1 / 48 / 39 |
| warfarin_ode_laplace | rtr | before | 42% | 13% | 6% | 7% | 32% | 2 / 20 / 30 / 48 |
| warfarin_ode_laplace | rtr | after | 45% | 18% | 6% | 6% | 25% | 2 / 23 / 24 / 51 |
| mm_oral_ode | lbfgs | before | 15% | 26% | 5% | 8% | 47% | 9 / 0 / 74 / 16 |
| mm_oral_ode | lbfgs | after | 23% | 31% | 7% | 12% | 28% | 17 / 1 / 50 / 32 |
| mm_oral_ode | rtr | before | 32% | 17% | 6% | 9% | 36% | 3 / 26 / 31 / 40 |
| mm_oral_ode | rtr | after | 35% | 19% | 7% | 9% | 30% | 3 / 30 / 22 / 45 |

**What is left of the gap** (second-order microseconds per step, the section 5.7 estimate; FeRx's from 5.1):

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.86 | 1.07 | 3.6x |
| warfarin_ode_laplace | rtr | 5.35 | 1.07 | 5.0x |
| mm_oral_ode | lbfgs | 2.54 | 1.33 | 1.9x |
| mm_oral_ode | rtr | 3.89 | 1.33 | 2.9x |


![stage 2 wall, self-time families and second-order us per step](stage2_256.png)

* **The second-order solve got 1.4-2x cheaper per step where it dominates.** Warfarin `lbfgs` 5.63 to 3.86 us per step (ratio to FeRx
  5.3x to 3.6x), `mm_oral_ode` `lbfgs` 5.37 to 2.54 us (4.0x to 1.9x). Wall falls 14% and 31% under `lbfgs` and by 5-8% under
  `rtr`, where the second-order solve is only 22-24% of solve time.
* **The higher-order solve is now the largest share and the `rtr` limit:** 39% and 32% of solve time under `lbfgs`, 51% and 45% under
  `rtr`, with the jet product kernel (`plan_sum`) 23-45% of self time. That carrier is `HigherOrderDual`'s packed graded tensors,
  whose width depends on the grading and varies by solve, so a const-generic width is not the tool; the candidate is stage 2c of the
  plan (below).
* **The first-order solve** (`rtr`, 23-30% of solve time) is the legacy path through diffsol's native sensitivity closure. It was not
  touched in stage 2; stage 3 (section 5.10) takes it up.
* **Stage 2c** (the higher-order carrier) is section 5.9.

### 5.9 Gate D, stage 2c: the higher-order product kernel (issue #256)

After stage 2 the higher-order solve was the largest share of solve time (section 5.8), and within it the planned Leibniz product
`plan_sum` was 73-76% of the multiply / divide time under `rtr` (`higher_order_jet_product_children` in
`reports/profile_*_stage2_256_*.json`; the unplanned order-1 and order-2 products were the 10-15% "self" remainder). Two changes,
both bit-identical by construction and by the fit comparison below:

* **Order-3 and order-4 plan entries with the subset masks unrolled** (`plan_sum_order3` / `plan_sum_order4` in
  `higher_order_dual.rs`). The derivative order each mask reads is fixed by the mask's popcount, the same for every entry, so the
  generic loop's five-way slot `match` per operand read (a shift and a jump table per term) becomes one offset into a known buffer.
  Same products, same ascending-mask order, same `0.0` seed (a `-0.0` product must still be turned into `+0.0` by the seed, as before).
  `FULL = false` is `divide_owned`'s lower-order part, which drops the last mask.
* **Order-1 and order-2 products unrolled** (`product_order1` / `product_order2`), replacing the generic mask loop that built two
  index lists per mask. **This one did not pay**: against the stage-2 binary the fits moved by -0.2% to -2.0% (4.36 s to 4.34 s,
  10.85 s to 10.82 s, 11.69 s to 11.46 s, 16.12 s to 15.99 s); the 10-15% "self" share had suggested more. It is kept because the
  unrolled form is shorter than the loop, and `leibniz_sum` / `get` stay as the `#[cfg(test)]` reference the planned products are
  compared with (`planned_products_are_bitwise_identical_to_the_indexed_leibniz_sum`, over six grading combinations).

**Invariance and wall time** (`reports/stage2c_256_invariance.json`; same harness, the baseline the stage-2 release build, one thread,
300 iterations, median of 3 alternating runs; objective trace, fitted model and every order's solve / step / Newton / setup counts
bit-identical; `just check` passes):

| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 4.34 | 3.90 | -10.2% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 11.04 | 9.03 | -18.2% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 11.87 | 11.05 | -6.9% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 16.29 | 13.97 | -14.2% |

Cumulative against the pre-#256 build `27727328`: warfarin `lbfgs` 6.58 s to 3.90 s (-41%), `rtr` 14.58 s to 9.03 s (-38%);
`mm_oral_ode` `lbfgs` 22.53 s to 11.05 s (-51%), `rtr` 23.28 s to 13.97 s (-40%).

**Self-time families and solve-time shares** (`reports/profile_*_stage2c_256_*.json` against the stage-2 reports):

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 32% | 31% | 11% | 8% | 19% | 12 / 1 / 48 / 39 |
| warfarin_ode_laplace | lbfgs | after | 22% | 42% | 3% | 8% | 24% | 13 / 1 / 52 / 34 |
| warfarin_ode_laplace | rtr | before | 45% | 18% | 6% | 6% | 25% | 2 / 23 / 24 / 51 |
| warfarin_ode_laplace | rtr | after | 31% | 23% | 10% | 7% | 29% | 3 / 27 / 28 / 42 |
| mm_oral_ode | lbfgs | before | 23% | 31% | 7% | 12% | 28% | 17 / 1 / 50 / 32 |
| mm_oral_ode | lbfgs | after | 20% | 32% | 8% | 12% | 28% | 18 / 1 / 52 / 30 |
| mm_oral_ode | rtr | before | 35% | 19% | 7% | 9% | 30% | 3 / 30 / 22 / 45 |
| mm_oral_ode | rtr | after | 25% | 19% | 7% | 10% | 39% | 4 / 35 / 23 / 38 |

**Second-order microseconds per step against FeRx** (the section 5.7 estimate):

| case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.60 | 1.07 | 3.4x |
| warfarin_ode_laplace | rtr | 5.07 | 1.07 | 4.7x |
| mm_oral_ode | lbfgs | 2.41 | 1.33 | 1.8x |
| mm_oral_ode | rtr | 3.38 | 1.33 | 2.5x |


![stage 2c wall, self-time families and second-order us per step](stage2c_256.png)

* **The product kernel's share of self time fell** (jet tensor indexing/products 32% to 22% on warfarin `lbfgs`, 45% to 31% on
  `rtr`), and the higher-order share of solve time fell to 30-42%. Tape execution (the interpreter's own dispatch, leaf lookups and the
  `is_finite` scans) is now the largest named family under `lbfgs` (32-42%).
* **What remains of the gap:** second-order cost per step is 1.8x (`mm_oral_ode`) to 4.7x (warfarin `rtr`) FeRx's at equal width,
  from 5.4-7.4x before #256 stage 1.
* **Not built:** a const-generic or otherwise fixed-width higher-order carrier (its width depends on the grading and varies by solve);
  slot-indexed tape leaves (the tape-execution family is now the larger target; the leaf lookups were about 4-5% of the stage-1 profile); the first-order solve path
  (23-35% of `rtr` solve time, the legacy diffsol sensitivity closure); `compose_scalar_owned` (4-10% of the product time).

### 5.10 Gate D, stage 3: the first-order sensitivity matrix in one tape pass (issue #256)

Under `rtr` the first-order solve was 27% (warfarin) and 35% (`mm_oral_ode`) of solve time after stage 2c (section 5.9), and section 5.5
could only infer from timings where it went. It is the legacy path: `bdf_sens` with diffsol's native sensitivities, whose three closures
each run one `generic_ode` tape pass over `ForwardValue`s (`rhs` at width 0, `jac` at width 1 as a Jacobian-vector product, `sens` at
width 1 as `df/dp . v`). Closures are inlined into diffsol frames, so `scripts/generic_ode_first_order_closures.py` attributes each
tape pass in a raw `sample(1)` profile to the diffsol method that called it (`reports/first_order_closures_*.json`):

* **`sens` was about 44% of the tape passes and 50% of the first-order solve** (`sens_inplace`, inclusive), `jac` 46-47%, `rhs` 10%.
* **diffsol calls `sens` once per coordinate, all at the same state.** `sens_inplace` falls back to `_default_sens_inplace`
  (`diffsol-0.16.2/src/op/linear_op.rs`; `ClosureWithSens` has no sparsity coloring here): `d` calls with `v = e_j` exactly, `d` = fixed
  plus eta coordinates (6 on both cases; width 14 = 2 x (1 + 6)). That was `d` width-1 tape passes, each also rebuilding a
  `BTreeMap` of state leaves, for one `d x n` matrix (about 7,000 closure calls per solve in telemetry).

**The change** (`FirstOrderSensColumns`, `ode.rs`, used by `solve_ode_run` and `solve_ode_segment`): a first-order dual's gradient
entries are independent of one another, so one width-`d` pass whose seed for coordinate `k` is exactly what the width-1 path seeds for
`v = e_k` (`v[idx] * chart`, `v[idx]`, with the literal `1.0` / `0.0`) produces every column. The first call at a new state runs it; the
other `d - 1` calls read their column from a cache keyed on the state's bits. It declines, and the unchanged width-1 code runs, when
`v` is not bit-for-bit a unit vector, when the wide pass fails (a non-finite value in one column must not decide the others), for
`Smooth` covariates (the tape then depends on `t`) and for transit dosing (a per-direction forcing term). Not built, because batching
makes it matter only on those fallbacks: the allocation-free single-column closure that stage 3b of the plan described.

**Upper bound first** (`examples/first_order_sens_tape_bench.rs`, `reports/first_order_sens_tape_bench_*.json`; the columns are
asserted bit-identical before timing). One sensitivity matrix, six directions, two compartments:

| case | `d` width-1 passes as the closure was (ns) | the same over a reused state template (ns) | one width-`d` pass (ns) | speedup |
|---|---|---|---|---|
| warfarin_ode_laplace | 2,205 | 1,692 | 340 | 6.5x |
| mm_oral_ode | 1,991 | 1,551 | 314 | 6.3x |

(Reusing the state template alone would have been 1.3x; the batching is the gain.) Test:
`first_order_sens_columns_equal_the_width_one_passes_bitwise`, which also checks that a scaled, zero or two-entry direction is declined.

**Invariance and wall time** (`reports/stage3_256_invariance.json`; same harness, baseline the stage-2c release build `30d15b77`, one
thread, 300 iterations, median of 3 alternating runs; objective trace, fitted model and every order's solve / step / Newton / setup counts
bit-identical; `just check` and the seven ODE oracle examples pass). The `lbfgs` rows are unchanged because its adjoint path takes
almost no first-order solves (1% of solve time):

| case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 3.91 | 3.90 | -0.2% |
| warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 8.99 | 7.99 | -11.1% |
| mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 11.00 | 10.99 | -0.0% |
| mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 13.94 | 12.22 | -12.3% |

Cumulative against the pre-#256 build `27727328`: warfarin `lbfgs` 6.58 s to 3.90 s (-41%), `rtr` 14.58 s to 7.99 s (-45%);
`mm_oral_ode` `lbfgs` 22.53 s to 10.99 s (-51%), `rtr` 23.28 s to 12.22 s (-48%).

**Where the first-order tape time goes now** (`rtr`; shares of the tape passes, and the tape passes' share of the first-order solve's samples):

| case | build | tape share of first-order solve | rhs | jac | sens (one call per coordinate) | sens (batched columns) |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | before | 64% | 10% | 47% | 43% | 0% |
| warfarin_ode_laplace | after | 77% | 10% | 72% | 0% | 17% |
| mm_oral_ode | before | 64% | 10% | 46% | 44% | 0% |
| mm_oral_ode | after | 75% | 16% | 68% | 0% | 15% |

![first-order tape passes by closure](stage3_256_closures.png)

**Self-time families and solve-time shares** (`reports/profile_*_stage3_256_*.json` against the stage-2c reports): the first-order
share of solve time under `rtr` fell from 27% to 18% (warfarin) and 35% to 25% (`mm_oral_ode`).

| case | optimizer | build | jet tensor indexing/products | tape execution | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | before | 22% | 42% | 3% | 8% | 24% | 13 / 1 / 52 / 34 |
| warfarin_ode_laplace | lbfgs | after | 26% | 39% | 14% | 2% | 19% | 14 / 1 / 45 / 40 |
| warfarin_ode_laplace | rtr | before | 31% | 23% | 10% | 7% | 29% | 3 / 27 / 28 / 42 |
| warfarin_ode_laplace | rtr | after | 36% | 23% | 6% | 6% | 28% | 4 / 18 / 30 / 48 |
| mm_oral_ode | lbfgs | before | 20% | 32% | 8% | 12% | 28% | 18 / 1 / 52 / 30 |
| mm_oral_ode | lbfgs | after | 19% | 34% | 8% | 10% | 28% | 17 / 0 / 53 / 29 |
| mm_oral_ode | rtr | before | 25% | 19% | 7% | 10% | 39% | 4 / 35 / 23 / 38 |
| mm_oral_ode | rtr | after | 29% | 20% | 8% | 9% | 34% | 4 / 25 / 26 / 45 |

(The `lbfgs` family percentages move by a few points between profiles with no change to that path; the sampled shares are good to a few points.)
Second-order microseconds per step are unchanged by this stage (2.9x, 4.4x, 1.9x and 2.5x FeRx's, within the estimate's noise).

![stage 3 wall, self-time families and second-order us per step](stage3_256.png)

* **What is left in the first-order solve is the `jac` closure**: 68-72% of its tape passes. diffsol's BDF with sensitivities evaluates
  the sensitivity right-hand side `J s_i + S_i` for each of the `d` sensitivity columns (`SensRhs::call_inplace`, which calls the `jac`
  closure's `jac_mul_inplace`), and each Newton iteration and error estimate evaluates it again. Those `s_i` are arbitrary vectors, not
  unit vectors, so the state-keyed cache does not apply, and diffsol hands them over one at a time.
* **Not done, and why** (each is a decision for the user, not folded in):
  * a stack-resident first-order carrier (`SecondOrderFixed` for width 0, 1 and `d`) for the remaining passes: bit-identical, but
    only the tape-pass fraction of an 18-25% share moves, so a few percent of wall at most;
  * computing `J . s_k` from the dense `n x n` Jacobian (`n` unit-vector passes per state, then a matrix-vector product): far fewer
    passes, but it is not the arithmetic the jet performs, so it changes bits, and it needs tolerance evidence like gate B (built and
    measured in section 5.11);
  * a recorded tangent tape (replay the linear tangent propagation per `s_k` after one value pass): bit-identical in principle, large to build.


### 5.11 Gate D, stage 4: the Jacobian-vector products from a dense Jacobian (issue #256)

Section 5.10 ended with the `jac` closure as 68-72% of the first-order solve's tape passes. diffsol's BDF with sensitivities evaluates
the sensitivity right-hand side `J s_i + S_i` for each of the `d` columns (`SensRhs::call_inplace`, `diffsol-0.16.2/src/ode_equations/sens_equations.rs`),
and `J s_i` goes through the `jac` closure at the current state with an **arbitrary** vector `s_i`: one width-1 tape pass each. This stage asks
what happens if the closure is served from a dense `n x n` Jacobian instead. **Unlike stages 1 to 3 this changes bits**: a tape pass propagates
the tangent `s_i` through the expression graph, a dense product sums `J[i][k] s[k]` in column order, and the two round differently. So the
evidence is a tolerance (the style of section 5.2), not the bitwise harness, and the result is a **decision for the user (gate E)**.

**Upper bound first** (`reports/first_order_jac_call_counts.json`, `experiments/jac_call_counts.patch`: temporary counters in the two first-order
closures, one `rtr` fit each; not in the tree). Per distinct state, warfarin / `mm_oral_ode`:

| | warfarin_ode_laplace | mm_oral_ode |
|---|---|---|
| distinct states | 386,666 | 796,666 |
| `sens` calls per state | 6.0 | 6.0 |
| `jac` calls per state | 6.6 | 6.8 |
| `jac` calls that are a unit vector | 0.5% | 0.5% |
| `jac` state bit-equal to the preceding `sens` state | every one | every one |

Nearly every `jac` call is an arbitrary vector, so the state-keyed cache of stage 3 cannot serve it, and every `jac` state was just seen by the
`sens` call, so **one tape pass of width `n + d`** (state leaves seeded with the unit tangents, parameters seeded as in stage 3) gives both the
Jacobian and the sensitivity columns. Tangent slots do not interact, so the sensitivity columns are the same bits as before. Microbenchmark
(`examples/first_order_jac_bench.rs`, `reports/first_order_jac_bench_*.json`; unit-vector columns, the fused Jacobian and the fused sensitivity
columns are asserted bitwise equal to the separate passes before timing), `n = 2`, `d = 6`, per distinct state:

| case | `d` width-1 JVP passes (ns) | width-`d` sens pass (ns) | today per state (ns) | fused pass + `d` matvecs (ns) | speedup | max relative difference dense vs tape `J s` |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 1,969 | 381 | 2,350 | 398 | 5.9x | 2.6e-17 |
| mm_oral_ode | 1,573 | 309 | 1,882 | 322 | 5.8x | 2.0e-16 |

Measured `jac` share (section 5.10) times that ratio predicts at most about 9% (warfarin) and 13% (`mm_oral_ode`) of `rtr` solve time, and nothing
for `lbfgs`, whose adjoint path takes about 1% first-order solves. That cleared the 5% go bar set in the plan.

**The change** (`FirstOrderSensColumns::try_jvp`, `ode.rs`, landed; the diff against `6e3be3fe` is kept as `experiments/dense_jacobian.patch`; same exclusions as stage 3: no `Smooth` covariates, no transit dosing): the cache holds the
dense Jacobian beside the sensitivity columns, filled by the one wide pass. A unit `v = e_k` is column `k`, which is bit for bit what the width-1 pass
returns; any other finite `v` is the dense product; a non-finite `v`, a non-finite Jacobian entry or a failed pass falls back to the unchanged tape
code. `rhs` is untouched. Test: `first_order_dense_jacobian_jvp_matches_the_tape` (unit columns bitwise, arbitrary directions within 1e-13 relative,
NaN and infinite directions declined, on a two-compartment model); `just check` and the seven ODE oracle examples pass.

**Evidence** (`reports/dense_jacobian_256.json`, `scripts/generic_ode_dense_jacobian_256.py`; baseline the stage 3 release build `6e3be3fe`, one thread,
300 iterations, median of 3 alternating runs). Objective shift is new minus baseline in nats; parameter deviation is the largest relative deviation of
any numeric leaf of the fitted model; the last three columns are the noise reference, the baseline binary at `--generic-ode-rtol 1e-9` (one fit) against
itself at the default 1e-8. The dashed line in the plot is gate C's 3e-6 objective bound (section 5.2); a zero shift is drawn at the 1e-16 floor.

| case | optimizer | baseline s | now s | change | iterations (base / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. | rtol 1e-9 per-iteration diff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.99 | 3.95 | -1.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 | 1.8e-03 |
| warfarin_ode_laplace | rtr | 8.06 | 7.31 | -9.3% | 28 / 28 | +4.1e-13 | 2.9e-11 | 5.4e-06 | -2.5e-08 | 6.4e-08 | 4.8e-05 |
| mm_oral_ode | lbfgs | 10.99 | 10.96 | -0.3% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 | 2.6e-02 |
| mm_oral_ode | rtr | 11.97 | 10.55 | -11.9% | 21 / 21 | +2.2e-13 | 2.0e-10 | 4.5e-07 | +3.1e-07 | 1.4e-06 | 1.9e-04 |

![dense Jacobian: wall time and the optimum](dense_jacobian_256.png)

* **Wall: `rtr` -9.3% (warfarin, 8.06 to 7.31 s) and -11.9% (`mm_oral_ode`, 11.97 to 10.55 s), against a ceiling of about -9% and -12%.** `lbfgs` is
  unchanged (-1.0% and -0.3%), as predicted. Cumulative against the pre-#256 build `27727328` (6.58, 14.58, 22.53, 23.28 s): warfarin `lbfgs` 3.95 s (-40%),
  `rtr` 7.31 s (-50%); `mm_oral_ode` `lbfgs` 10.96 s (-51%), `rtr` 10.55 s (-55%). The stage 3 build measured 7.99 and 12.22 s in its own run, so the
  baseline column here moves a few percent between sessions (the machine's), which the within-session comparison does not.
* **The optimum does not move.** Final objective shift 4e-13 and 2e-13 nats, largest parameter deviation 2.9e-11 and 2.0e-10, the same iteration counts (28 and 21).
  The `lbfgs` fits have an identical objective trace and identical parameters (its objective comes from the adjoint; the few first-order solves it takes shift by a step or two).
* **The path moves a little, and that is the honest cost.** The largest per-iteration objective difference under `rtr` is 5.4e-6 (warfarin) and 4.5e-7
  (`mm_oral_ode`) nats, and the solver counts shift by a few steps. 5.4e-6 is above gate C's 3e-6 bound, which was set on the final objective, not on an
  intermediate iterate; set against the same quantity for a ten times tighter `rtol` (4.8e-5 and 1.9e-4), it is 9x and 420x smaller.

Solver counts per order, `[solves, steps, Newton iterations, linear-solver setups]`, baseline then now:

| case | optimizer | order | baseline | now |
|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | value | [3820, 1351146, 1590391, 115859] | [3820, 1351146, 1590391, 115859] |
| warfarin_ode_laplace | lbfgs | first | [10, 4318, 33552, 389] | [10, 4320, 33544, 383] |
| warfarin_ode_laplace | lbfgs | second | [2872, 552319, 1508, 159] | [2872, 552319, 1508, 159] |
| warfarin_ode_laplace | lbfgs | higher | [370, 173270, 256763, 21045] | [370, 173270, 256763, 21045] |
| warfarin_ode_laplace | rtr | value | [1928, 686458, 808601, 59368] | [1926, 685646, 807666, 59307] |
| warfarin_ode_laplace | rtr | first | [880, 382827, 2974299, 34668] | [880, 382787, 2972932, 34480] |
| warfarin_ode_laplace | rtr | second | [2582, 497658, 0, 0] | [2581, 497407, 0, 0] |
| warfarin_ode_laplace | rtr | higher | [290, 150439, 232217, 20662] | [290, 150490, 232206, 20648] |
| mm_oral_ode | lbfgs | value | [8906, 4224303, 5193620, 338322] | [8906, 4224303, 5193620, 338322] |
| mm_oral_ode | lbfgs | first | [20, 11776, 94280, 870] | [20, 11776, 94280, 870] |
| mm_oral_ode | lbfgs | second | [7068, 2326473, 51363, 5426] | [7068, 2326473, 51363, 5426] |
| mm_oral_ode | lbfgs | higher | [920, 576273, 790068, 59282] | [920, 576273, 790068, 59282] |
| mm_oral_ode | rtr | value | [3794, 1758546, 2157340, 138479] | [3794, 1758544, 2157325, 138472] |
| mm_oral_ode | rtr | first | [1340, 792850, 6353566, 58896] | [1340, 792850, 6353568, 58896] |
| mm_oral_ode | rtr | second | [4233, 941197, 0, 0] | [4233, 941197, 0, 0] |
| mm_oral_ode | rtr | higher | [440, 325467, 465852, 41614] | [440, 325449, 465869, 41694] |

**Where the first-order tape time goes now** (`reports/first_order_closures_stage4_256.json`, `rtr`; shares of the tape passes and the tape passes' share of
the first-order solve; first-order share of solve time from `reports/profile_*_stage4_256_rtr.json`):

| case | build | tape share of first-order solve | rhs | jac | sens (batched columns) | first-order share of `rtr` solve time |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | stage 3 | 77% | 10% | 72% | 17% | 18% |
| mm_oral_ode | stage 3 | 75% | 16% | 68% | 15% | 25% |
| warfarin_ode_laplace | stage 4 | 48% | 57% | 0% | 43% | 8% |
| mm_oral_ode | stage 4 | 48% | 59% | 0% | 41% | 12% |

![first-order tape passes by closure](dense_jacobian_256_closures.png)

The `jac` closure's tape passes are gone from the profile (in the microbenchmark the Jacobian costs 13-17 ns beyond the sensitivity pass, and each dense product a few ns), and the first-order solve
fell from 18% to 8% (warfarin) and from 25% to 12% (`mm_oral_ode`) of `rtr` solve time. What is left of it is `rhs` and the batched `sens`/Jacobian pass, and
diffsol's own step, Newton and LU work.

**Not covered, so the claim stays narrow**: two benchmark cases at their starting points, one `rtr` and one `lbfgs` configuration each; the #250
perturbed-point cells; `Smooth`-covariate and transit models (excluded, unchanged); one fit for the noise reference. The dense product's rounding
difference is about 1e-16 relative per call; why a fit this long does not amplify it into the optimum is shown here, not proved.

**Gate E, decided: landed as the default.** It is the only stage of gate D that gives up bit-identity with the previous build, so the choice was
the user's (options were land, keep only `experiments/dense_jacobian.patch`, or drop); they chose to land it. The patch stays as the diff against `6e3be3fe`.

### 5.12 Gate C: the derivative-slot tolerance as a relative factor (issue #256)

Short version: landed at factor **100** (derivative atol 1e-8), after the first choice, 1e3, failed `initial_state_error_table` against the independent oracle (below).
The user chose 1e3 from the fit-level evidence, then chose to measure 1e2 when the oracle table showed it ~10x less accurate.

Section 5.2 loosened the absolute tolerance of the derivative slots of the second- and higher-order state to 1e-6 through an environment
variable and measured -24% to -31% of `rtr` wall time. This stage puts it in the tree as `GenericOdeTolerances::deriv_atol_factor`
(`--generic-ode-deriv-atol-factor`), re-measures it on the current build, and lands a default. The derivative slots of the second- and
higher-order solves (offset != 0 of each compartment chunk, `augmented_atol` in `ode.rs`) get an absolute tolerance of `factor x atol`; the value
slots keep `atol` and `rtol` is untouched. The first-order sensitivity solves, the value-only solves and the adjoint are unchanged.

**It is relative to `atol` on purpose.** An absolute 1e-6 would act as a floor: a user who tightens `atol` to 1e-12 would still get 1e-6 on every derivative
slot, and `rtol` would only govern derivative slots larger than about `1e-6 / rtol` = 100. As a factor, tightening or loosening `atol` moves the derivative
slots with it, and `factor = 1` reproduces the uniform vector of every earlier build bit for bit (identity table below). One caveat stays: `rtol` governs a derivative
slot only where its magnitude exceeds `factor x atol / rtol` (1e-8 / 1e-8 = 1 at the defaults, 10 at factor 1e3), and diffsol chooses each step from one error norm over every slot, so
loosening the derivative weights also lets the value slots take larger steps. That is why the shift against a tight reference is the evidence below, not the slot split.

![derivative atol factor](deriv_atol_default_256.png)

**Factor against factor 1** (`reports/deriv_atol_default_256.json`; one thread, 300 iterations; wall is the median of 3 alternating runs at the benchmark start and one run at the
perturbed start, which moves every fixed parameter off the benchmark values; the last two columns are the same quantities for `--generic-ode-rtol 1e-9` against 1e-8 at factor 1)

| case | start | optimizer | factor (deriv. atol) | wall s | vs factor 1 | iterations (ref / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 (1e-10) | 7.34 | +0.0% | 28 / 28 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 1000 (1e-07) | 5.36 | -26.9% | 28 / 28 | -3.5e-07 | 1.8e-07 | 1.9e-03 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 10000 (1e-06) | 4.89 | -33.4% | 28 / 28 | -1.5e-06 | 7.6e-07 | 1.6e-03 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 (1e-10) | 3.93 | +0.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1000 (1e-07) | 2.93 | -25.5% | 37 / 35 | -2.3e-07 | 1.8e-04 | 8.6e-03 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 10000 (1e-06) | 2.71 | -31.0% | 37 / 34 | -1.5e-07 | 1.6e-04 | 3.5e-02 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 (1e-10) | 10.61 | +0.0% | 42 / 42 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1000 (1e-07) | 7.91 | -25.4% | 42 / 42 | -3.5e-07 | 1.7e-07 | 5.9e-03 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 10000 (1e-06) | 7.07 | -33.3% | 42 / 42 | -1.5e-06 | 7.6e-07 | 1.1e-02 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 (1e-10) | 3.91 | +0.0% | 36 / 36 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1000 (1e-07) | 3.35 | -14.4% | 36 / 42 | -1.4e-06 | 6.0e-04 | 1.2e-01 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 10000 (1e-06) | 2.76 | -29.4% | 36 / 33 | -6.8e-07 | 1.4e-03 | 3.1e+00 | -5.2e-07 | 6.8e-04 |
| mm_oral_ode | init_eta0 | rtr | 1 (1e-10) | 10.71 | +0.0% | 21 / 21 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 1000 (1e-07) | 7.90 | -26.3% | 21 / 21 | +1.7e-06 | 7.5e-06 | 1.7e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 10000 (1e-06) | 7.13 | -33.5% | 21 / 21 | +4.8e-07 | 7.2e-06 | 7.5e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | lbfgs | 1 (1e-10) | 11.50 | +0.0% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 1000 (1e-07) | 8.36 | -27.3% | 46 / 36 | +2.4e-05 | 7.3e-04 | 3.2e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 10000 (1e-06) | 8.33 | -27.5% | 46 / 39 | +7.8e-05 | 9.1e-04 | 1.1e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | perturbed_eta0 | rtr | 1 (1e-10) | 10.84 | +0.0% | 22 / 22 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 1000 (1e-07) | 7.78 | -28.2% | 22 / 22 | +1.7e-06 | 7.5e-06 | 1.3e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 10000 (1e-06) | 7.12 | -34.3% | 22 / 22 | +4.8e-07 | 7.2e-06 | 1.0e-03 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 (1e-10) | 11.12 | +0.0% | 50 / 50 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1000 (1e-07) | 9.29 | -16.4% | 50 / 51 | +3.2e-05 | 3.6e-04 | 7.7e-03 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 10000 (1e-06) | 7.88 | -29.1% | 50 / 42 | +2.9e-05 | 1.3e-03 | 7.5e-02 | -2.0e-05 | 5.8e-04 |

![objective shift against a tight reference](deriv_atol_default_256_convergence.png)

Convergence, `rtr`, benchmark point, shift against a fit at rtol 1e-11 / atol 1e-13 (factor 1):

| case | rtol | atol | factor | objective shift (nats) | max param. dev. | wall s |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 1e-08 | 1e-10 | 1 | +2.62e-08 | 6.5e-08 | 7.5 |
| warfarin_ode_laplace | 1e-08 | 1e-10 | 10000 | -1.51e-06 | 6.9e-07 | 4.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 1 | -5.61e-09 | 1.4e-09 | 9.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 10000 | -3.94e-08 | 1.5e-07 | 6.7 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 1 | +3.50e-10 | 2.0e-10 | 13.6 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 10000 | -1.49e-08 | 8.4e-09 | 8.8 |
| mm_oral_ode | 1e-08 | 1e-10 | 1 | -2.98e-07 | 1.5e-06 | 10.7 |
| mm_oral_ode | 1e-08 | 1e-10 | 10000 | +1.82e-07 | 5.7e-06 | 7.1 |
| mm_oral_ode | 1e-09 | 1e-11 | 1 | -4.96e-08 | 6.4e-08 | 14.9 |
| mm_oral_ode | 1e-09 | 1e-11 | 10000 | -3.64e-07 | 2.0e-06 | 9.9 |
| mm_oral_ode | 1e-10 | 1e-12 | 1 | -1.36e-09 | 1.3e-08 | 21.6 |
| mm_oral_ode | 1e-10 | 1e-12 | 10000 | +2.90e-09 | 6.4e-08 | 14.1 |

Identity point (factor 1 against the build before the factor):

| case | optimizer | objective trace bitwise | fitted model bitwise | solver counts equal |
|---|---|---|---|---|
| warfarin_ode_laplace | rtr | True | True | True |
| warfarin_ode_laplace | lbfgs | True | True | True |
| mm_oral_ode | rtr | True | True | True |
| mm_oral_ode | lbfgs | True | True | True |

**What the evidence says**

* **Wall, `rtr` (the default optimizer): -25% to -28% at factor 1e3 and -33% to -34% at 1e4**, on both cases and both starts, with the iteration count unchanged (28, 42, 21, 22).
  The second-order steps fall 24-29% and the higher-order steps 32-46% (1e3 to 1e4); the first-order and value solves do not move.
* **Final objective, `rtr`:** at most 1.7e-6 at 1e3 and 1.5e-6 at 1e4, inside gate C's 3e-6. Against the rtol 1e-9 control (-2.5e-8 warfarin, +3.1e-7 `mm_oral_ode`) that is 14x
  and 5.5x at 1e3. The shift is not monotone in the factor: `mm_oral_ode` is +1.7e-6 at 1e3 and +4.8e-7 at 1e4.
* **Parameters, `rtr`:** 1.8e-7 (warfarin) and 7.5e-6 (`mm_oral_ode`) relative at 1e3, 2.8x and 5.4x the rtol 1e-9 control's. At 1e4 warfarin is 7.6e-7, 12x the control's.
* **The iteration path is not close:** the largest per-iteration objective difference is 1.9e-3 and 5.9e-3 at 1e3 on warfarin `rtr` (the control's is 5e-5 and 1e-4, so 37x and 49x), and
  1.7e-4 and 1.3e-4 on `mm_oral_ode` (the control's 1.9e-4 and 1.0e-4, the same size). The fits arrive at the same optimum by a slightly different trajectory, which the
  final objective and iteration counts do not show.
* **No hidden accuracy cap.** Tightening `rtol` and `atol` together, the shift at factor 1e4 against a fit at rtol 1e-11 falls from 1.5e-6 to 3.9e-8 to 1.5e-8 on warfarin and
  from 1.8e-7 to 3.6e-7 to 2.9e-9 on `mm_oral_ode`, with parameters following; it does not plateau near the 1e-6 a fixed floor would leave. It does fall more slowly than factor 1
  on warfarin (3.5e-10 at the tightest). The grid ran at 1e4, the larger of the two candidate factors; 1e3 was not run.
* **`lbfgs` is not a clean reference and does not meet the gate on `mm_oral_ode`:** shifts +2.4e-5 and +3.2e-5 at 1e3 (+7.8e-5, +2.9e-5 at 1e4) against a gate of 3e-6. The rtol 1e-9 control
  moves the same fits by -2.1e-5 and -2.0e-5, so at 1e3 this is the size of that optimizer's own noise (its outer noise-floor stop and a wandering iteration count: 46 to 36, 50 to 51), and the
  1e4 shift is up to 4x the control. Its wall changes (-14% to -27% at 1e3) are partly those changed iteration counts, so they are not claimed as a gain.

**Not covered at the time of this table, so the claim stayed narrow** (the first three are closed in "Closing the gaps" at the end of this section): the #250 per-subject mode-not-converged cells; the convergence grid at the landed factor 100 (it ran at 1e4); the first-order forward directional solves (`solve_ode_*_directional`, which carry derivative slots but are not the second- and higher-order solves the evidence measures). Still not covered: the split of the objective shift between value slots and derivative slots (it needs an engine hook and no result here depends on it); other models and kernels (non-`generic_ode` kernels do not read the setting).

#### Why 1e3 was not landed: the oracle error table

`crates/mantra-engine/tests/initial_state_error_table.rs` compares the default-policy `generic_ode` value, gradient, Hessian and third derivative with an independent oracle
on a baseline + dose + full and partial reset scenario. Its bounds (1e-8, 1e-7, 1e-6, 1e-6) were set about two orders above the errors measured when it was built. The scaled
error against the oracle, by the derivative-atol factor (the default policy patched temporarily for each row; bounds untouched):

| factor (derivative atol) | value | gradient | Hessian | third | inside the bounds? |
|---|---|---|---|---|---|
| 1 (1e-10, every earlier build) | 7.3e-10 | 9.1e-9 | 5.5e-8 | 8.1e-8 | yes |
| 10 | 1.5e-9 | 1.9e-8 | 1.1e-7 | 1.7e-7 | yes |
| 30 | 1.8e-9 | 2.2e-8 | 1.6e-7 | 2.0e-7 | yes |
| **100 (1e-8, landed)** | 3.1e-9 | 3.9e-8 | 2.7e-7 | 3.7e-7 | yes, margin 2.5x or more |
| 300 | 4.6e-9 | 5.8e-8 | 3.5e-7 | 5.5e-7 | yes, margin 1.7x |
| 1000 (1e-7) | 8.5e-9 | **1.06e-7** | 6.7e-7 | **1.02e-6** | **no: gradient fails, third at the bound** |

The errors grow smoothly, about a factor of 10 from factor 1 to 1e3, **including the value slot**: the derivative weights enter the same step-error norm, so a looser derivative
tolerance also loosens the value. This is the answer to whether the factor leaves the user's `rtol`/`atol` alone: it does not entirely, and the size is in this table. The
fit-level evidence (final objective, parameters) did not show it; the oracle check did. 300 also fits the bounds but with about 1.7x margin on the gradient and third-order
checks for 3-4% more wall, so the default is 100 (a judgment; 300 is a smaller step along the same curve, not a different design).

#### The scan at 10, 100 and 300 (the landed factor's fit-level evidence)

![derivative atol factor scan](deriv_atol_scan_256.png)

| case | start | optimizer | factor (deriv. atol) | wall s | vs factor 1 | iterations (ref / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 (1e-10) | 7.32 | +0.0% | 28 / 28 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 10 (1e-09) | 6.61 | -9.7% | 28 / 28 | -6.7e-08 | 2.3e-08 | 2.1e-04 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 100 (1e-08) | 5.88 | -19.7% | 28 / 28 | -5.8e-08 | 5.5e-08 | 6.2e-05 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 300 (3e-08) | 5.65 | -22.8% | 28 / 28 | -1.5e-07 | 6.7e-08 | 2.4e-04 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 (1e-10) | 3.92 | +0.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 10 (1e-09) | 3.65 | -6.9% | 37 / 38 | -1.2e-07 | 2.2e-04 | 7.4e-04 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 100 (1e-08) | 3.31 | -15.6% | 37 / 39 | -1.1e-07 | 2.8e-04 | 1.9e-03 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 300 (3e-08) | 2.91 | -25.8% | 37 / 33 | +4.2e-07 | 1.3e-03 | 3.7e-03 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 (1e-10) | 10.51 | +0.0% | 42 / 42 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 10 (1e-09) | 9.43 | -10.3% | 42 / 42 | -6.7e-08 | 3.7e-08 | 9.7e-04 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 100 (1e-08) | 8.41 | -20.0% | 42 / 42 | -5.8e-08 | 5.5e-08 | 1.2e-04 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 300 (3e-08) | 8.11 | -22.8% | 42 / 42 | -1.5e-07 | 4.0e-08 | 3.3e-05 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 (1e-10) | 3.92 | +0.0% | 36 / 36 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 10 (1e-09) | 3.49 | -10.8% | 36 / 35 | -5.5e-07 | 5.6e-04 | 1.1e-02 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 100 (1e-08) | 3.26 | -16.7% | 36 / 37 | -3.7e-07 | 6.1e-04 | 5.8e-02 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 300 (3e-08) | 3.16 | -19.4% | 36 / 37 | -1.0e-06 | 6.9e-04 | 9.0e-02 | -5.2e-07 | 6.8e-04 |
| mm_oral_ode | init_eta0 | rtr | 1 (1e-10) | 10.61 | +0.0% | 21 / 21 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 10 (1e-09) | 9.52 | -10.2% | 21 / 21 | -6.9e-08 | 3.2e-06 | 1.1e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 100 (1e-08) | 8.52 | -19.7% | 21 / 21 | -5.3e-07 | 1.7e-05 | 4.5e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 300 (3e-08) | 8.08 | -23.8% | 21 / 21 | -1.1e-06 | 1.4e-05 | 9.5e-05 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | lbfgs | 1 (1e-10) | 10.98 | +0.0% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 10 (1e-09) | 9.28 | -15.5% | 46 / 39 | +5.9e-06 | 3.8e-04 | 1.0e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 100 (1e-08) | 9.05 | -17.6% | 46 / 42 | +4.0e-05 | 3.9e-04 | 2.7e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 300 (3e-08) | 8.44 | -23.1% | 46 / 37 | -4.5e-06 | 7.7e-04 | 1.5e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | perturbed_eta0 | rtr | 1 (1e-10) | 10.50 | +0.0% | 22 / 22 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 10 (1e-09) | 9.40 | -10.5% | 22 / 22 | -7.0e-08 | 3.2e-06 | 1.0e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 100 (1e-08) | 8.42 | -19.8% | 22 / 22 | -5.3e-07 | 1.7e-05 | 2.4e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 300 (3e-08) | 7.99 | -24.0% | 22 / 22 | -1.1e-06 | 1.4e-05 | 8.3e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 (1e-10) | 10.92 | +0.0% | 50 / 50 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 10 (1e-09) | 11.02 | +1.0% | 50 / 57 | -3.8e-06 | 4.3e-04 | 2.7e-03 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 100 (1e-08) | 9.78 | -10.4% | 50 / 54 | +1.7e-05 | 3.9e-04 | 7.2e-03 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 300 (3e-08) | 9.45 | -13.4% | 50 / 51 | +3.5e-06 | 8.6e-04 | 2.4e-02 | -2.0e-05 | 5.8e-04 |

* **`rtr` wall at factor 100: -19.7% to -20.0%** on all four cells (-10% at 10, -23% to -24% at 300), iteration counts unchanged.
* **Final objective at 100:** at most 5.3e-7 (`mm_oral_ode`), 6x inside gate C's 3e-6; warfarin -5.8e-8, the size of the rtol 1e-9 control (-2.5e-8).
* **Parameters at 100:** warfarin 5.5e-8 (the control's 6.4e-8); `mm_oral_ode` 1.7e-5 (12x the control's 1.4e-6, the same 1.7e-5 section 5.2 saw at 1e-8, and larger than at 1e3 (7.5e-6): the
  deviation is not monotone in the factor on this case).
* **`lbfgs` is still not a clean reference:** `mm_oral_ode` at 100 shifts +4.0e-5 and +1.7e-5 against the gate's 3e-6, 2x and 1x the rtol 1e-9 control's own -2.1e-5 / -2.0e-5, with iteration counts moving (46 to 42, 50 to 54).
  Its wall changes (-10% to -18%) are partly those counts.
* The identity and convergence tables above are at factors 1 and 1e4. The convergence grid at 100 itself is in "Closing the gaps" below.

* **The higher-order oracle report moves too.** `validation/ode/reports/two_compartment_iv_bolus_higher_order.json` (regenerated by `ode_higher_order_independent_oracle_validation`, exit 0)
  has the largest third-derivative absolute error against the independent oracle at 1.6e-6 where it was 3.0e-7 (5.4x) and the fourth at 5.9e-6 where it was 1.3e-6 (4.4x), the same
  few-fold loss the oracle table above shows for factor 100 at the other orders. The committed file is the regenerated one so this is on record; `occasion_dose_paths_golden.json` was regenerated
  for the same reason (five `generic_ode_bolus` keys, nothing else).

**Cumulative wall** against the pre-#256 build `27727328`'s recorded timings (6.58, 14.58, 22.53, 23.28 s) and the factor-100 default at the benchmark start: warfarin `lbfgs` -50%, warfarin `rtr` -60%, mm `lbfgs` -60%, mm `rtr` -63%. These compare runs from
different sessions on one machine, so the factor's own effect is the within-table column.

**Gate C, decided: landed at factor 100 (derivative atol 1e-8 at the default `atol`).** The options at the first gate were 1e4 (the 1e-6 of section 5.2), 1e3, opt-in only and dropping it; the user chose 1e3, then, when the
oracle table failed at 1e3, chose to measure 1e2 first with the rule "the largest factor whose oracle errors stay inside the existing bounds, else opt-in". 300 satisfies that rule narrowly; 100 was
chosen for the margin (disclosed above). `--generic-ode-deriv-atol-factor 1` restores the previous behaviour exactly, bit for bit (identity table). The 1e3 and 1e4 rows stay in the tables as candidates.

#### Closing the gaps (factor 100)

Three gaps were disclosed when gate C landed. Each is now measured; none changes the default.

**1. The #250 per-subject mode cells and the FeRx fixed-point gates.** `validation/scripts/generic_ode_deriv_atol_250_cells.py` runs the two `generic_ode` FeRx cases
(`warfarin_ode_laplace`, `mm_oral_ode`, 2,148 MANTRA rows) at `MANTRA_ODE_DERIV_ATOL_FACTOR=100` (the default) and `=1` (the identity point; the `ferx_fixed_point` example gained that variable beside
`MANTRA_ODE_RTOL`/`MANTRA_ODE_ATOL`), compares them and the committed rows (taken at the pre-gate-C build), then puts the factor-100 rows in place and runs `summarize_ferx.py` and `verify_ferx_report.py`
against FeRx. Evidence: `reports/deriv_atol_250_cells.json`, `reports/deriv_atol_250_cells_tables.md`.

* `verify_ferx_report.py`: `OK: 61126 rows, 1374 cells, all gates pass, 6 negative controls trip` (the committed report is 1374 cells, 0 failed, six controls trip).
* All 120 `mode_converged` cells (40 warfarin, 80 `mm_oral_ode`, so the eight #250 cells among them, at both `eta_at` settings) converge at factor 100, none changes against factor 1 or the committed rows, and no row is missing.
* Largest shift of a MANTRA row against factor 1 (max of absolute and relative, scaled by max(1, |reference|)): mode eta 2.1e-9 (the #250 change itself moved modes by at most 1.7e-7), subject Laplace term
  1.6e-7 (that change: 1e-8), Hessian 3.3e-7, score 2.7e-7, objective total 1.0e-8, population gradient 8.8e-5 (`mm_oral_ode`; a first derivative of the total objective taken through the fixed-effect chart).
  The subject Laplace term is the one quantity that moved more than the #250 change's own bound did, by 16x; `verify_ferx_report.py` above is the check that it stays inside the FeRx gates.
* `mm_oral_ode` rows at factor 1 equal the committed rows bit for bit. The committed warfarin rows differ from the factor-1 rows by up to 3.4e-6 (Hessian), 5.6e-6 (score) and 5.8e-6 (mode gradient norm), more
  than the factor itself moves them (7.1e-8, 2.0e-8, 4.2e-10), so that drift is not the factor's: it is a change between the commit that generated those rows and this build (not attributed to a stage here; the
  committed report passes the same gates).

**2. The directional first-order solves.** `SolveOrder::Directional` and `ConditionalModeDirectional` telemetry on `rtr` and `lbfgs` fits of both cases, with and without uncertainty (eight fits):
**zero solves**, while the second-order solves run 2,581-7,746 and the higher-order solves 290-1,080 per fit. The solves exist (issue #128/#130 Hessian-vector paths) but no default fit or uncertainty run reaches them, so
leaving their atol uniform changes nothing measurable; nothing was built. If a future path starts calling them, the first-order layout (value at offset 0, `k` tangents after) takes the same `i % chunk_len` rule as `augmented_atol`.

**3. The convergence grid at 100.** Same harness as the 1e4 grid (`generic_ode_deriv_atol_default_256.py --convergence --convergence-factors 1,100,1e4`, `rtr`, benchmark start, `rtol`/`atol` tightened together against a fit at
rtol 1e-11 / atol 1e-13), now with the landed factor beside 1 and 1e4 (`reports/deriv_atol_default_256_f100.json`, `_tables.md`; the same run also re-measures factors 1 and 100 at one repeat).

![convergence at factor 100](deriv_atol_default_256_f100_convergence.png)

| case | rtol | factor 1 shift | factor 100 shift | factor 1e4 shift | factor 100 max param. dev. |
|---|---|---|---|---|---|
| warfarin_ode_laplace | 1e-8 | +2.6e-8 | -3.2e-8 | -1.5e-6 | 1.2e-7 |
| warfarin_ode_laplace | 1e-9 | -5.6e-9 | -6.9e-9 | -3.9e-8 | 8.7e-9 |
| warfarin_ode_laplace | 1e-10 | +3.5e-10 | -3.4e-10 | -1.5e-8 | 2.3e-9 |
| mm_oral_ode | 1e-8 | -3.0e-7 | -8.3e-7 | +1.8e-7 | 1.6e-5 |
| mm_oral_ode | 1e-9 | -5.0e-8 | -7.4e-8 | -3.6e-7 | 1.2e-6 |
| mm_oral_ode | 1e-10 | -1.4e-9 | -3.6e-9 | +2.9e-9 | 1.5e-7 |

* **No plateau at factor 100.** The objective shift falls with the tolerance on both cases: -3.2e-8, -6.9e-9, -3.4e-10 on warfarin (factor 1: 2.6e-8, 5.6e-9, 3.5e-10, so the two coincide at the tightest) and -8.3e-7, -7.4e-8, -3.6e-9 on
  `mm_oral_ode` (about 10x per decade of tolerance, 1.4-2.8x factor 1's at every row). The parameter deviation falls 100x over the grid (1.6e-5 to 1.5e-7). A fixed floor would leave a flat 1e-6; this does not.
* **At the default tolerance factor 100's shift is 3.2e-8 and 8.3e-7 against gate C's 3e-6**, and at the 1e-9 tolerance a user might choose it is 6.9e-9 and 7.4e-8, below the rtol-control noise (2.5e-8, 3.1e-7).
* Factor 1e4 is flat or non-monotone on `mm_oral_ode` (1.8e-7, 3.6e-7, 2.9e-9) and plateau-like on warfarin (3.9e-8 to 1.5e-8 over the last decade), which is the cost the landed factor does not pay.
* The same run re-measures the main table at one repeat: `rtr` wall -19.3% to -19.8% (warfarin) and -19.6% (`mm_oral_ode`) at factor 100, iteration counts unchanged, matching the earlier -19.7% to -20.0%.
  Its `lbfgs` rows repeat the caveat above (`mm_oral_ode` +4.0e-5 and +1.7e-5, iteration counts 46 to 42 and 50 to 54).

**Still not covered:** other models and kernels, and the value/derivative split of the objective shift. Gate C's claim stays "two benchmark cases plus the FeRx `generic_ode` cells", with the oracle error table as the accuracy bound.

### 5.13 Gate A: a cheaper curvature model for `rtr` (issue #256)

Measurement and an experiment first: the closure variants live in `experiments/gate_a_curvature.patch` (selected by environment variables, off by default; it applies to commit 95f6d895, the tree `EXPERIMENT_BIN` was built from, and not to later commits). The user then chose to land `adaptive` as an opt-in policy field (end of this section).

**What the default `rtr` Hessian costs.** `full_gradient_and_hessian` assembles, per subject at the conditional mode, the second-order IFT Hessian of the conditional NLL plus the exact Hessian of `0.5 log|H_i|`.
The log-determinant Hessian is what needs the `GradingPolicy::Hessian` fourth-order jet (`d3` and `d4`, width 310 on warfarin) and `d2_eta_hat`. The log-determinant *gradient* needs `d3` slots with at most one theta index, which the narrow
`GradingPolicy::Gradient` third-order jet (width 112) provides. `rtr_jet_grading_bench` (`crates/mantra-api/examples`, `reports/rtr_jet_grading_*.json`; one thread, best of 3, at each subject's converged mode at the benchmark start point) times both:

| case | subjects | second-order joint pass (all subjects) | Gradient-graded third-order jet | Hessian-graded fourth-order jet | ratio |
|---|---|---|---|---|---|
| warfarin_ode_laplace | 10 | 4 ms | 31 ms | 116 ms | 3.7x |
| mm_oral_ode | 20 | 6 ms | 58 ms | 200 ms | 3.5x |

At HEAD the default `rtr` fit is 5.8 s (warfarin, 28 iterations, 290 higher-order solves) and 8.4 s (`mm_oral_ode`, 21 iterations, 440), so the fourth-order jets alone are about 3.4 s and 4.4 s of those (29 and 22 closure evaluations at the bench's per-evaluation times), more than half. That bounds what dropping the
`d4` term can save per iteration; whether the iteration count survives is what the fits below measure. The 880 / 1,340 first-order solves of 5.6 do **not** come from the mode search or the closure: a cold-start search plus one closure per subject made zero first-order solves in the bench.
They are made elsewhere in the outer iteration; the Fisher metric (`assemble_metric`) is the remaining caller by elimination, which was read in the code but not traced with a call count. It is a separate lever, untouched here.

**Variants** (the log-determinant *gradient* is the same formula in all of them, agreeing across the two jets to the solver tolerance, not bit for bit):

* `excluded`: drop `0.5 d2 log|H_i|`, build the Gradient-graded jet only. The Newton model is then the profiled conditional-NLL Hessian.
* `adaptive`: start from `excluded`; after three consecutive accepted steps whose exact gradient change the Hessian predicts to worse than 10% (`||y - 0.5 (H_k + H_k+1) s|| / ||y||`, free since both Hessians and gradients are in hand), recompute the exact Hessian at that point and use it for the rest of the fit.
  The 10% and three steps were read off an exploratory mismatch trace (scratch, not committed): the last steps of the exact-Hessian fits that converge are mostly under 0.01 (a few end at 0.06-0.17), the fits `excluded` stalls on end at 0.14-0.64, and the two `generic_ode` cases end under 0.07 (early iterations reach 0.25 and 0.61).
* `excluded_sr1`: `excluded` plus a symmetric-rank-one correction learned from the exact gradient differences (the repair that worked for `LogDetCurvature::Secant` in the IOV joint fitter). A negative result, below.
* A `trace_product` variant (keep `-0.5 tr(X_b X_a)`, drop only `0.5 tr(H^-1 d2G)`) was tried on the two `generic_ode` cases in single runs and dropped: 46 iterations and 4.23 s on warfarin (28 and 5.92 s at HEAD), 23 iterations and 5.77 s on `mm_oral_ode`, never better than `excluded`. It is in the patch but not in the harness.

`generic_ode_rtr_curvature_256.py` runs every FeRx-comparison case that `rtr` can fit, at start points 0 and 2 (points 1 and 3 repeated them in the exploratory sweep, identical iteration counts on every case), `rtr`, one thread, 300 iterations, no uncertainty.
The two `generic_ode` cases are timed 3 times alternating, the rest once, so the small cases' wall times are noise-level. `exact` is the experiment binary with the switches off.

![rtr curvature](rtr_curvature_256.png)

(full per-case table: `reports/rtr_curvature_256_tables.md`, data `reports/rtr_curvature_256.json`)

| subset | variant | converged | wall s | iterations |
|---|---|---|---|---|
| generic_ode (4 fits) | HEAD | 4 / 4 | 31.9 | 113 |
| | exact (switches off) | 4 / 4 | 31.8 | 113 |
| | excluded | 4 / 4 | 19.5 | 114 |
| | adaptive | 4 / 4 | 19.5 | 114 |
| | excluded + SR1 | 4 / 4 | 32.0 | 253 |
| | landed `--rtr-curvature adaptive` | 4 / 4 | 19.4 | 114 |
| all fitted (41 fits) | HEAD | 39 / 41 | 134.6 | 1,517 |
| | exact | 39 / 41 | 133.7 | 1,517 |
| | excluded | 35 / 41 | 96.6 | 2,410 |
| | adaptive | 38 / 40 | 97.1 | 1,398 |
| | excluded + SR1 | 34 / 41 | 113.5 | 3,118 |
| | landed `--rtr-curvature adaptive` | 38 / 40 | 97.0 | 1,398 |

**Findings.**

* **The switches-off build is HEAD:** the `exact` objective trace equals HEAD's bit for bit on all 41 fitted pairs.
* **On the two `generic_ode` cases `excluded` is a clean win:** -39% wall (31.8 to 19.5 s; warfarin 5.85 to 3.47 s and 8.47 to 4.85 s, `mm_oral_ode` 8.77 to 5.57 s and 8.74 to 5.56 s), +1 iteration in 113, same optimum (final objective within 1.5e-8, largest relative parameter deviation 2.2e-5, the size solver noise already makes: 5.2). It never triggers the `adaptive` switch there, so `adaptive` is the same fit.
* **`excluded` is not safe in general:** on analytic kernels it fails to converge where `exact` does (`dose_rate_mixed` 0 of 2 starts, 300 iterations of a linear tail; `oral_with_lagtime_additive` 1 of 2; `warfarin_ss_prehistory` 0 of 2 against 1 of 2) and costs up to 12x the iterations on several others (2-5x on `oral_with_lagtime_additive`, `pkpd_two_endpoint`, `warfarin_addl`). 4 of the 39 pairs `exact` converges are lost: 35 of 39. That is the same linear tail `LogDetCurvature::Excluded` showed in the IOV fitter.
* **`adaptive` recovers all but one:** it converges on 38 of the 39 pairs `exact` converges, with iteration counts within a few of `exact`'s (the sub-second cases' wall times are noise-level; `warfarin_ss_prehistory` is below). Across the fitted pairs where it converges the objective is within 7.4e-7 of `exact`'s (gate C's bound was 3e-6; largest relative parameter deviation 2.2e-5). It keeps `excluded`'s wall win only where it never switches (24 of 41 fits did not); on `two_cpt_oral_cov` it switches at iteration 7 and 4 and saves 24% and 18% where `excluded` saves 73% and 78% (4.09 s and 5.29 s against 15.3 s and 24.4 s, at 25 and 41 iterations against 15 and 25), so the trigger is conservative.
* **`adaptive` is not equivalent to `exact`: `warfarin_ss_prehistory`.** Start 2 converges under `exact` (56 iterations) and **errors** under `adaptive` (a matrix not numerically positive definite); start 0 fails under both but ends at a different, worse objective (197.0 against 193.5). The cheap phase's accepted steps change the path, and this is a case `exact` itself converges on only one start of two. It is the one disclosed loss.
* **SR1 does not repair it:** 253 against 113 iterations on the `generic_ode` cases and 3,118 against 1,517 overall, 34 of 41 converged. Dropped.
* `oral_with_lagtime` start 2 does not converge under any variant (it does not at HEAD); start 0 errors for every variant (subject 10's log-determinant matrix is not positive definite at the start).
* Not fitted by `rtr` here, same error for every variant: the three small-sample cases (more Omega parameters than subjects) and the IOV cases (occasion models take another path).

**What this does and does not establish.** `excluded` / `adaptive` save about 40% of `rtr` wall on the two `generic_ode` benchmark cases at a fixed optimum. Neither is shown safe as a default: `adaptive` loses one convergence out of 39 on the analytic kernels,
the `generic_ode` evidence is two models at two starts each, and the experiment is a global switch (`static` plus environment variables, permanent once flipped for the process) that a landing would replace by a per-fit policy field. Not tested: other `generic_ode` models (a lag or rate-limited
absorption model is the analogue of `dose_rate_mixed`, where `excluded` fails), `lbfgs` and `fisher`/`natural-gradient` (they do not use this Hessian), uncertainty runs (the patch changes the closure every caller shares, and the harness passes `--no-uncertainty`, so the reported Hessian would need its own exact path), and a larger sample of starts.
**Decision (the user's): `adaptive` lands as an opt-in policy field; `exact` stays the default** (below). Making it the default for `generic_ode` would need the untested cases above first.

#### Landed: `RuntimePolicy::rtr_curvature` (issue #256)

* `RuntimePolicy::rtr_curvature: RtrCurvature { Exact (default), Adaptive }`, CLI `mantra fit --rtr-curvature exact|adaptive`. Omitted from a serialized policy when `Exact`, so every existing policy document and hash is unchanged.
  The switch is per fit and local to `rtr`'s loop: it sets the internal, never-serialized `RuntimePolicy::logdet_hessian = LogDetHessianModel::Excluded` on a private copy of the policy for the Hessian it builds, then `Exact` after the switch. Mode searches,
  the objective, the final evaluation and reported uncertainty see the caller's policy, so reported uncertainty always uses the exact Hessian (the patch's global static is gone).
* Rejected, not ignored: any optimizer other than `rtr`, the `implicit-adjoint` backend, `eta_predictor` and `population_mixture` (nothing there would read it).
* A fit with `adaptive` says which curvature it ended on in `boundary_diagnostics` (`rtr_curvature = adaptive: ... used from iteration N on`, or that the cheap Hessian was used throughout).
* Evidence, same harness with the landed binary (`LANDED_BIN`): the flag absent equals HEAD's objective trace bit for bit on **41 of 41** fitted pairs, and `--rtr-curvature adaptive` reproduces the patch's `adaptive` on every one of the 41 (same iteration count, convergence and switch iteration), including the one disclosed loss.
* Tests: `excluded_logdet_hessian_keeps_the_gradient_and_drops_exactly_the_logdet_curvature` (the gradient agrees to the solver tolerance, the Hessian is exactly the profiled conditional-NLL Hessian, and the dropped term is non-negligible on both fixtures, so the test can tell the models apart),
  `gradient_change_mismatch_measures_the_unexplained_share_of_the_gradient_change`, `the_cheap_curvature_monitor_needs_three_consecutive_mispredictions`, `rtr_adaptive_curvature_reaches_the_exact_optimum_and_reports_its_phase`, `rtr_adaptive_curvature_is_rejected_where_nothing_would_read_it`, and the policy serialization test.
  The fit-level test cannot show the cheap Hessian was used (on that fixture the first steps are trust-region-boundary steps that do not depend on the Hessian, and the fit switches at iteration 2); the closure test does.
* The gradient is not bit-identical across the two jets: the Gradient-graded and Hessian-graded jets have different widths, so the adaptive stepper's shared error norm picks different steps and the gradients agree to the solver tolerance (4e-10 relative in the closure test). Only `exact` is bit-identical to HEAD.

### 5.14 Where the gap to FeRx is now (issue #256, after gate A)

Measurement only. `generic_ode_gap_now_256.py` (one thread, each arm alone and alternating, median of 3, process wall for both tools, `reports/gap_now_256.json`):

| case | arm | median wall (s) | x FeRx | iterations | solves by order |
|---|---|---|---|---|---|
| warfarin_ode_laplace | `rtr` (exact, default) | 5.83 | 2.50 | 28 | value 1,926, first 880, second 2,581, higher 290 |
| | `rtr --rtr-curvature adaptive` | 3.42 | 1.47 | 30 | value 2,263, first 880, second 2,677, higher 290 |
| | `lbfgs` (`auto` = adjoint) | 3.28 | 1.41 | 39 | value 3,673, first 10, second 2,925, higher 390 |
| | FeRx `nlopt_lbfgs` | 2.33 | 1.00 | 48 | |
| mm_oral_ode | `rtr` (exact, default) | 8.46 | 2.40 | 21 | value 3,794, first 1,340, second 4,233, higher 440 |
| | `rtr --rtr-curvature adaptive` | 5.34 | 1.52 | 21 | value 3,830, first 1,340, second 4,248, higher 440 |
| | `lbfgs` (`auto` = adjoint) | 9.06 | 2.57 | 42 | value 8,323, first 20, second 6,606, higher 840 |
| | FeRx `nlopt_lbfgs` | 3.52 | 1.00 | 34 | |

All MANTRA arms converge. At the start of the #256 research the default `rtr` path was about 27x (warfarin) and 23x (`mm_oral_ode`) FeRx's time (section 4's table, 61.9 and 80.1 s before #254); it is now 2.5x and 2.4x, 1.5x with `adaptive`. The `lbfgs` arm is 1.4x on warfarin and 2.6x on `mm_oral_ode`
(its 6,606 second-order and 840 higher-order solves are the cost there). FeRx does not do the exact computation (section 4: no third-order sensitivity, a finite-difference log-determinant gradient with about 1e-4 relative noise, a quasi-Newton outer optimizer), so the remaining gap is partly a different, cheaper problem rather than a slower implementation of the same one.

**Where the time goes in the `adaptive` arm** (`reports/profile_*_post256_adaptive_rtr.json`, sampled over the first 4 s of the fit, 512 and 818 samples, so good to several points): solve time by order, warfarin / `mm_oral_ode`: second 52% / 45%, higher 21% / 21%, first 17% / 23%, value 11% / 10%.
Self time by family: tape execution 38% / 30%, other 30% / 39%, jet products 10% / 11%, solver and linear algebra 15% / 10%, allocation 7% / 11%. (`lbfgs` + adjoint for comparison, `_post256_gateA_lbfgs.json`: second 47% / 61%, higher 39% / 17%, value 13% / 22%.)

**Which stage makes the solves** (`rtr_stage_solves_bench`, `reports/rtr_stage_solves_*.json`; each stage entered at every subject's converged mode, solves per subject):

| stage | first | second | higher |
|---|---|---|---|
| warm population evaluation | | 1 | |
| Laplace closure (gradient and Hessian) | | 2 | 1 |
| metric: fixed-effect eta-zero | 1 | | |
| metric: Omega | 1 | 1 | |
| metric: residual | 1 | 1 | |

The 880 / 1,340 first-order solves of the `rtr` fits are therefore the three metric blocks (one per subject each: 88 per subject over the 28 iterations of the exact warfarin fit, about three per accepted point; the one solve over three per point was not traced), which settles the attribution left open in 5.13. Entered at a converged mode, a warm evaluation costs one second-order solve per subject,
which is what finding out that the mode is converged costs; the closure, the Omega metric and the residual metric each make one more (the closure's second is the joint pass it needs), so about **three of the four second-order solves per subject at each accepted point re-check a mode the
trial evaluation just converged**. That is an inference from the counts, not yet confirmed by changing the code. The Omega and residual metrics also linearize at the same point (each subject's conditional mode) and each pay a first-order solve.

**Upper bounds, not measurements.** On the `adaptive` arm the fits make about 8.9 second-order solves per subject per outer iteration (2,677 over 30 iterations and 10 subjects on warfarin). Removing the three re-checks takes a third of them: second-order is 45-52% of solve time, so about 15-18% of solve time.
Sharing one first-order solve between the Omega and residual metrics takes a third of the first-order solves (17-23% of solve time): 6-8%, more if the residual block needs only predictions. Together roughly 20-25% of solve time, which would move `adaptive` from 1.5x toward 1.2x and the default `rtr` from 2.5x toward 2.0x of FeRx.
Both are bit-identical in principle (the same modes, the same solves, fewer repeats), which a fit trace comparison would check.

**Candidates, by expected gain and risk:**

1. **Hand the converged modes to the closure and the metric blocks** (the re-checks above) and share the Omega/residual first-order solve. Bit-identical in principle; roughly 15-25% of solve time. The API change is an optional modes argument on the closure and the three metric functions.
2. **Gate B, a finite-difference third-order term** (the higher-order solves are 21% of the `adaptive` arm and 17-39% of `lbfgs`): changes the objective's gradient by FeRx's documented ~1e-4 noise; the user's decision. Measured in 5.16: not built.
3. **The jet right-hand sides** (tape execution is 30-38% of self time): slot-indexed leaves, `compose_scalar_owned`, a stack-resident first-order carrier. Bit-identical, each a few percent at most. Landed in 5.17 (two of three; -3% exact, -5% `adaptive`).
4. **The `lbfgs` + adjoint arm on `mm_oral_ode`** (2.6x, 6,606 second-order solves): the number of second-order solves per outer iteration there is the lever, not the curvature model.

### 5.15 The converged modes handed to the closure and the metric blocks (issue #256)

Candidate 1 of 5.14, landed. `SubjectModeCache::set_verified_modes` opens a scope around `rtr`'s closure and metric assembly at each accepted point: every subject whose search ended on its gradient criterion (`converged`, not `stopped_at_noise_floor`) is recorded
as a mode those calls may take as given. Inside the scope the Laplace closure skips the second-order solve that only re-checked the mode, the Omega and residual metric blocks do the same, and the two blocks share one linearization (one first-order solve per subject instead of two).
Outside a scope nothing changes; `rtr` opens one only for a plan without `population_mixture` (its per-class modes differ under one subject id) and with `eta_predictor` off, and never at the start point (see below). The cache's contract (the scope must be the model the evaluation was run on, and must be closed before any other model) is documented on the method and cannot be checked by the cache.

`generic_ode_verified_modes_256.py` (before: the 6b73be2e build, after: this tree; every case `rtr` can fit, start points 0 and 2, exact and `adaptive` arms; `reports/verified_modes_256.json`, `_tables.md`):

* **Bit-identical: the whole objective trace and the fitted model are equal bit for bit on 81 of 81 fitted case / start / arm combinations.**
* Wall time on the two `generic_ode` cases (median of 3): exact arm 31.1 s to 28.3 s (-9%), `adaptive` arm 18.9 s to 16.1 s (-15%) over 4 fits each. Warfarin start 0: 5.79 to 5.27 s exact, 3.41 to 2.86 s `adaptive`; `mm_oral_ode` start 0: 8.47 to 7.75 s and 5.36 to 4.61 s.
* Solves: on warfarin start 0 first-order 880 to 600, second-order 2,581 to 1,741 (840 fewer: three per subject per accepted point, 28 points x 10 subjects), higher-order unchanged (290). `mm_oral_ode`: 1,340 to 920 and 4,233 to 2,973 (440 higher-order unchanged).
* **This is smaller than 5.14's estimate** (15-25% of solve time from the solve counts). The removed second-order solves are the narrow eta-only ones; the wide joint passes and the higher-order solves are what the time is in, so a third of the second-order solves was not a third of their time.

Against FeRx's medians from `gap_now_256.json` (2.33 s and 3.52 s; measured in a different session, so the ratios are indicative): the exact arm is about 2.3x (warfarin) and 2.2x (`mm_oral_ode`), the `adaptive` arm about 1.2x and 1.3x.

**A start-point scope was tried and removed.** The closure rebuilds its model from chart coordinates, so at the start it runs on 10.000000000000002 where the file says 10 (and two Omega cells differ in the last bit); the modes of `initial` are then one ulp from the modes the closure's model has. Using them
saved another 0.5 s but moved the whole trajectory (4 of 41 pairs bit-equal to before; 37 with the same iteration count, some hard cases ended elsewhere: `warfarin_ss_prehistory` start 2 moved its optimum's parameters by 3.6e-4 relative, `one_cpt_infusion` start 2 took 176 instead of 200 iterations at the same optimum to 1e-9),
which is the iterate's sensitivity to a one-ulp change in its start, not an error. Evaluating the rebuilt model once instead did not reproduce the closure's own cold search bit for bit either. Every later point's model is itself the chart rebuild, so there the evaluated and the closure model agree and the scope is exact.
Tests: `verified_modes_change_no_bit_of_the_closure_or_the_metrics_and_are_really_consulted` (gradient, Hessian, Omega and residual metric bits equal with and without the scope on both fixtures, and a deliberately shifted mode changes the result, so the scope is really read) and `verified_mode_scope_covers_converged_subjects_shares_once_and_clears` (noise-floor and unconverged subjects are not covered, a covered subject's shared value is computed once, a cleared or restarted scope and a clone share nothing).

**What is left** (5.14's list, minus candidate 1): the higher-order solves (gate B, a finite-difference third-order term: the user's call), the jet right-hand sides (tape execution is 30-38% of self time; slot-indexed leaves, `compose_scalar_owned`, a stack-resident first-order carrier, each a few percent), and the remaining per-iteration solves nothing re-uses:
the trial evaluation's mode search, the joint passes, and the fixed-effect eta-zero metric's first-order solve (a different linearization point, so not shareable).

### 5.16 Gate B: a finite-difference third-order term, measured (issue #256)

**What is replaced.** In the exact closure (`laplace_closure_without_omega_reads`) the log-determinant gradient is `0.5 tr(H^-1 dH/dtheta_c)` with
`dH/dtheta_c = d3[eta,eta,theta_c] + sum_m d3[eta,eta,eta_m] x_mc`, where `x = d eta_hat / d theta` comes from the second-order pass. That is the derivative of the eta-Hessian `H`
along the direction `(e_c, x_c)`, so it can be had from eta-only second-order solves at `(eta_hat +- h x_c, theta_c +- h)` instead of the Gradient-graded third-order jet (the jet is only used in `rtr`'s adaptive pre-switch phase; the exact phase needs the fourth-order jet regardless,
and the `lbfgs` + adjoint arm has its own consumer, not measured here). `fd_third_order_bench` (`crates/mantra-api/examples`) does it at every subject's converged mode at the benchmark start point (one thread, best of 5), for every free fixed and residual coordinate, with plan rebuilds
(`with_fixed_coordinates` / `with_residual_log_coordinates` then `with_covariates`) counted in the time. Reports: `reports/fd_third_order_<case>.json`; tables `reports/fd_third_order_256_tables.md`; plot `fd_third_order_256.png`;
script `validation/scripts/generic_ode_fd_third_order_256.py` (no arguments beyond the root rebuilds both from the reports).

![fd third order](fd_third_order_256.png)

**Accuracy is not the obstacle.** The central difference matches the exact jet's log-determinant gradient to about **7e-9 to 9e-9 (warfarin) and 1.3e-8 (`mm_oral_ode`) of the closure gradient norm** for every step from 1e-4 down to 1e-7 (worst single subject and coordinate: up to 1.8e-7 and 8.3e-6 absolute);
below that it is the floor set by the jet's own solver-tolerance difference from the second-order solves, not finite-difference noise (the error is flat in `h`). The forward difference reaches the same floor at `h = 1e-7` (2.4e-8 and 1.3e-8 of the closure gradient norm) and on warfarin loses an order of magnitude at 1e-6.
This is three to four orders of magnitude below the ~1e-4 relative noise that FeRx's documented finite difference carries (section 4); the noise-versus-optimizer question the plan raised (gradient noise against `rtr`'s convergence test) does not arise at this accuracy, though no fit was run with it.

**Cost is.** One eta-only second-order solve costs 0.41 ms per subject (warfarin) and 0.30 ms (`mm_oral_ode`) against 3.09 and 2.94 ms for the Gradient-graded jet, so a central difference over the free coordinates (4 and 5, hence 8 and 10 solves) costs about as much as the jet before any plan rebuild:

| case | jet ms/subject | central FD | central, solves only | forward FD | forward, solves only |
|---|---|---|---|---|---|
| warfarin_ode_laplace | 3.09 | 1.31x | 1.09x | 0.65x | 0.54x |
| mm_oral_ode | 2.94 | 1.32x | 1.01x | 0.65x | 0.51x |

Plan rebuilds are 17% (warfarin) and 23% (`mm_oral_ode`) of the central difference (86 us per rebuild on warfarin: 0.85 of a solve; 1.5 solves on `mm_oral_ode`). The plan's go bar was a finite-difference time of at most 0.5x the jet on both cases; the central difference misses it by more than 2x, and the best variant, a forward difference at `h = 1e-7` with the rebuilds engineered away
(an engine entry that shifts the fixed-effect seeds instead of recompiling the plan, not built), would sit at 0.51-0.54x, at the bar and on the edge of its accuracy floor.

**The exact directional alternative is worse.** A jet over `[t; eps_1..eps_q]` seeded with the direction `(e_c, x_c)` (`experiments/gate_b_directional_jet.patch`, applies to a6087aa2: `seed_joint_third_order_narrow_direction`, an engine wrapper, and `directional_jet_price_bench`) carries `dH/dtheta_c` in its `(eps_k, eps_l, t)` slots at `q + 1` variables instead of `p + r + q`,
and agrees with the full jet's contracted slots to 1.4e-7 relative (solver tolerance; checked at the prediction level at every subject's mode). It needs one solve per free coordinate, and it costs **2.74x (warfarin) and 2.99x (`mm_oral_ode`) the one shared jet** at the same prediction level (2.07 and 1.73 ms per direction against 3.03 and 2.89 ms
for the full jet). A third-order jet's cost is therefore dominated by the solve itself and not by its derivative-slot count: cutting the variables from 7-8 to 4 saves a third to two fifths of a jet, which does not pay for four or five solves. An exact approach cannot beat the shared jet by narrowing it.
Why a second-order solve is so much cheaper than a third-order one is not measured; the second-order path uses the `Auto` stepper (tsit45 with a `bdf` fallback, #251) while the higher-order path stays on `bdf`, which may be most of it.

**Verdict (no production change).** What a finite-difference third-order term can save is the jet's share of an `rtr` fit's wall time times at most about 0.46-0.49 (forward difference, rebuilds avoided), and that share is the higher-order solves' 21% of the `adaptive` arm only before its switch and not at all in the exact arm (upper bound, not measured as a fit):
**about 5-10% of the `adaptive` arm and nothing on the default `rtr` path**, for a gradient that is no longer the exact one, a new engine entry and an explicit-rejection matrix. That is below the bar the plan set (at least 5% wall for a landing, a time at most 0.5x the jet), so nothing was built beyond the measurement. The accuracy result is the useful one: should the higher-order path ever get cheaper per solve, or the second-order path
get a cheaper way to be perturbed in the fixed-effect seeds, the exact-versus-difference gap is not what stands in the way.

**Not done.** No fit was run with a finite-difference gradient; `lbfgs` + adjoint (partial `dH/dtheta`, `dH/deta`, 5-23% of solve time) was not measured; the bench ran at the benchmark start point only, not at fitted optima; the engine entry that avoids plan rebuilds was not built; `just check-heavy` and `just validation` were not run.

### 5.17 The jet right-hand sides: indexed leaves and a stack first-order carrier (issue #256)

Candidate 3 of 5.14, two of its three items landed (commit `0211d8f3`), **bit-identical**; the third was not built.

* **Indexed leaves.** A tape's `Fixed` / `RandomEffect` / `State` ops used to look their value up in an id-keyed `BTreeMap` per op per call (a string comparison each). Each op now also carries its leaf's index, `ExecutableModelPlan::ode_tape_leaf_ids` lists the ids in that order, and `ode_tape_forward_indexed` takes the leaves as slices. The map entry stays (about 20 cold call sites use it) and reads the same value for the same op, so nothing about the arithmetic changes. Used by the fixed-width second-order right-hand side (`FixedWidthRhs`) and by the first-order sensitivity pass below. A leaf the caller does not supply is the same `unresolved ...` error. (The leaf numbering is done after lowering, not during it: a first version counted at push time and was wrong for a `select`'s branches, which `indexed_tape_entry_matches_the_map_entry_and_reports_a_missing_leaf_the_same_way` caught.)
* **A stack first-order carrier.** `FirstOrderFixed<W>` mirrors `ForwardValue`'s operations with the derivatives in `[f64; W]`. It runs `FirstOrderSensColumns`' one tape pass per distinct state (width `n + d` = 8 on both cases, the pass stage 3 made the hot first-order tape work). Widths 2 to 12 are instantiated; a wider pass, or a tape with a `sin` / `cos` / `tan` op, stays on `ForwardValue`. The reason for the trigonometry exception is a finding worth keeping: `sin_outer` returns `[sin x, cos x, ...]` from one function, and when the optimizer inlines it into a carrier the result can differ from the stand-alone `sin` by one unit in the last place (macOS libm, `x = 0.6690603093755458`). `FirstOrderFixed` therefore computes its own sine and cosine as separate calls, and the guard keeps a trigonometric tape on the carrier whose bits every other path is held to. The `ForwardValue`, `SecondOrderDual` and `SecondOrderFixed` paths are unchanged.

`generic_ode_jet_rhs_256.py` rebuilds `reports/jet_rhs_256_tables.md` and `jet_rhs_256.png` from the committed reports (`first_order_fixed_bench_<case>.json`, `fixed_jet_tape_bench_indexed_<case>.json`, `jet_rhs_AC_256.json`, `jet_rhs_256_invariance.json`).

![jet right-hand sides: one tape pass and whole fits](jet_rhs_256.png)

**One tape pass** (best of 5, one thread, ns; `first_order_fixed_bench`, `fixed_jet_tape_bench`):

| case | pass | before | after | |
|---|---|---|---|---|
| warfarin_ode_laplace | first order, width 8 (the hot one) | 324 | 225 | 1.44x |
| mm_oral_ode | first order, width 8 | 293 | 208 | 1.41x |
| warfarin_ode_laplace | first order, width 1 (the `J s` fallback) | 287 | 55 | 5.2x |
| mm_oral_ode | first order, width 1 | 255 | 50 | 5.1x |
| warfarin_ode_laplace | second order, width 3 (already stack-resident; indexed leaves only) | 352 | 337 | 1.05x |
| mm_oral_ode | second order, width 2 | 218 | 207 | 1.05x |

The width-1 pass is the fallback for a direction that is not a unit vector, which stage 4 made rare, so its 5x is not what moves the fits.

**Fits** (`generic_ode_verified_modes_256.py --name jet_rhs_AC_256`: before is `0211d8f3^`, after is `0211d8f3`; every case `rtr` can fit, start points 0 and 2, exact and `adaptive`; median of 3 on the two `generic_ode` cases):

* **Bit-identical: the whole objective trace and the fitted model on 81 of 81 combinations, and solver counts per order equal** (in the table below, and `jet_rhs_256_invariance.json` for `lbfgs` and `rtr` from the start point: objective and gradient traces, fitted model and telemetry counts all identical).
* Wall: exact arm 28.5 s to 27.5 s (-3%), `adaptive` arm 16.2 s to 15.3 s (-5%) over 4 fits each; per case -3% to -6% (warfarin) and -4% to -6% (`mm_oral_ode`). `lbfgs` from the start point: -3.9% and -5.3%.
* A fit with `--threads 1` and `--threads 4` (warfarin, `rtr`) gives the same objective trace bit for bit.

(Full tables in `reports/jet_rhs_256_tables.md`.)

**Not built: `compose_scalar_owned`.** It is 5% (`rtr`) to 12% (`adaptive`, `mm_oral_ode`) of the *jet product* time in the post-256 profiles, and the product kernel is 10-36% of self time, so the whole function is at most about 1-2% of wall before any improvement of it. Saving even a third of it would be about half a percent, so it was left alone; it was not benchmarked separately (this is a bound from the profile shares, not a measurement).

**Against the bar.** The plan's bar was at least 3% of wall on the `adaptive` arm of both cases or on default `rtr`: met on `adaptive` (-3% to -6% per fit) and, narrowly, on default `rtr` (exact arm -3% to -4% per fit in the table above; -1.8% and -3.8% in the single start-point runs of `jet_rhs_256_invariance.json`). The gap to FeRx's medians (2.33 s, 3.52 s; a different session, so indicative) moves from about 2.3x / 2.2x to about 2.2x / 2.1x for the exact arm and from 1.2x / 1.3x to about 1.1x / 1.2x for `adaptive`.

**Not done.** `just check-heavy` and `just validation` were not run (the owed `check-heavy` from earlier #256 work is still owed). Slot numbering of leaves inside a `select` branch is covered by one unit test on the categorical-condition model, not by a fit.

### 5.18 The mode predictor inside the verified-mode scope, and with `adaptive` (issue #256)

5.15 left "the solves nothing re-uses". Measured first (warfarin, exact `rtr`, start 0): of 1,741 second-order solves, **1,441 (83%) are conditional-mode search iterations** (4.4 per warm trial evaluation), the closure's joint pass is the other 300, and 3.3 of the 4 per-point re-checks were already gone after 5.15. What is left to re-use is small (one eta-zero metric first-order solve per accepted point, at a different linearization point). The lever is the number of mode iterations per trial evaluation, and the project already has the tool for it: the IFT predictor-corrector of issue #138 (`--eta-predictor accepted-step`, `eta_hat + (d eta_hat / d theta) * step`), opt-in, wired into `rtr` since #142.

**What the predictor could not do before.** (1) `rtr` opened no verified-mode scope when the predictor was on, so the closure and the three metric blocks re-ran their mode searches (330 subject evaluations became 1,170 on warfarin) and the predictor's gain was eaten (5.29 s vs 5.10 s for the default, slower). (2) `rtr_curvature: adaptive` rejected it. Both restrictions were conservative, not necessary: the scope covers the modes the trial evaluation converged, however it was seeded, and the sensitivity closure reads the same per-subject closure (and so the same `logdet_hessian` policy) as the plain one.

**Changed (commit following b0f90e7e).** `rtr` opens the verified-mode scope with the predictor on (only `population_mixture` still opts out), the sensitivity closure is called with the curvature policy, and `validate_rtr_curvature_policy` no longer rejects `eta_predictor`. No new field: `--rtr-curvature adaptive --eta-predictor accepted-step` is the combination.

`generic_ode_predictor_256.py` (`reports/predictor_256.json`, `_tables.md`; every FeRx-comparison case `rtr` can fit, start points 0 and 2, four arms, one thread; median of 3 on the two `generic_ode` cases):

![predictor wall and mode iterations](predictor_256.png)

| case | start | `exact` | `exact+pred` | `adaptive` | `adaptive+pred` | mode iterations `exact` -> `exact+pred` |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 0 | 5.18 s | 4.87 s | 2.74 s | **2.40 s** | 1,441 -> 1,070 |
| warfarin_ode_laplace | 2 | 7.43 s | 6.93 s | 3.86 s | 3.34 s | 2,220 -> 1,563 |
| mm_oral_ode | 0 | 7.37 s | 6.89 s | 4.24 s | **3.79 s** | 2,513 -> 1,896 |
| mm_oral_ode | 2 | 7.43 s | 6.92 s | 4.29 s | 3.82 s | 2,603 -> 1,953 |

* **The `generic_ode` cases:** the predictor takes 6-7% off the exact arm and 12-13% off `adaptive` (27.4 s to 25.6 s and 15.1 s to 13.3 s over the four fits), with the same iteration count, convergence on every fit and objectives within 2.5e-11 (relative) of the arm without it (parameters within 2.5e-6, 1e-7 typically). Value solves fall by about a third (warfarin start 0 exact: 1,926 to 1,204), second-order by 20% (1,741 to 1,370); first- and higher-order are unchanged. The wall gain is smaller than the iteration gain because a mode iteration is a narrow eta-only solve, the cheapest solve there is.
* **Against FeRx** (2.33 s and 3.52 s, a different session, so indicative), start 0: `adaptive+pred` is about **1.03x** (warfarin) and **1.08x** (`mm_oral_ode`); the exact arm with the predictor about 2.1x and 2.0x.
* **The scope is a free speed-up over the old predictor path, bit for bit.** `generic_ode_verified_modes_256.py --extra "--eta-predictor accepted-step" --arms exact --name predictor_scope_256` (before: the build without the change, after: with it): objective trace and fitted model bit-equal on 41 of 41 case / start pairs, 30.5 s to 26.8 s (-12%) on the `generic_ode` fits. The hard analytic starts below fail identically before and after.
* **The predictor is not free elsewhere, and it stays opt-in.** Over all 41 case / start pairs `exact+pred` has the same convergence flag as `exact` on 39, objective within 3e-6 on 38, and more iterations on 5; `adaptive+pred` against `adaptive` is 40 of 40 and 39 of 40. The pairs it moves, all on analytic kernels at start point 2 or 0 and all behaviours of the existing predictor (the scope leaves them bit-identical): `oral_with_lagtime_additive` start 2 (converges under `exact`, not under `exact+pred`: 79 iterations, objective 2.7e-3 off), `warfarin_ss_prehistory` start 0 (neither converges within the cap: 77 and 101 iterations, objectives 1.6e-4 apart) and start 2 (`exact` converges in 56 iterations, `exact+pred` does not in 66; `adaptive` errors with "matrix is not numerically positive definite" and `adaptive+pred` converges), `oral_with_lagtime` start 2 (neither converges within 300 iterations; with the predictor it stops at 104 with an objective 3.6e-2 away), `one_cpt_infusion` start 2 (200 to 233 iterations, same optimum to 6e-13). The scatter in the figure shows why a default would not be earned: off the two `generic_ode` cases the points sit on the line.
* Tests: `rtr_adaptive_curvature_composes_with_the_eta_predictor` (the composed fit reaches the adaptive optimum and reports its phase; the old rejection assertion is removed), the schema descriptions of `rtr_curvature` and the CLI help are updated (`just schemas`).

**Verdict.** The recommended `generic_ode` configuration is now `--rtr-curvature adaptive --eta-predictor accepted-step`: 1.0-1.1x FeRx on both cases at the cost of two opt-in flags. Making either the default is a separate decision this section does not take (the analytic-kernel convergence pairs above, and `adaptive`'s own `warfarin_ss_prehistory` error under the default `rtr` path, are the evidence against doing it blindly).

**Not done here, done in 5.19.** `just check-heavy`, `just validation`, the uncertainty check with the predictor and a 1 vs 4 thread check of the opt-in arm were closed out in 5.19.

### 5.19 Close-out of issue #256 (issue #256)

**Decision (the user's).** `--rtr-curvature adaptive` and `--eta-predictor accepted-step` are production and stay **opt-in**: the gap to FeRx is close enough with them, and their cost (not bit-identical to the defaults, a few analytic-kernel convergence changes, see 5.13 and 5.18) is a per-model choice, not a default. `docs/architecture.md` now documents both beside the gradient-backend policy. The FeRx comparison harness (`validation/scripts/bench_optimizers.py`) has an independent MANTRA row, `rtr@adaptive+predictor`, run on the ODE cases only; the default `rtr` row is unchanged. The remeasure (`just ferx-optimizer-benchmark`) is issue #23's, not part of this close-out.

**Where the gap stands** (start point 0, one thread, medians of 3 from 5.18, against FeRx's 2.33 s and 3.52 s from a different session, so the ratios are indicative):

| case | `rtr` default | + predictor | `adaptive` | `adaptive` + predictor |
|---|---|---|---|---|
| warfarin_ode_laplace | 5.18 s (2.2x) | 4.87 s (2.1x) | 2.74 s (1.18x) | 2.40 s (1.03x) |
| mm_oral_ode | 7.37 s (2.1x) | 6.89 s (2.0x) | 4.24 s (1.20x) | 3.79 s (1.08x) |

**Gates run for the close-out** (HEAD d18baee7 plus the docs and harness edits of this section; no crate changed):

* `just schemas-check`: no drift.
* `just check-heavy` (release): exit 0, 85 heavy tests passed, 0 failed.
* `just validation`: exit 0, every verifier in the recipe passed. It also regenerated 271 tracked files, which were **not committed**: the committed reports date from 2026-09-19 to 09-29, so they carry drift from many issues and timing noise, not from #256 alone. What the drift contains: new provenance fields (`deriv_atol_factor`, the new runtime-policy fields), solver telemetry on the `generic_ode` reports (fewer error-test failures, fewer objective evaluations), full-mode reports regenerated in smoke mode (`optimizer_invariance`, `population_mixture`), and `trial_natural` and per-iteration values in the decision-optimizer reports. Two things are worth a look when those reports are next regenerated on purpose: per-subject `converged` flags that flip in `initial_state/reports/population_fit_no_reset.json` (a reset-blind control) and the naive-control `converged` flag in `population_mixture/reports/evidence.json`. Neither is a gated quantity.
* Uncertainty with the opt-in policy (`generic_ode_uncertainty_pred_256.py`, `reports/uncertainty_pred_256{.json,_tables.md}`): `fit` hands its own policy to the uncertainty estimate, so a flag leaking into it would show as a difference from `mantra uncertainty` (default policy) on the same fit result. The maximum relative difference over the whole report is **0.0** on both `generic_ode` cases; both fits converge under both policies, with objectives -43.37273699 and -43.37273701 (warfarin) and -59.47881272 and -59.47881272 (`mm_oral_ode`).
* Thread invariance of `rtr --rtr-curvature adaptive --eta-predictor accepted-step` at 1 and 4 threads on both cases: no differing non-timing value in the fit report (0 of every leaf).
* Harness smoke (one fit, not a benchmark number): the new arm runs and converges on warfarin (30 iterations, 2.39 s against 5.17 s for the default `rtr` row in the same session).

**Left unbuilt, with the measurement.** `compose_scalar_owned` (profile-share bound of at most 1-2% of wall, 5.17), the eta-zero metric first-order solve (a different linearization point, so nothing to reuse), gate B (5.16, measured negative), and making either flag a default (decided against above). `bindings/r` exposes neither field; that is an R-parity item for the binding repo, not a change here.

**Hand-off to issue #23.** Remeasure the FeRx rows with the new arm, and add a parallel-efficiency comparison to it: speedup and efficiency of MANTRA and FeRx at 1, an intermediate and the physical-core thread count on the same cases, per-subject work imbalance, and MANTRA's bitwise thread invariance. The 1-thread numbers above are the baseline for the single-core part.
