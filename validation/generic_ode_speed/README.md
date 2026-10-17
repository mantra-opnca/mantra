# `generic_ode` fit cost against FeRx (issues #253, #254, #256)

## Question

How much of the cost of fitting a `generic_ode` model with MANTRA is avoidable, where does the rest go, and what remains of the gap to
FeRx's `nlopt_lbfgs` (the pinned commit `4a9510f`) at matched tolerance? Two cases, one thread, from the case starting point:
`validation/ferx/cases/warfarin_ode_laplace` and `validation/ferx/cases/mm_oral_ode` (`tsit45` value-only stepper). The study ranked
hypotheses (#253), closed the first gap (#253, #254) and researched the remainder (#256). Several of its results are changes now in
the tree, with the policy field that selects them; the others are measured negatives.

Every number below is rendered from a report in `reports/`; the tables the study's own scripts write
(`reports/*_tables.md`) are spliced in whole. Wall times are single machine, single session medians and move by several percent
between sessions; the within-table columns are the comparison.

## 1. Where it stands

<!-- gap-now:start -->
| case | arm | median wall (s) | x FeRx | iterations | converged | solves by order |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | rtr (exact, default) | 5.83 | 2.50 | 28 | yes | value 1926, first 880, second 2581, higher 290 |
| warfarin_ode_laplace | rtr --rtr-curvature adaptive | 3.42 | 1.47 | 30 | yes | value 2263, first 880, second 2677, higher 290 |
| warfarin_ode_laplace | lbfgs (auto = adjoint) | 3.28 | 1.41 | 39 | yes | value 3673, first 10, second 2925, higher 390 |
| warfarin_ode_laplace | FeRx nlopt_lbfgs | 2.33 | 1.00 | 48 | yes | - |
| mm_oral_ode | rtr (exact, default) | 8.46 | 2.40 | 21 | yes | value 3794, first 1340, second 4233, higher 440 |
| mm_oral_ode | rtr --rtr-curvature adaptive | 5.34 | 1.52 | 21 | yes | value 3830, first 1340, second 4248, higher 440 |
| mm_oral_ode | lbfgs (auto = adjoint) | 9.06 | 2.57 | 42 | yes | value 8323, first 20, second 6606, higher 840 |
| mm_oral_ode | FeRx nlopt_lbfgs | 3.52 | 1.00 | 34 | yes | - |

Median of 3 runs, one thread, each arm alone, process wall for both tools (`reports/gap_now_256.json`). Every MANTRA arm converges.
<!-- gap-now:end -->

![gap now](gap_256.png)

FeRx does not do the exact computation. It builds no third-order sensitivity: its `d log|H| / dx` term central-differences second-order
jets in eta, which it documents as carrying about 1e-4 relative noise, and its outer optimizer is quasi-Newton. MANTRA's term is exact,
through jets of width 112 (adjoint backend) or 310 (closure), so the remaining gap is partly a cheaper, different problem rather than a
slower implementation of the same one.

Where the time goes now, for the `adaptive` `rtr` arm and the `lbfgs` + adjoint arm (sampled over the first seconds of each fit, so
good to several points):

<!-- profile-now:start -->
| case | arm | samples | tape execution | jet products | allocation | solver / linear algebra | other | value / first / second / higher share of solve time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| warfarin_ode_laplace | `rtr --rtr-curvature adaptive` | 512 | 38% | 10% | 7% | 15% | 30% | 11 / 17 / 52 / 21 |
| warfarin_ode_laplace | `lbfgs` (adjoint) | 326 | 43% | 26% | 11% | 10% | 11% | 13 / 1 / 47 / 39 |
| mm_oral_ode | `rtr --rtr-curvature adaptive` | 818 | 30% | 11% | 11% | 10% | 39% | 10 / 23 / 45 / 21 |
| mm_oral_ode | `lbfgs` (adjoint) | 965 | 44% | 13% | 6% | 9% | 29% | 22 / 0 / 61 / 17 |
<!-- profile-now:end -->

Which stage of an `rtr` iteration makes the solves (`rtr_stage_solves_bench`; each stage entered at every subject's converged mode,
solves per subject):

<!-- stage-solves:start -->
| stage entered at every subject's converged mode | warfarin_ode_laplace (first / second / higher per subject) | mm_oral_ode (first / second / higher per subject) |
|---|---:|---:|
| evaluate_population (warm) | 0 / 1 / 0 | 0 / 1 / 0 |
| laplace closure (gradient and Hessian) | 0 / 2 / 1 | 0 / 2 / 1 |
| metric: fixed-effect eta-zero | 1 / 0 / 0 | 1 / 0 / 0 |
| metric: Omega | 1 / 1 / 0 | 1 / 1 / 0 |
| metric: residual | 1 / 1 / 0 | 1 / 1 / 0 |
<!-- stage-solves:end -->

The first-order solves of an `rtr` fit are the three metric blocks; a warm evaluation at a converged mode costs one second-order solve per
subject, which is what finding out that the mode is converged costs.

## 2. The conditional-mode line search at the ODE noise floor (#253, stage 1)

`lbfgs`, FeRx's algorithm class, was as slow as `rtr` on these cases, so the gap was not an `rtr` artifact: it was dominated by the
per-subject conditional-mode search (`damped_newton_eta_search` and `backtracking_line_search` in `mantra-engine/src/lib.rs`). A line search
whose predicted decrease `g.d` is far below what the objective can resolve (the ODE is solved at `rtol` 1e-8, so the objective carries
solver noise of that order, while `eta_tolerance` is an absolute gradient norm of 1e-5) cannot pass the Armijo test; it shrinks the radius
and retries up to about 20 times, one whole-subject solve per attempt, and most of the line-search solves were in such failed searches.

What landed, with no switch: `ode::objective_noise_floor` gives the resolution of the conditional objective, `10 x rtol x max(1, |obj|)`
for a `generic_ode` plan and exactly `0.0` for every other kernel, from the one tolerance every solve uses. `backtracking_line_search` takes
the full Newton step without evaluating the objective when the predicted decrease is below it (`LineSearchOutcome::noise_step`), and
`damped_newton_eta_search` (`DampedNewton` and `FisherScoring`) stops once such a step no longer at least halves the gradient norm,
reporting `converged` **and** `SubjectEvaluation::stopped_at_noise_floor`, which `fit`'s boundary diagnostics count separately.
`trust_region_eta_search` is untouched (a failed step there costs one solve, not twenty-one).

![mode search](mode_search.png)

`reports/noise_floor_<case>.json` (`validation/scripts/generic_ode_speed_mode_search.py`, `just generic-ode-mode-search BASELINE_BINARY`; the
`baseline` arms are a release `mantra` built from the commit before the change, one thread, each arm alone; parameter deviations are against
the baseline `lbfgs` fit):

<!-- noise-floor:start -->
**warfarin_ode_laplace**

| arm | wall (s) | outer iterations | converged | objective | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|
| `baseline lbfgs` | 126.9 | 41 | yes | -43.372738 | 0 | 242 / 954 | 115,359 / 10 / 9,339 / 410 |
| `baseline rtr` | 96.7 | 28 | yes | -43.372738 | 9.6e-6 | 201 / 1170 | 92,756 / 880 / 7,285 / 290 |
| `lbfgs` | 93.0 | 43 | yes | -43.372738 | 1.7e-5 | 4 / 1284 | 4,460 / 10 / 4,285 / 430 |
| `lbfgs+adjoint` | 18.2 | 39 | yes | -43.372738 | 1.1e-5 | 4 / 1234 | 4,136 / 10 / 3,732 / 390 |
| `rtr` | 65.1 | 28 | yes | -43.372738 | 3.0e-5 | 0 / 1170 | 1,985 / 880 / 2,633 / 290 |

**mm_oral_ode**

| arm | wall (s) | outer iterations | converged | objective | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|
| `baseline lbfgs` | 285.1 | 40 | no | -59.478824 | 0 | 659 / 2327 | 298,485 / 20 / 22,615 / 800 |
| `lbfgs` | 196.1 | 51 | no | -59.478824 | 7.5e-5 | 7 / 5767 | 15,213 / 20 / 16,654 / 1,020 |
| `lbfgs+adjoint` | 33.3 | 41 | no | -59.478826 | 3.1e-5 | 7 / 2427 | 9,021 / 20 / 7,541 / 820 |
| `rtr` | 84.0 | 21 | yes | -59.478821 | 7.2e-5 | 0 / 1780 | 3,797 / 1,340 / 4,236 / 440 |
<!-- noise-floor:end -->

The landed build reaches the same optimum as the baseline; the table gives the objective and parameter deviations. The existing
`implicit-adjoint` backend is what turns the saved solves into wall time (section 3). On `mm_oral_ode` the outer `lbfgs` reports
`converged = no` before and after, and `rtr` converges.

Evidence the change carries:

* **Issue #250.** The FeRx cells that failed on `mode_converged` (`warfarin_ode_laplace` perturbed subjects 4 and 7, `mm_oral_ode` init
  subject 15 and perturbed subject 4, at both `eta_at` settings) converge; the `mantra-generic-ode-mode-not-converged` known finding is
  removed (`verify_ferx_report.py` requires that), and the FeRx report holds the cell counts: [`validation/ferx/README.md`](../ferx/README.md).
  The unit test `generic_ode_perturbed_point_modes_converge_at_the_noise_floor` reproduces the warfarin case.
* **Other kernels are bitwise unchanged:**

<!-- noise-floor-invariance:start -->
Non-`generic_ode` kernels are byte-identical to the baseline binary: 24 comparisons over 8 fixtures (`mammillary_dual_absorption`, `mammillary_three_compartment`, `mammillary_two_compartment`, `one_compartment_michaelis_menten_multi_dose`, `one_compartment_oral`, `one_compartment_zero_order_elimination_multi_dose`, `parent_metabolite_enterohepatic`, `two_compartment_matrix_exponential`), each through `evaluate-population` (full-dimension and identifiability-subspace searches) and a 30-iteration `lbfgs` fit. The 6 comparisons of the `generic_ode` positive controls (`one_compartment_iv_bolus_michaelis_menten`, `two_compartment_iv_bolus`) do differ in at least one, so the comparison can detect a change (`reports/noise_floor_analytical_invariance.json`).
<!-- noise-floor-invariance:end -->

* **Unit tests that fail under the wrong implementation:** a stalled line search spends 21 objective solves without the floor and one with
  it; a floor 1000x too loose swallows a resolvable decrease; a search on an objective with solver-sized noise converges and flags the
  stop, while without the floor it spends over five times the solves and ends unconverged.

## 3. The gradient backend is `auto` (#253, stage 2)

The existing `implicit-adjoint` gradient backend (third-order jets, state width 112 instead of 310) turns the saved solves into wall time,
but only for optimizers that need a gradient and no Hessian: `rtr` builds a matrix-free Hessian action from the adjoint backend, which needs
several times the higher-order solves. `RuntimePolicy`'s default is therefore `LaplaceGradientBackend::Auto`
(`mantra_fit::resolve_gradient_backend`, applied once in `fit_with_optimizer`): `implicit_adjoint` for a `generic_ode` plan under `bfgs`,
`lbfgs` or `rbfgs`, and `full_implicit_closure` for everything else (`rtr`, `natural-gradient`, `fisher`, `euclidean`,
`joint-simultaneous`, `eta_predictor != off`, a `population_mixture` plan, every non-`generic_ode` kernel). An explicit backend is never
overridden, the concrete one is written to `FitResult::laplace_gradient_backend`, and information, uncertainty and geometry treat `auto` as
the closure. Whether the default optimizer for `generic_ode` should change is a separate decision, not taken here.

Landed-binary runs, one thread, each arm alone (`reports/noise_floor_backend_<case>.json`, `reports/noise_floor_auto_<case>.json`; the
renderer checks that `auto` resolved each arm as stated above):

<!-- backend:start -->
**warfarin_ode_laplace**: explicit backends

| arm | wall (s) | outer iterations | converged | objective | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|
| `rtr+adjoint` | 280.7 | 28 | yes | -43.372738 | 0 | 0 / 1460 | 2,114 / 880 / 2,705 / 1,920 |
| `rbfgs` | 114.0 | 50 | yes | -43.372738 | 6.9e-5 | 0 / 2040 | 3,472 / 1,510 / 4,540 / 500 |
| `rbfgs+adjoint` | 27.8 | 50 | yes | -43.372738 | 7.0e-5 | 0 / 2040 | 3,647 / 1,510 / 4,044 / 500 |
| `bfgs` | 85.7 | 34 | yes | -43.372738 | 1.9e-5 | 17 / 1130 | 12,843 / 10 / 7,976 / 340 |
| `bfgs+adjoint` | 27.3 | 35 | yes | -43.372738 | 2.1e-5 | 17 / 1150 | 12,466 / 10 / 7,630 / 350 |

**warfarin_ode_laplace**: `auto`, which resolved `lbfgs` to the adjoint, `lbfgs+closure` to the closure, `rbfgs` to the adjoint, `rtr` to the closure

| arm | wall (s) | outer iterations | converged | objective | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|
| `lbfgs` | 18.6 | 39 | yes | -43.372738 | 0 | 4 / 1234 | 4,136 / 10 / 3,732 / 390 |
| `lbfgs+closure` | 94.5 | 43 | yes | -43.372738 | 5.2e-6 | 4 / 1284 | 4,460 / 10 / 4,285 / 430 |
| `rbfgs` | 28.1 | 50 | yes | -43.372738 | 5.4e-5 | 0 / 2040 | 3,647 / 1,510 / 4,044 / 500 |
| `rtr` | 66.6 | 28 | yes | -43.372738 | 1.8e-5 | 0 / 1170 | 1,985 / 880 / 2,633 / 290 |

**mm_oral_ode**: explicit backends

| arm | wall (s) | outer iterations | converged | objective | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|
| `rtr+adjoint` | 293.5 | 21 | yes | -59.478826 | 0 | 0 / 2220 | 4,196 / 1,340 / 4,416 / 2,980 |
| `rbfgs` | 147.5 | 39 | yes | -59.478820 | 9.9e-5 | 0 / 3160 | 5,678 / 2,360 / 7,095 / 780 |
| `rbfgs+adjoint` | 40.0 | 39 | yes | -59.478823 | 4.4e-5 | 0 / 3160 | 5,677 / 2,360 / 6,314 / 780 |
| `bfgs` | 101.0 | 22 | no | -59.478825 | 3.7e-5 | 19 / 2559 | 18,430 / 20 / 13,027 / 440 |
| `bfgs+adjoint` | 39.7 | 23 | no | -59.478827 | 3.3e-5 | 19 / 2379 | 18,642 / 20 / 12,394 / 460 |

**mm_oral_ode**: `auto`, which resolved `lbfgs` to the adjoint, `lbfgs+closure` to the closure, `rbfgs` to the adjoint, `rtr` to the closure

| arm | wall (s) | outer iterations | converged | objective | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|
| `lbfgs` | 33.4 | 41 | no | -59.478826 | 0 | 7 / 2427 | 9,021 / 20 / 7,541 / 820 |
| `lbfgs+closure` | 198.5 | 51 | no | -59.478824 | 4.4e-5 | 7 / 5767 | 15,213 / 20 / 16,654 / 1,020 |
| `rbfgs` | 40.2 | 39 | yes | -59.478823 | 6.1e-5 | 0 / 3160 | 5,677 / 2,360 / 6,314 / 780 |
| `rtr` | 84.5 | 21 | yes | -59.478821 | 9.2e-5 | 0 / 1780 | 3,797 / 1,340 / 4,236 / 440 |
<!-- backend:end -->

Evidence: `auto_gradient_backend_resolves_to_the_adjoint_only_where_it_is_faster` (each optimizer on a `generic_ode` and an analytical plan,
a predictor, explicit choices) and `fit_result_reports_the_resolved_gradient_backend` (end to end).

## 4. The tolerance is a policy field (#253, stage 4)

`RuntimePolicy::generic_ode_solver.tolerances` (`GenericOdeTolerances`: `rtol`, `atol`, and since #256 `deriv_atol_factor`) is the one tolerance
every `generic_ode` solve runs at, at every derivative order, passed to the integrator as an argument; `ode::objective_noise_floor` derives
the mode search's floor from the same `rtol`. The CLI has `--generic-ode-rtol` and `--generic-ode-atol` (global flags); the FeRx fixed-point
harness has `MANTRA_ODE_RTOL` and `MANTRA_ODE_ATOL`. Defaults are `1e-8` and `1e-10`. A value outside `0 < rtol <= 1e-2`, or `atol <= 0`, or
a non-finite one, is rejected by name before any solve. `conditional_nll_adjoint_gradient`'s checkpointed adjoint keeps its own, tighter
tolerances and ignores the setting.

![tolerance knob](tolerance_knob.png)

Landed build, one thread, `atol = 1e-2 x rtol`, default backend resolution (`lbfgs` runs the adjoint), each row against the same optimizer at
`rtol` 1e-8 (`reports/noise_floor_rtol_<case>.json`):

<!-- rtol:start -->
**warfarin_ode_laplace**

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `lbfgs@1e-8` | 15.5 | 39 | yes | -43.372738 | 0 | 0 | 4 / 1234 | 4,136 / 10 / 3,732 / 390 |
| `lbfgs@1e-7` | 10.7 | 36 | yes | -43.372742 | -4.2e-6 | 1.4e-5 | 4 / 1024 | 3,943 / 10 / 3,496 / 360 |
| `lbfgs@1e-6` | 8.4 | 37 | no | -43.372725 | 1.3e-5 | 1.3e-4 | 4 / 1094 | 3,714 / 10 / 3,382 / 370 |
| `lbfgs@1e-5` | 6.7 | 38 | no | -43.372429 | 3.1e-4 | 8.4e-4 | 4 / 1204 | 3,632 / 10 / 3,536 / 380 |
| `lbfgs@1e-4` | 5.1 | 28 | no | -43.369437 | 3.3e-3 | 3.4e-3 | 4 / 1064 | 3,932 / 10 / 3,823 / 280 |
| `rtr@1e-8` | 63.7 | 28 | yes | -43.372738 | 0 | 0 | 0 / 1170 | 1,985 / 880 / 2,633 / 290 |
| `rtr@1e-7` | 48.9 | 28 | yes | -43.372744 | -6.2e-6 | 1.2e-6 | 0 / 1170 | 2,213 / 880 / 2,901 / 290 |
| `rtr@1e-6` | 38.6 | 41 | yes | -43.372728 | 1.1e-5 | 1.3e-5 | 0 / 1330 | 2,171 / 910 / 3,067 / 300 |
| `rtr@1e-5` | 28.1 | 52 | yes | -43.372457 | 2.8e-4 | 3.2e-4 | 0 / 1380 | 2,088 / 850 / 3,079 / 280 |
| `rtr@1e-4` | 24.0 | 42 | yes | -43.369781 | 3.0e-3 | 6.4e-3 | 0 / 1340 | 2,353 / 910 / 3,373 / 300 |

**mm_oral_ode**

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `lbfgs@1e-8` | 28.7 | 41 | no | -59.478826 | 0 | 0 | 7 / 2427 | 9,021 / 20 / 7,541 / 820 |
| `lbfgs@1e-7` | 24.3 | 44 | no | -59.478688 | 1.4e-4 | 1.2e-3 | 7 / 2927 | 9,746 / 20 / 8,811 / 880 |
| `lbfgs@1e-6` | 15.4 | 29 | no | -59.452005 | 2.7e-2 | 9.0e-3 | 7 / 2287 | 8,799 / 20 / 7,656 / 580 |
| `lbfgs@1e-5` | 7.2 | 11 | no | -51.160462 | 8.3e0 | 3.6e-2 | 7 / 1067 | 4,987 / 20 / 4,071 / 220 |
| `lbfgs@1e-4` | 6.6 | 12 | no | -46.983871 | 1.2e1 | 2.4e-1 | 7 / 1107 | 4,993 / 20 / 4,249 / 240 |
| `rtr@1e-8` | 81.5 | 21 | yes | -59.478821 | 0 | 0 | 0 / 1780 | 3,797 / 1,340 / 4,236 / 440 |
| `rtr@1e-7` | 68.1 | 46 | yes | -59.478719 | 1.0e-4 | 1.1e-3 | 0 / 2460 | 4,549 / 1,520 / 5,588 / 500 |
| `rtr@1e-6` | 47.8 | 34 | yes | -59.477963 | 8.6e-4 | 2.9e-3 | 0 / 2160 | 4,407 / 1,460 / 5,222 / 480 |
| `rtr@1e-5` | 431.1 | 300 | no | -58.815934 | 6.6e-1 | 8.4e-2 | 0 / 24100 | 15,276 / 18,080 / 43,531 / 6,020 |
| `rtr@1e-4` | 25.4 | 85 | no | -58.086012 | 1.4e0 | 1.2e-1 | 0 / 3000 | 3,089 / 1,280 / 5,414 / 420 |
<!-- rtol:end -->

**The accuracy cost is case-dependent, so the default stays at 1e-8.** On warfarin the optimum moves smoothly with the tolerance. On
`mm_oral_ode`, a nonlinear model on the explicit `tsit45` stepper, the loosest tolerances land on a wrong optimum, and `rtr` at `rtol` 1e-5
runs to its iteration cap. A looser tolerance is an explicit, per-model trade that must be checked, not a free speedup, and no looser
default is proposed.

**Why the outer `lbfgs` reports `converged = no` on `mm_oral_ode`.** It is the same noise floor one level up: the outer line search ends at a
step of 0 after trials that all fail Armijo, at an objective within the objective's resolution (`10 x rtol x |obj|`) of the optimum `rtr`
converges to. The same happens on warfarin from `rtol` 1e-6 up, where the floor rises with `rtol`. Section 5, stage 4 made the outer
fit stop there.

## 5. #254: the structural cost removals

Same fits, one thread, each arm alone, against a release binary of `e31d099e` (before the series). Objectives and solve counts are identical
(bitwise) through stages 1, 3 and 5; stage 4 changes only where an outer fit stops.

![fit gap](fit_gap_254.png)

<!-- pl254:start -->
*Slot plans for jet products (stage 1)*

**warfarin_ode_laplace** (stage 1 of issue #254: jet product plans; baseline = e31d099e release binary, same machine)

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline rtr` | 61.9 | 28 | yes | -43.372737 | 0 | 0 | 0 / 1170 | 1,928 / 880 / 2,582 / 290 |
| `rtr` | 18.3 | 28 | yes | -43.372737 | 0 | 0 | 0 / 1170 | 1,928 / 880 / 2,582 / 290 |
| `baseline lbfgs+adjoint` | 13.7 | 39 | yes | -43.372737 | 0 | 0 | 4 / 904 | 3,865 / 10 / 2,957 / 390 |
| `lbfgs+adjoint` | 9.2 | 39 | yes | -43.372737 | -1.1e-8 | 2.5e-5 | 4 / 904 | 3,865 / 10 / 2,957 / 390 |

**mm_oral_ode** (stage 1 of issue #254: jet product plans; baseline = e31d099e release binary, same machine)

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline rtr` | 80.1 | 21 | yes | -59.478812 | 0 | 0 | 0 / 1780 | 3,794 / 1,340 / 4,233 / 440 |
| `rtr` | 29.7 | 21 | yes | -59.478812 | 0 | 0 | 0 / 1780 | 3,794 / 1,340 / 4,233 / 440 |

*Buffer reuse in the tape evaluator and the jet right-hand sides (stage 3)*

**warfarin_ode_laplace** (stage 3 of issue #254: buffer reuse in the jet right-hand sides and tape evaluator; bit-identical to the stage 1 and baseline fits)

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rtr` | 15.3 | 28 | yes | -43.372737 | 0 | 0 | 0 / 1170 | 1,928 / 880 / 2,582 / 290 |
| `lbfgs+adjoint` | 6.8 | 39 | yes | -43.372737 | -1.1e-8 | 2.5e-5 | 4 / 904 | 3,865 / 10 / 2,957 / 390 |

**mm_oral_ode** (stage 3 of issue #254: buffer reuse in the jet right-hand sides and tape evaluator; bit-identical to the stage 1 and baseline fits)

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `rtr` | 24.0 | 21 | yes | -59.478812 | 0 | 0 | 0 / 1780 | 3,794 / 1,340 / 4,233 / 440 |

*Hessian products reused and the third-order jet shared, `rtr` with the adjoint (stage 5)*

**warfarin_ode_laplace** (stage 5 of issue #254: Hessian products reused (rtr+adjoint) and the third-order jet shared with the adjoint gradient (shared jets))

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline rtr+adjoint` | 275.9 | 28 | yes | -43.372737 | 0 | 0 | 0 / 1460 | 2,108 / 880 / 2,656 / 1,920 |
| `rtr+adjoint` | 31.7 | 28 | yes | -43.372737 | 0 | 0 | 0 / 1460 | 2,108 / 880 / 2,656 / 1,360 |
| `rtr+adjoint (shared jets)` | 30.7 | 28 | yes | -43.372737 | 0 | 0 | 0 / 1460 | 2,108 / 880 / 2,656 / 1,070 |

**mm_oral_ode** (stage 5 of issue #254 on mm_oral_ode: baseline vs product reuse + shared jets)

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline rtr+adjoint` | 293.8 | 21 | yes | -59.478798 | 0 | 0 | 0 / 2220 | 4,196 / 1,340 / 4,416 / 2,980 |
| `rtr+adjoint` | 42.5 | 21 | yes | -59.478798 | 0 | 0 | 0 / 2220 | 4,196 / 1,340 / 4,416 / 1,700 |
<!-- pl254:end -->

1. **Slot plans for jet products** (`mantra-model/src/tensor.rs`, `higher_order_dual.rs`, `mantra-engine/src/ode.rs`). `leibniz_sum`, scalar
   composition and the ODE state packing resolved every packed offset (sort, colex rank, `binomial`, theta-degree) on every read; they now
   replay precomputed `(f_slot, g_slot)` lists keyed by the operands' gradings, in the same term order. Tests: planned products, sums and
   compositions equal the indexed algorithm bit for bit for every operand-grading pair a solve produces (reversing the term order fails
   them), and `pack`/`unpack` match indexed reads for a graded and a dense (literal right-hand side) dual.
2. **Not built: dropping the closure's second joint second-order solve.** The Hessian-graded higher-order jet already holds the same
   `d1`/`d2`, but it comes from the `bdf` higher-order solve, which issue #251 measured to be far less accurate than the `auto`
   second-order solve the closure uses
   ([`validation/generic_ode_stepper_default/README.md`](../generic_ode_stepper_default/README.md)); trading accuracy for that saving was the
   opposite of the #251 decision.
3. **Buffer reuse in the tape evaluator and the jet right-hand sides.** Each tape op recycles the slot it overwrites
   (`DualNumber::duplicate_into`), the higher-order and second-order right-hand sides keep their unpacked state and output buffers between
   calls, a state-independent forcing is computed once, and `add`/`subtract` of equally graded duals zip the packed buffers. Bit-identical.
4. **The outer line search stops at the objective's resolution** (`NoiseFloorStop`: `bfgs`, `lbfgs`, `rbfgs` and the descent optimizers
   sharing `run_descent`). Once the decrease Armijo predicts, `-alpha g.p`, is below `10 x rtol x max(1, |objective|)` the remaining halvings
   cannot change the verdict. The fit is reported `converged` with `FitResult::stopped_at_noise_floor` and a boundary diagnostic, mirroring
   the inner search. It engages only after a first evaluated trial and only while every trial was a resolved evaluation, and the floor is
   exactly zero off `generic_ode`. It trades agreement with the old optimum for stopping where the objective cannot resolve more: the
   objective and parameter columns of the table below are the size of that, which is looser than the 3e-6 of the earlier stages.
5. **`rtr` + adjoint: Hessian products reused and the third-order jet shared.** The curvature check's product `H grad_riemann` seeds tCG's
   first iteration (`p_0 = -grad_riemann`), and tCG returns `H eta` accumulated from the products it formed, instead of one more solve for the
   predicted reduction; applied only where an `apply` costs ODE solves (matrix-free), so the default dense closure is unchanged. The adjoint
   gradient and the Hessian-vector operator also each solved the same `Gradient`-graded third-order jet at the same conditional mode; a
   `ThirdOrderJetMemo`, created per accepted point in `full_gradient_and_hessian_action`, makes the second reuse the first's (guarded by the
   mode's bit pattern and the coordinate dimension). The adjoint still loses to the closure for `rtr`, so `auto` still picks the closure.
   Tests: `tracked_tcg_reuses_the_seed_and_returns_the_hessian_product_of_the_step`, `a_jet_is_reused_only_at_the_same_mode_dimension_and_subject`.

The outer-line-search stage, with its arms (`reports/outer_noise_floor_<case>.json`):

<!-- outer-floor:start -->
**warfarin_ode_laplace**

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline bfgs` | 32.6 | 35 | yes | -43.372737 | 0 | 0 | 17 / 1150 | 12,299 / 10 / 7,583 / 350 |
| `bfgs` | 19.5 | 35 | yes | -43.372737 | 0 | 0 | 17 / 1150 | 12,299 / 10 / 7,583 / 350 |
| `baseline rbfgs` | 23.8 | 50 | yes | -43.372737 | 1.9e-7 | 5.2e-5 | 0 / 2040 | 3,332 / 1,510 / 3,972 / 500 |
| `rbfgs` | 15.1 | 50 | yes | -43.372737 | 1.9e-7 | 5.2e-5 | 0 / 2040 | 3,332 / 1,510 / 3,972 / 500 |
| `lbfgs` | 6.4 | 37 | yes | -43.372737 | 6.3e-8 | 1.5e-5 | 4 / 854 | 3,820 / 10 / 2,872 / 370 |
| `rtr` | 14.4 | 28 | yes | -43.372737 | 1.2e-8 | 2.3e-5 | 0 / 1170 | 1,928 / 880 / 2,582 / 290 |

**mm_oral_ode**

| arm | wall (s) | outer iterations | converged | objective | objective shift (nats) | max param. dev. | unconverged mode searches | value / first / second / higher solves |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline lbfgs` | 42.2 | 50 | no | -59.478799 | 0 | 0 | 7 / 2827 | 9,773 / 20 / 8,459 / 1,000 |
| `lbfgs` | 24.1 | 46 | yes | -59.478790 | 9.0e-6 | 9.4e-5 | 7 / 2127 | 8,723 / 20 / 6,950 / 920 |
| `baseline bfgs` | 41.6 | 21 | no | -59.478800 | -1.1e-6 | 2.3e-5 | 20 / 2180 | 18,335 / 20 / 11,967 / 420 |
| `bfgs` | 27.0 | 20 | yes | -59.478800 | -1.1e-6 | 4.4e-5 | 20 / 1620 | 17,566 / 20 / 10,784 / 400 |
| `baseline rbfgs` | 38.0 | 39 | yes | -59.478796 | 3.6e-6 | 7.5e-5 | 0 / 3160 | 5,679 / 2,360 / 6,315 / 780 |
| `rbfgs` | 27.8 | 39 | yes | -59.478796 | 3.6e-6 | 7.5e-5 | 0 / 3160 | 5,679 / 2,360 / 6,315 / 780 |

Non-`generic_ode` kernels: 24 comparisons, all byte-identical to the baseline binary; the 6 `generic_ode` positive controls do **not** differ in this run, so it shows that nothing unchanged moved but did not show that it could detect a change (`reports/outer_noise_floor_invariance.json`).
<!-- outer-floor:end -->

Why the closure's Hessian action does not get cheaper by batching directions: it already is the batched form, one wide solve per subject per
build, cached across the tCG iterations. The `HessianVector` jet is narrower than the `Hessian` one only from about five differentiated
coordinates up; at the real fits (three to four) it is wider.

## 6. #256: per-step cost of the jet right-hand sides, and what else was tried

### 6.1 FeRx under instrumentation

FeRx, run for the first time under count-only instrumentation (`experiments/ferx_instrumentation.patch`, one thread, ODE tolerance 1e-8/1e-10,
dense Omega, as `bench_optimizers.py` runs it; the instrumented fit reproduces the stock harness's iteration count and objective exactly),
against MANTRA's `lbfgs` + adjoint at the state after #254 (`reports/ferx_instrumented_<case>.json`, `reports/profile_*_post256_*.json`; the
table rows are written by `validation/scripts/generic_ode_gap_256.py`; MANTRA's seconds are the sampled share of solve time times gross wall
less the non-solve time):

![gap 256](gap_256.png)

<!-- ferx-jets:start -->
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
<!-- ferx-jets:end -->

* The gap is cost per step, not solves or steps: MANTRA makes fewer solves than FeRx, and its step counts match FeRx's on warfarin (not on
  `mm_oral_ode`, where `tsit45` with derivative error control is compared with RK45 on values).
* Per step, MANTRA is much more expensive at equal width. A warfarin second-order solve carries 26 doubles for two states, the width of
  FeRx's `Dual2`; the difference is a tape interpreter over run-time-sized jets against stack-allocated const-generic duals.
* **`auto` at higher order**: it takes fewer steps per solve but the higher-order solves cost more, so `bdf` stays the higher-order
  default (`reports/profile_warfarin_ode_laplace_post256_lbfgs_higher_auto.json`; the telemetry cannot say why).
* The "fixed per-fit cost" of `bench_optimizers.py` (a `max_iterations = 1` `rtr` fit) is not setup that could be trimmed (History).

### 6.2 Bit-identical interpreter stages

Gate D, the per-step cost of the jet right-hand sides, was staged by the user's choice. Stages 1 to 3 change nothing a fit computes
(`validation/scripts/generic_ode_stage1_invariance.py`; one thread, 300 iterations, median of 3 alternating runs of the previous stage's
release build against the landed build; compared bit for bit: the per-iteration objective and gradient norm, the fitted model, and the
solves / steps / Newton iterations / linear-solver setups of every solve order; the renderer fails if a stage is not bit-identical). The
seven ODE oracle examples (`ode_independent`, `ode_second_order_independent`, `ode_higher_order_independent`, `ode_nonlinear_independent`,
`ode_nonlinear_second_order_independent`, `michaelis_menten_second_order_independent`, `generic_ode_transit_independent`) pass at every stage.

* **Stage 1 (interpreter fixes).** `SecondOrderDual` and `ForwardValue` get in-place `*_owned` operations that reuse the consumed operand's
  buffers, with a branchless finiteness scan the compiler can vectorize; the diffsol right-hand-side and Jacobian closures keep one state-leaf
  `BTreeMap` per closure and overwrite its values; tape constants, leaf copies and negations are written into the slot being recycled. Every
  owned operation evaluates the same floating-point expressions in the same order as the allocating one, and a unit test per carrier
  compares them bit for bit. Allocation, about a quarter of self time before, falls to a few percent (the self-time tables of
  `reports/stage1_256_tables.md`).
* **Stage 2 (fixed-width second-order jets).** `SecondOrderFixed<N>` (`mantra-model/src/fixed_jet.rs`) has the same value / gradient /
  Hessian as `SecondOrderDual`, stored in `[f64; N]` and `[[f64; N]; N]`, so it is `Copy`, lives on the stack and its loops unroll; no FMA,
  no reassociation, both Hessian triangles computed (the existing kernels are not bitwise symmetric, so mirroring one triangle would change
  bits). `SecondOrderRhsEvaluator` in `mantra-engine/src/ode.rs` runs the second-order solves' right-hand sides on it for a seeded width of
  1 to 8; a wider jet and a solve with a `Smooth` covariate override keep the dynamic path, the reference. Go / no-go before touching the
  solver was a microbenchmark of one tape pass (`reports/fixed_jet_tape_bench_*.json`, section 6.7) against the plan's bar of 1.5x on both
  cases. Test: `fixed_second_order_matches_the_dynamic_carrier_bit_for_bit`, over every `DualNumber` operation at N = 1, 2, 3, 4, 6 and 8.
* **Stage 2c (higher-order product kernels).** Order-3 and order-4 plan entries with the subset masks unrolled
  (`plan_sum_order3` / `plan_sum_order4`): the derivative order each mask reads is fixed by its popcount, so the five-way slot `match` per
  operand read becomes one offset into a known buffer. The order-1 and order-2 product unrolling (`product_order1` / `product_order2`) is
  kept only because the unrolled form is shorter than the loop (History). `leibniz_sum` / `get` stay as the `#[cfg(test)]` reference
  (`planned_products_are_bitwise_identical_to_the_indexed_leibniz_sum`, over six grading combinations).
* **Stage 3 (the first-order sensitivity matrix in one tape pass).** diffsol's `sens_inplace` falls back to `_default_sens_inplace` and
  calls the `sens` closure once per coordinate at the same state, each a width-1 tape pass rebuilding a `BTreeMap`. `FirstOrderSensColumns`
  (`ode.rs`, used by `solve_ode_run` and `solve_ode_segment`) runs one width-`d` pass whose seed for coordinate `k` is exactly what the
  width-1 path seeds for `v = e_k`, and serves the other `d - 1` calls from a cache keyed on the state's bits. It declines, and the
  unchanged width-1 code runs, when `v` is not bit-for-bit a unit vector, when the wide pass fails, for `Smooth` covariates and for transit
  dosing. Test: `first_order_sens_columns_equal_the_width_one_passes_bitwise`. The attribution of the tape passes to the diffsol method that
  called them is `scripts/generic_ode_first_order_closures.py` (`reports/first_order_closures_*.json`).

<!-- stages-bitwise:start -->
| stage | case | optimizer | iterations | final objective | bitwise identical | baseline s | now s | change |
|---|---|---|---|---|---|---|---|---|
| 1: owned operations, state-leaf map reuse, recycled slots | warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 6.58 | 5.12 | -22.1% |
| 1: owned operations, state-leaf map reuse, recycled slots | warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 14.58 | 11.63 | -20.3% |
| 1: owned operations, state-leaf map reuse, recycled slots | mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 22.53 | 17.07 | -24.2% |
| 1: owned operations, state-leaf map reuse, recycled slots | mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 23.28 | 17.85 | -23.3% |
| 2: fixed-width second-order jets | warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 5.24 | 4.49 | -14.4% |
| 2: fixed-width second-order jets | warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 11.86 | 11.23 | -5.3% |
| 2: fixed-width second-order jets | mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 17.17 | 11.93 | -30.5% |
| 2: fixed-width second-order jets | mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 17.97 | 16.54 | -8.0% |
| 2c: unrolled higher-order products | warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 4.34 | 3.90 | -10.2% |
| 2c: unrolled higher-order products | warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 11.04 | 9.03 | -18.2% |
| 2c: unrolled higher-order products | mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 11.87 | 11.05 | -6.9% |
| 2c: unrolled higher-order products | mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 16.29 | 13.97 | -14.2% |
| 3: first-order sensitivity matrix in one pass | warfarin_ode_laplace | lbfgs | 37 | -43.37273688233221 | yes | 3.91 | 3.90 | -0.2% |
| 3: first-order sensitivity matrix in one pass | warfarin_ode_laplace | rtr | 28 | -43.37273693245484 | yes | 8.99 | 7.99 | -11.1% |
| 3: first-order sensitivity matrix in one pass | mm_oral_ode | lbfgs | 46 | -59.478790077933866 | yes | 11.00 | 10.99 | -0.0% |
| 3: first-order sensitivity matrix in one pass | mm_oral_ode | rtr | 21 | -59.4788121883171 | yes | 13.94 | 12.22 | -12.3% |
<!-- stages-bitwise:end -->

Second-order microseconds per step against FeRx's, at each stage (MANTRA's is the sampled solve-time share times median wall over steps;
FeRx's is section 6.1's):

<!-- stages-us:start -->
| stage | case | optimizer | second-order us/step now | FeRx second-order us/step | ratio |
|---|---|---|---|---|---|
| 1: owned operations, state-leaf map reuse, recycled slots | warfarin_ode_laplace | lbfgs | 5.63 | 1.07 | 5.3x |
| 1: owned operations, state-leaf map reuse, recycled slots | warfarin_ode_laplace | rtr | 7.06 | 1.07 | 6.6x |
| 1: owned operations, state-leaf map reuse, recycled slots | mm_oral_ode | lbfgs | 5.37 | 1.33 | 4.0x |
| 1: owned operations, state-leaf map reuse, recycled slots | mm_oral_ode | rtr | 5.90 | 1.33 | 4.4x |
| 2: fixed-width second-order jets | warfarin_ode_laplace | lbfgs | 3.86 | 1.07 | 3.6x |
| 2: fixed-width second-order jets | warfarin_ode_laplace | rtr | 5.35 | 1.07 | 5.0x |
| 2: fixed-width second-order jets | mm_oral_ode | lbfgs | 2.54 | 1.33 | 1.9x |
| 2: fixed-width second-order jets | mm_oral_ode | rtr | 3.89 | 1.33 | 2.9x |
| 2c: unrolled higher-order products | warfarin_ode_laplace | lbfgs | 3.60 | 1.07 | 3.4x |
| 2c: unrolled higher-order products | warfarin_ode_laplace | rtr | 5.07 | 1.07 | 4.7x |
| 2c: unrolled higher-order products | mm_oral_ode | lbfgs | 2.41 | 1.33 | 1.8x |
| 2c: unrolled higher-order products | mm_oral_ode | rtr | 3.38 | 1.33 | 2.5x |
| 3: first-order sensitivity matrix in one pass | warfarin_ode_laplace | lbfgs | 3.11 | 1.07 | 2.9x |
| 3: first-order sensitivity matrix in one pass | warfarin_ode_laplace | rtr | 4.73 | 1.07 | 4.4x |
| 3: first-order sensitivity matrix in one pass | mm_oral_ode | lbfgs | 2.46 | 1.33 | 1.9x |
| 3: first-order sensitivity matrix in one pass | mm_oral_ode | rtr | 3.28 | 1.33 | 2.5x |
<!-- stages-us:end -->

![stage 1](stage1_256.png)
![stage 2](stage2_256.png)
![stage 2c](stage2c_256.png)
![stage 3](stage3_256.png)
![first-order tape passes by closure](stage3_256_closures.png)

Not built: slot-indexed leaves at stage 1 (built later, section 6.7); a const-generic higher-order carrier, whose width depends on the grading
and varies by solve; a recorded tangent tape (bit-identical in principle, large to build).

### 6.3 Stage 4: the Jacobian-vector products from a dense Jacobian (gate E, landed)

After stage 3 the `jac` closure was most of the first-order solve's tape passes: diffsol evaluates the sensitivity right-hand side
`J s_i + S_i` for each of the `d` columns, and `J s_i` goes through the `jac` closure at the current state with an arbitrary vector. Counters
in the two first-order closures (`experiments/jac_call_counts.patch`, not in the tree; `reports/first_order_jac_call_counts.json`) showed
nearly every `jac` call is an arbitrary vector and every `jac` state was just seen by the preceding `sens` call, so one tape pass of width
`n + d` gives both the Jacobian and the sensitivity columns (`reports/first_order_jac_bench_*.json`, `examples/first_order_jac_bench.rs`:
the unit-vector columns, the fused Jacobian and the fused sensitivity columns are asserted bitwise equal to the separate passes before
timing).

**This changes bits**: a tape pass propagates the tangent through the expression graph, a dense product sums `J[i][k] s[k]` in column
order, and the two round differently. The evidence is therefore a tolerance, not the bitwise harness. `FirstOrderSensColumns::try_jvp`
(`ode.rs`; the diff against `6e3be3fe` is kept as `experiments/dense_jacobian.patch`; same exclusions as stage 3) caches the dense Jacobian
beside the sensitivity columns: a unit `v = e_k` is column `k`, which is bit for bit what the width-1 pass returns; any other finite `v` is
the dense product; a non-finite `v`, a non-finite Jacobian entry or a failed pass falls back to the tape code. `rhs` is untouched. Test:
`first_order_dense_jacobian_jvp_matches_the_tape`. Objective shift is new minus baseline in nats; the last three columns are the noise
reference, the baseline binary at `--generic-ode-rtol 1e-9` against itself at 1e-8 (`reports/dense_jacobian_256.json`,
`scripts/generic_ode_dense_jacobian_256.py`; baseline the stage 3 release build `6e3be3fe`, one thread, 300 iterations, median of 3
alternating runs):

<!-- dense-jacobian:start -->
| case | optimizer | baseline s | now s | change | iterations (base / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. | rtol 1e-9 per-iteration diff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 3.99 | 3.95 | -1.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 | 1.8e-03 |
| warfarin_ode_laplace | rtr | 8.06 | 7.31 | -9.3% | 28 / 28 | +4.1e-13 | 2.9e-11 | 5.4e-06 | -2.5e-08 | 6.4e-08 | 4.8e-05 |
| mm_oral_ode | lbfgs | 10.99 | 10.96 | -0.3% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 | 2.6e-02 |
| mm_oral_ode | rtr | 11.97 | 10.55 | -11.9% | 21 / 21 | +2.2e-13 | 2.0e-10 | 4.5e-07 | +3.1e-07 | 1.4e-06 | 1.9e-04 |
<!-- dense-jacobian:end -->

![dense Jacobian: wall time and the optimum](dense_jacobian_256.png)

The `lbfgs` rows are unchanged because its adjoint path takes almost no first-order solves. Where the first-order tape time goes after the
stage:

<!-- dense-closures:start -->
| case | build | tape share of first-order solve | rhs | jac | sens (batched columns) | first-order share of `rtr` solve time |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | stage 3 | 77% | 10% | 72% | 17% | 18% |
| mm_oral_ode | stage 3 | 75% | 16% | 68% | 15% | 25% |
| warfarin_ode_laplace | stage 4 | 48% | 57% | 0% | 43% | 8% |
| mm_oral_ode | stage 4 | 48% | 59% | 0% | 41% | 12% |
<!-- dense-closures:end -->

![first-order tape passes by closure](dense_jacobian_256_closures.png)

**Gate E, decided: landed as the default.** It is the only stage of gate D that gives up bit-identity with the previous build, so the choice was
the user's (options were land, keep only `experiments/dense_jacobian.patch`, or drop). Not covered, so the claim stays narrow: two benchmark
cases at their starting points, one `rtr` and one `lbfgs` configuration each; `Smooth`-covariate and transit models (excluded, unchanged); one
fit for the noise reference. The dense product's rounding difference is about 1e-16 relative per call; why a fit this long does not
amplify it into the optimum is shown here, not proved.

### 6.4 Gate C: the derivative-slot tolerance as a relative factor (landed at 100)

`GenericOdeTolerances::deriv_atol_factor` (`--generic-ode-deriv-atol-factor`, env `MANTRA_ODE_DERIV_ATOL_FACTOR` for the FeRx fixed-point
harness): the derivative slots of the second- and higher-order solves (offset != 0 of each compartment chunk, `augmented_atol` in `ode.rs`)
get an absolute tolerance of `factor x atol`; the value slots keep `atol` and `rtol` is untouched. The first-order sensitivity solves, the
value-only solves and the adjoint are unchanged. The default is **100** (derivative `atol` 1e-8 at the default `atol`); `factor = 1`
reproduces the uniform vector of every earlier build bit for bit (the identity table).

**It is relative to `atol` on purpose.** An absolute 1e-6 would act as a floor: a user who tightens `atol` to 1e-12 would still get 1e-6 on
every derivative slot. One caveat stays: `rtol` governs a derivative slot only where its magnitude exceeds `factor x atol / rtol`, and diffsol
chooses each step from one error norm over every slot, so loosening the derivative weights also lets the value slots take larger steps. That is
why the shift against a tight reference is the evidence, not the slot split.

![derivative atol factor](deriv_atol_default_256.png)

**Factor against factor 1** (`reports/deriv_atol_default_256.json`; one thread, 300 iterations; wall is the median of 3 alternating runs at
the benchmark start and one run at the perturbed start; the last columns are the same quantities for `--generic-ode-rtol 1e-9` against 1e-8
at factor 1):

<!-- atol-factor:start -->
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
<!-- atol-factor:end -->

![objective shift against a tight reference](deriv_atol_default_256_convergence.png)

<!-- atol-convergence:start -->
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
<!-- atol-convergence:end -->

<!-- atol-identity:start -->
Identity point (factor 1 against the build before the factor):

| case | optimizer | objective trace bitwise | fitted model bitwise | solver counts equal |
|---|---|---|---|---|
| warfarin_ode_laplace | rtr | True | True | True |
| warfarin_ode_laplace | lbfgs | True | True | True |
| mm_oral_ode | rtr | True | True | True |
| mm_oral_ode | lbfgs | True | True | True |
<!-- atol-identity:end -->

**Why 1e3 was not landed: the oracle error table.** `crates/mantra-engine/tests/initial_state_error_table.rs` compares the default-policy
`generic_ode` value, gradient, Hessian and third derivative with an independent oracle on a baseline + dose + full and partial reset
scenario. Its bounds (1e-8, 1e-7, 1e-6, 1e-6) were set about two orders above the errors measured when it was built. The scaled error against
the oracle by factor, with the policy's `deriv_atol_factor` set for each row and the bounds untouched
(`generic_ode_error_by_derivative_atol_factor` in that file; `reports/deriv_atol_oracle_error.json`):

<!-- deriv-atol-oracle:start -->
| factor (derivative atol) | value | gradient | Hessian | third | inside the bounds? |
|---|---:|---:|---:|---:|---|
| 1 (1e-10, every earlier build) | 7.3e-10 | 9.1e-9 | 5.6e-8 | 8.1e-8 | yes, margin 11.0x |
| 10 (1e-9) | 1.6e-9 | 2.0e-8 | 1.2e-7 | 1.8e-7 | yes, margin 5.0x |
| 30 (3e-9) | 2.2e-9 | 2.7e-8 | 1.8e-7 | 2.5e-7 | yes, margin 3.6x |
| **100 (1e-8, landed)** | 3.2e-9 | 4.1e-8 | 2.8e-7 | 3.8e-7 | yes, margin 2.4x |
| 300 (3e-8) | 5.1e-9 | 6.4e-8 | 4.2e-7 | 6.0e-7 | yes, margin 1.5x |
| 1000 (1e-7) | 9.1e-9 | 1.1e-7 | 8.1e-7 | 1.1e-6 | **no: gradient, third over the bound** |
| bound | 1.0e-8 | 1.0e-7 | 1.0e-6 | 1.0e-6 |  |
<!-- deriv-atol-oracle:end -->

The errors grow smoothly, about a factor of 10 from factor 1 to 1e3, **including the value slot**: the derivative weights enter the same
step-error norm, so a looser derivative tolerance also loosens the value. That is the answer to whether the factor leaves the user's
`rtol`/`atol` alone: not entirely, and the size is in this table. The fit-level evidence did not show it; the oracle check did. 300 also fits
the bounds but with a smaller margin on the gradient and third-order checks for a few percent more wall, so the default is 100 (a judgment;
300 is a smaller step along the same curve, not a different design). The higher-order oracle report
([`validation/ode/README.md`](../ode/README.md)) moved with the default for the same reason, and `occasion_dose_paths_golden.json` was
regenerated (five `generic_ode_bolus` keys, nothing else).

**The scan at 10, 100 and 300** (the landed factor's fit-level evidence, `reports/deriv_atol_scan_256.json`):

![derivative atol factor scan](deriv_atol_scan_256.png)

<!-- atol-scan:start -->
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
<!-- atol-scan:end -->

* `lbfgs` is not a clean reference: its outer noise-floor stop (section 5, stage 4) moves the optimum and its iteration count wanders with
  the tolerance, so its rows (objective shifts above the gate on `mm_oral_ode`, comparable to the `rtol` 1e-9 control's own) are that
  optimizer's noise, and its wall changes are partly those changed iteration counts. They are not claimed as a gain.
* The higher-order oracle report of `validation/ode` and `occasion_dose_paths_golden.json` moved with the default; both were regenerated.

**Closing the gaps (factor 100).** Three gaps were disclosed when gate C landed; none changes the default.

1. **The #250 per-subject mode cells and the FeRx fixed-point gates** (`validation/scripts/generic_ode_deriv_atol_250_cells.py`; the two
   `generic_ode` FeRx cases at `MANTRA_ODE_DERIV_ATOL_FACTOR=100` (the default) and `=1` (the identity point), compared with each other and with
   the committed rows, then the factor-100 rows put in place and `verify_ferx_report.py` run against FeRx;
   `reports/deriv_atol_250_cells.json`):

<!-- atol-cells:start -->
verify_ferx_report.py with the factor-100 rows in place: `OK: 61126 rows, 1374 cells, all gates pass, 6 negative controls trip` (exit 0)

**warfarin_ode_laplace**

924 MANTRA rows, 40 mode_converged cells, 0 not converged at factor 100.

| quantity | max diff vs factor 1 | max diff vs committed (pre-gate-C) |
|---|---|---|
| hessian | 7.05e-08 | 3.36e-06 |
| laplace_subject | 8.95e-09 | 1.69e-07 |
| log_det_hessian | 7.41e-11 | 4.00e-09 |
| mode_eta | 1.62e-10 | 5.62e-09 |
| mode_gradient_norm | 4.18e-10 | 5.79e-06 |
| mode_q | 1.70e-09 | 3.50e-08 |
| objective_total | 8.93e-10 | 3.90e-08 |
| objective_total_jitter_removed | 8.93e-10 | 3.90e-08 |
| observed_negative_hessian | 2.30e-10 | 1.31e-08 |
| population_gradient | 8.80e-06 | 2.62e-05 |
| q_at_eta | 1.70e-09 | 1.07e-07 |
| score | 2.02e-08 | 5.56e-06 |

mode_converged changed vs factor 1: 0, vs committed: 0; missing rows: 0 / 0

**mm_oral_ode**

1224 MANTRA rows, 80 mode_converged cells, 0 not converged at factor 100.

| quantity | max diff vs factor 1 | max diff vs committed (pre-gate-C) |
|---|---|---|
| hessian | 3.28e-07 | 3.28e-07 |
| laplace_subject | 1.58e-07 | 1.58e-07 |
| log_det_hessian | 8.61e-10 | 8.61e-10 |
| mode_eta | 2.05e-09 | 2.05e-09 |
| mode_gradient_norm | 2.73e-08 | 2.73e-08 |
| mode_q | 3.36e-07 | 3.36e-07 |
| objective_total | 1.04e-08 | 1.04e-08 |
| objective_total_jitter_removed | 1.04e-08 | 1.04e-08 |
| observed_negative_hessian | 1.36e-08 | 1.36e-08 |
| population_gradient | 8.80e-05 | 8.80e-05 |
| q_at_eta | 3.36e-07 | 3.36e-07 |
| score | 2.74e-07 | 2.74e-07 |

mode_converged changed vs factor 1: 0, vs committed: 0; missing rows: 0 / 0
<!-- atol-cells:end -->

2. **The directional first-order solves.** `SolveOrder::Directional` and `ConditionalModeDirectional` telemetry on `rtr` and `lbfgs` fits of
   both cases on the integrator backend, with and without uncertainty (eight fits), made no solves, while the second- and higher-order solves ran. The solves exist
   (issues #128/#130 Hessian-vector paths) but no default fit or uncertainty run reaches them, so leaving their `atol` uniform changes nothing
   measurable; nothing was built (`generic_ode_directional_solves.py`, `reports/directional_solves.json`):

<!-- directional-solves:start -->
| case | optimizer | run | second-order solves | higher-order solves | directional solves | conditional-mode directional solves |
|---|---|---|---:|---:|---:|---:|
| warfarin_ode_laplace | rtr | fit only | 1,747 | 290 | 0 | 0 |
| warfarin_ode_laplace | rtr | fit and uncertainty | 1,825 | 300 | 0 | 0 |
| warfarin_ode_laplace | lbfgs | fit only | 3,188 | 330 | 0 | 0 |
| warfarin_ode_laplace | lbfgs | fit and uncertainty | 3,266 | 340 | 0 | 0 |
| mm_oral_ode | rtr | fit only | 2,991 | 440 | 0 | 0 |
| mm_oral_ode | rtr | fit and uncertainty | 3,208 | 460 | 0 | 0 |
| mm_oral_ode | lbfgs | fit only | 6,368 | 760 | 0 | 0 |
| mm_oral_ode | lbfgs | fit and uncertainty | 6,585 | 780 | 0 | 0 |
<!-- directional-solves:end -->

   If a future path starts calling them, the first-order layout (value at offset 0, `k` tangents after) takes the same
   `i % chunk_len` rule as `augmented_atol`.
3. **The convergence grid at factor 100** (`generic_ode_deriv_atol_default_256.py --convergence --convergence-factors 1,100,1e4`, `rtr`,
   benchmark start, `rtol`/`atol` tightened together against a fit at `rtol` 1e-11 / `atol` 1e-13; `reports/deriv_atol_default_256_f100.json`):

![convergence at factor 100](deriv_atol_default_256_f100_convergence.png)

<!-- atol-f100:start -->
| case | start | optimizer | factor (deriv. atol) | wall s | vs factor 1 | iterations (ref / now) | objective shift (nats) | max param. dev. | max per-iteration objective diff | rtol 1e-9 objective shift | rtol 1e-9 param. dev. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | init_eta0 | rtr | 1 (1e-10) | 7.32 | +0.0% | 28 / 28 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | rtr | 100 (1e-08) | 5.87 | -19.8% | 28 / 28 | -5.8e-08 | 5.5e-08 | 6.2e-05 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 1 (1e-10) | 3.93 | +0.0% | 37 / 37 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | init_eta0 | lbfgs | 100 (1e-08) | 3.31 | -15.8% | 37 / 39 | -1.1e-07 | 2.8e-04 | 1.9e-03 | -8.7e-08 | 2.6e-04 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 1 (1e-10) | 10.43 | +0.0% | 42 / 42 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | rtr | 100 (1e-08) | 8.42 | -19.3% | 42 / 42 | -5.8e-08 | 5.5e-08 | 1.2e-04 | -2.5e-08 | 6.4e-08 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 1 (1e-10) | 3.89 | +0.0% | 36 / 36 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -5.2e-07 | 6.8e-04 |
| warfarin_ode_laplace | perturbed_eta0 | lbfgs | 100 (1e-08) | 3.27 | -15.9% | 36 / 37 | -3.7e-07 | 6.1e-04 | 5.8e-02 | -5.2e-07 | 6.8e-04 |
| mm_oral_ode | init_eta0 | rtr | 1 (1e-10) | 10.63 | +0.0% | 21 / 21 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | rtr | 100 (1e-08) | 8.55 | -19.6% | 21 / 21 | -5.3e-07 | 1.7e-05 | 4.5e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | init_eta0 | lbfgs | 1 (1e-10) | 11.18 | +0.0% | 46 / 46 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | init_eta0 | lbfgs | 100 (1e-08) | 9.18 | -17.9% | 46 / 42 | +4.0e-05 | 3.9e-04 | 2.7e-01 | -2.1e-05 | 4.8e-04 |
| mm_oral_ode | perturbed_eta0 | rtr | 1 (1e-10) | 10.60 | +0.0% | 22 / 22 | +0.0e+00 | 0.0e+00 | 0.0e+00 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | rtr | 100 (1e-08) | 8.52 | -19.6% | 22 / 22 | -5.3e-07 | 1.7e-05 | 2.4e-04 | +3.1e-07 | 1.4e-06 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 1 (1e-10) | 11.00 | +0.0% | 50 / 50 | +0.0e+00 | 0.0e+00 | 0.0e+00 | -2.0e-05 | 5.8e-04 |
| mm_oral_ode | perturbed_eta0 | lbfgs | 100 (1e-08) | 9.92 | -9.8% | 50 / 54 | +1.7e-05 | 3.9e-04 | 7.2e-03 | -2.0e-05 | 5.8e-04 |

Convergence, `rtr`, benchmark point, shift against a fit at rtol 1e-11 / atol 1e-13 (factor 1):

| case | rtol | atol | factor | objective shift (nats) | max param. dev. | wall s |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 1e-08 | 1e-10 | 1 | +2.62e-08 | 6.5e-08 | 7.3 |
| warfarin_ode_laplace | 1e-08 | 1e-10 | 100 | -3.15e-08 | 1.2e-07 | 5.9 |
| warfarin_ode_laplace | 1e-08 | 1e-10 | 10000 | -1.51e-06 | 6.9e-07 | 4.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 1 | -5.61e-09 | 1.4e-09 | 9.8 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 100 | -6.91e-09 | 8.7e-09 | 7.9 |
| warfarin_ode_laplace | 1e-09 | 1e-11 | 10000 | -3.94e-08 | 1.5e-07 | 6.5 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 1 | +3.50e-10 | 2.0e-10 | 13.3 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 100 | -3.42e-10 | 2.3e-09 | 10.8 |
| warfarin_ode_laplace | 1e-10 | 1e-12 | 10000 | -1.49e-08 | 8.4e-09 | 8.8 |
| mm_oral_ode | 1e-08 | 1e-10 | 1 | -2.98e-07 | 1.5e-06 | 10.5 |
| mm_oral_ode | 1e-08 | 1e-10 | 100 | -8.26e-07 | 1.6e-05 | 8.5 |
| mm_oral_ode | 1e-08 | 1e-10 | 10000 | +1.82e-07 | 5.7e-06 | 7.0 |
| mm_oral_ode | 1e-09 | 1e-11 | 1 | -4.96e-08 | 6.4e-08 | 14.6 |
| mm_oral_ode | 1e-09 | 1e-11 | 100 | -7.42e-08 | 1.2e-06 | 11.6 |
| mm_oral_ode | 1e-09 | 1e-11 | 10000 | -3.64e-07 | 2.0e-06 | 9.7 |
| mm_oral_ode | 1e-10 | 1e-12 | 1 | -1.36e-09 | 1.3e-08 | 20.6 |
| mm_oral_ode | 1e-10 | 1e-12 | 100 | -3.58e-09 | 1.5e-07 | 16.4 |
| mm_oral_ode | 1e-10 | 1e-12 | 10000 | +2.90e-09 | 6.4e-08 | 13.5 |
<!-- atol-f100:end -->

   The objective shift falls with the tolerance on both cases (no plateau at factor 100, where a fixed floor would leave a flat 1e-6); factor
   1e4 is flat or non-monotone on `mm_oral_ode`, which is the cost the landed factor does not pay.

**Gate C, decided: landed at factor 100.** The options at the first gate were 1e4 (the 1e-6 of the early environment-variable experiment), 1e3,
opt-in only and dropping it; the user chose 1e3, then, when the oracle table failed at 1e3, chose to measure 1e2 first with the rule "the
largest factor whose oracle errors stay inside the existing bounds, else opt-in". 300 satisfies that rule narrowly; 100 was chosen for the
margin. `--generic-ode-deriv-atol-factor 1` restores the previous behaviour exactly. Gate C's claim stays "two benchmark cases plus the FeRx
`generic_ode` cells", with the oracle error table as the accuracy bound. Not covered: other models and kernels (non-`generic_ode` kernels do
not read the setting) and the split of the objective shift between value slots and derivative slots (it needs an engine hook).

### 6.5 Gate A: a cheaper curvature model for `rtr` (landed opt-in)

The default `rtr` Hessian costs, per subject at the conditional mode, the second-order IFT Hessian of the conditional NLL plus the exact
Hessian of `0.5 log|H_i|`, which needs the `GradingPolicy::Hessian` fourth-order jet; the log-determinant *gradient* needs only the narrow
`Gradient`-graded third-order jet. `rtr_jet_grading_bench` (`crates/mantra-api/examples`, `reports/rtr_jet_grading_*.json`; one thread, best
of 3, at each subject's converged mode at the benchmark start point) times both:

<!-- rtr-jet-grading:start -->
| case | subjects | second-order joint pass, all subjects (ms) | Gradient-graded third-order jet (ms) | Hessian-graded fourth-order jet (ms) | fourth over third |
|---|---:|---:|---:|---:|---:|
| warfarin_ode_laplace | 10 | 4 | 30 | 115 | 3.8x |
| mm_oral_ode | 20 | 6 | 58 | 200 | 3.4x |
<!-- rtr-jet-grading:end -->

Variants (the log-determinant *gradient* is the same formula in all; across the two jets it agrees to the solver tolerance, not bit for bit):

* `excluded`: drop `0.5 d2 log|H_i|`, build the Gradient-graded jet only. The Newton model is then the profiled conditional-NLL Hessian.
* `adaptive`: start from `excluded`; after three consecutive accepted steps whose exact gradient change the Hessian predicts to worse than
  10% (`||y - 0.5 (H_k + H_k+1) s|| / ||y||`, free since both Hessians and gradients are in hand), recompute the exact Hessian at that point and
  use it for the rest of the fit. The 10% and three steps were read off an exploratory mismatch trace (scratch, not committed).
* `excluded_sr1`: `excluded` plus a symmetric-rank-one correction learned from the exact gradient differences (the repair that worked for
  `LogDetCurvature::Secant` in the IOV joint fitter). A negative result: dropped.
* A `trace_product` variant (keep `-0.5 tr(X_b X_a)`, drop only `0.5 tr(H^-1 d2G)`) was tried on the two `generic_ode` cases in single runs and
  dropped as never better than `excluded` (in the patch, not in the harness; not a committed report).

`generic_ode_rtr_curvature_256.py` runs every FeRx-comparison case that `rtr` can fit, at start points 0 and 2, `rtr`, one thread, 300
iterations, no uncertainty; the two `generic_ode` cases are timed 3 times alternating, the rest once (so the small cases' wall times are noise
level). `exact` is the experiment binary with the switches off; the closure variants live in `experiments/gate_a_curvature.patch` (applies to
commit `95f6d895`). Totals over the fitted case/start pairs (the per-case table is `reports/rtr_curvature_256_tables.md`, data
`reports/rtr_curvature_256.json`):

![rtr curvature](rtr_curvature_256.png)

<!-- rtr-curvature:start -->
Totals over the fitted case/start pairs (converged / fits, wall s, iterations):

| subset | variant | converged | wall s | iterations |
|---|---|---|---|---|
| generic_ode cases | baseline | 4 / 4 | 31.9 | 113 |
| generic_ode cases | exact | 4 / 4 | 31.8 | 113 |
| generic_ode cases | excluded | 4 / 4 | 19.5 | 114 |
| generic_ode cases | adaptive | 4 / 4 | 19.5 | 114 |
| generic_ode cases | excluded_sr1 | 4 / 4 | 32.0 | 253 |
| generic_ode cases | landed_exact | 4 / 4 | 31.9 | 113 |
| generic_ode cases | landed_adaptive | 4 / 4 | 19.4 | 114 |
| all fitted | baseline | 39 / 41 | 134.6 | 1517 |
| all fitted | exact | 39 / 41 | 133.7 | 1517 |
| all fitted | excluded | 35 / 41 | 96.6 | 2410 |
| all fitted | adaptive | 38 / 40 | 97.1 | 1398 |
| all fitted | excluded_sr1 | 34 / 41 | 113.5 | 3118 |
| all fitted | landed_exact | 39 / 41 | 134.3 | 1517 |
| all fitted | landed_adaptive | 38 / 40 | 97.0 | 1398 |

`exact` objective trace equals HEAD's bit for bit on 41 of 41 fitted pairs.
The landed build with the flag absent (`landed_exact`) equals HEAD's on 41 of 41.

`excluded` loses 4 of the fits `exact` converges on the analytic kernels: `dose_rate_mixed` start 0, `dose_rate_mixed` start 2, `oral_with_lagtime_additive` start 2, `warfarin_ss_prehistory` start 2.
<!-- rtr-curvature:end -->

**Findings.**

* On the two `generic_ode` cases `excluded` is a clean win in wall time at the same optimum (the table), and never triggers the `adaptive`
  switch there, so `adaptive` is the same fit.
* `excluded` is not safe in general: on analytic kernels it fails to converge where `exact` does (the totals above show the lost fits) and
  costs many more iterations on several others (the same linear tail `LogDetCurvature::Excluded` showed in the IOV fitter).
* `adaptive` recovers all but one of the fits `exact` converges. It keeps `excluded`'s wall win only where it never switches, so the trigger is
  conservative.
* **`adaptive` is not equivalent to `exact`: `warfarin_ss_prehistory`.** Start 2 converges under `exact` and **errors** under `adaptive` (a
  matrix not numerically positive definite); start 0 fails under both but ends at a different, worse objective. The cheap phase's accepted
  steps change the path, on a case `exact` itself converges on only one start of two. It is the one disclosed loss.
* `oral_with_lagtime` start 2 does not converge under any variant (it does not at HEAD); start 0 errors for every variant (subject 10's
  log-determinant matrix is not positive definite at the start). Not fitted by `rtr` here, same error for every variant: the three small-sample
  cases (more Omega parameters than subjects) and the IOV cases.

**What this establishes.** `excluded` / `adaptive` save a large share of `rtr` wall on the two `generic_ode` benchmark cases at a fixed optimum.
Neither is shown safe as a default: `adaptive` loses one convergence on the analytic kernels, the `generic_ode` evidence is two models at two
starts each, and not tested are other `generic_ode` models (a lag or rate-limited absorption model is the analogue of `dose_rate_mixed`, where
`excluded` fails), `lbfgs` and `fisher`/`natural-gradient` (they do not use this Hessian), uncertainty runs, and a larger sample of starts.
**Decision (the user's): `adaptive` lands as an opt-in policy field; `exact` stays the default.**

**Landed: `RuntimePolicy::rtr_curvature`** (CLI `mantra fit --rtr-curvature exact|adaptive`):

* `RuntimePolicy::rtr_curvature: RtrCurvature { Exact (default), Adaptive }`, omitted from a serialized policy when `Exact`, so every existing
  policy document and hash is unchanged. The switch is per fit and local to `rtr`'s loop: it sets the internal, never-serialized
  `RuntimePolicy::logdet_hessian = LogDetHessianModel::Excluded` on a private copy of the policy for the Hessian it builds, then `Exact` after
  the switch. Mode searches, the objective, the final evaluation and reported uncertainty see the caller's policy, so reported uncertainty
  always uses the exact Hessian.
* Rejected, not ignored: any optimizer other than `rtr`, the `implicit-adjoint` backend, and `population_mixture` (nothing there would read it).
* A fit with `adaptive` says which curvature it ended on in `boundary_diagnostics`.
* Evidence, same harness with the landed binary: the flag absent equals HEAD's objective trace bit for bit on every fitted pair, and
  `--rtr-curvature adaptive` reproduces the patch's `adaptive` on every one (same iteration count, convergence and switch iteration), including
  the one disclosed loss (the last lines of the per-case tables).
* Tests: `excluded_logdet_hessian_keeps_the_gradient_and_drops_exactly_the_logdet_curvature`,
  `gradient_change_mismatch_measures_the_unexplained_share_of_the_gradient_change`, `the_cheap_curvature_monitor_needs_three_consecutive_mispredictions`,
  `rtr_adaptive_curvature_reaches_the_exact_optimum_and_reports_its_phase`, `rtr_adaptive_curvature_is_rejected_where_nothing_would_read_it`, and the
  policy serialization test. The gradient is not bit-identical across the two jets (different widths, so the adaptive stepper's shared error norm
  picks different steps); only `exact` is bit-identical to HEAD.

### 6.6 Converged modes handed to the closure and the metric blocks, and the mode predictor

`SubjectModeCache::set_verified_modes` opens a scope around `rtr`'s closure and metric assembly at each accepted point: every subject whose
search ended on its gradient criterion (`converged`, not `stopped_at_noise_floor`) is recorded as a mode those calls may take as given. Inside
the scope the Laplace closure skips the second-order solve that only re-checked the mode, the Omega and residual metric blocks do the same, and
the two blocks share one linearization (one first-order solve per subject instead of two). Outside a scope nothing changes; `rtr` opens one only
for a plan without `population_mixture` and never at the start point. The cache's contract is documented on the method and cannot be checked by
the cache. The removed second-order solves are the narrow eta-only ones, so the wall gain is smaller than the solve counts suggest.

**There is no scope at the start point** (a start-point scope was tried and removed; History). The closure rebuilds its model from chart
coordinates, so at the start it runs on a value one ulp off the file's, and the modes of `initial` are not the modes of that model. Every later
point's model is itself the chart rebuild, so there the scope is exact. Tests: `verified_modes_change_no_bit_of_the_closure_or_the_metrics_and_are_really_consulted` and
`verified_mode_scope_covers_converged_subjects_shares_once_and_clears`.

`generic_ode_verified_modes_256.py` (before: the `6b73be2e` build, after: the tree; every case `rtr` can fit, start points 0 and 2, exact and
`adaptive` arms; `reports/verified_modes_256.json`, `_tables.md`), and the uncertainty check with the opt-in policy
(`generic_ode_uncertainty_pred_256.py`: `fit` hands its own policy to the uncertainty estimate, so a flag leaking into it would show as a
difference from `mantra uncertainty` on the same fit result):

<!-- verified:start -->
Bit-identical objective trace and fitted model on 81 of 81 fitted case / start / arm combinations.
`generic_ode` cases, `exact` arm: 31.1 s to 28.3 s (-9%) over 4 fits.
`generic_ode` cases, `adaptive` arm: 18.9 s to 16.1 s (-15%) over 4 fits.

| case | converged (default / opt-in) | objective default | objective opt-in | embedded vs stand-alone uncertainty, same optimum: max relative difference |
|---|---|---|---|---|
| warfarin_ode_laplace | True / True | -43.37273699 | -43.37273701 | 0.00e+00 |
| mm_oral_ode | True / True | -59.47881272 | -59.47881272 | 0.00e+00 |
<!-- verified:end -->

**The predictor.** Most of a warfarin exact-`rtr` fit's second-order solves are conditional-mode search iterations (the mode-iteration column
of `reports/predictor_256.json` against the second-order solve count of `reports/verified_modes_256.json`), so the lever is the number of mode
iterations per trial evaluation; the project already has the tool for it, the IFT predictor-corrector of issue #138
(`--eta-predictor accepted-step`, opt-in, wired into `rtr` since #142). Two restrictions kept it from helping: `rtr` opened no verified-mode
scope with the predictor on, and `rtr_curvature: adaptive` rejected it. Both were conservative, not necessary: the scope covers the modes the
trial evaluation converged however it was seeded. Now `rtr` opens the scope with the predictor on (only `population_mixture` still opts out),
the sensitivity closure is called with the curvature policy, and `validate_rtr_curvature_policy` no longer rejects `eta_predictor`. Test:
`rtr_adaptive_curvature_composes_with_the_eta_predictor`. `generic_ode_predictor_256.py` (`reports/predictor_256.json`; every case `rtr` can fit,
start points 0 and 2, four arms, one thread; median of 3 on the two `generic_ode` cases):

![predictor wall and mode iterations](predictor_256.png)

<!-- predictor:start -->
| case | start | `exact` (s) | `exact+pred` (s) | `adaptive` (s) | `adaptive+pred` (s) | mode iterations `exact` / `exact+pred` | all converged |
|---|---:|---:|---:|---:|---:|---:|---|
| warfarin_ode_laplace | 0 | 5.18 | 4.87 | 2.74 | 2.40 | 1,441 / 1,070 | yes |
| warfarin_ode_laplace | 2 | 7.43 | 6.93 | 3.86 | 3.34 | 2,220 / 1,563 | yes |
| mm_oral_ode | 0 | 7.37 | 6.89 | 4.24 | 3.79 | 2,513 / 1,896 | yes |
| mm_oral_ode | 2 | 7.43 | 6.92 | 4.29 | 3.82 | 2,603 / 1,953 | yes |

`exact+pred` against `exact`: same convergence flag on 39 of 41 case / start pairs, objective within 3e-06 (relative) on 38, more iterations on 5.
`adaptive+pred` against `adaptive`: same convergence flag on 40 of 40 case / start pairs, objective within 3e-06 (relative) on 39, more iterations on 2.
`generic_ode` cases, `exact`: 27.4 s over 4 fits, 8777 mode iterations.
`generic_ode` cases, `exact+pred`: 25.6 s over 4 fits, 6482 mode iterations.
`generic_ode` cases, `adaptive`: 15.1 s over 4 fits, 8845 mode iterations.
`generic_ode` cases, `adaptive+pred`: 13.3 s over 4 fits, 6485 mode iterations.

The predictor scope (`reports/predictor_scope_256.json`): Bit-identical objective trace and fitted model on 41 of 41 fitted case / start / arm combinations.
<!-- predictor:end -->

* On the `generic_ode` cases the predictor takes time off the exact arm and more off `adaptive`, with the same iteration count and
  convergence, and cuts the mode iterations (the last column); the gain in wall time is smaller than the gain in iterations because a mode
  iteration is a narrow eta-only solve, the cheapest solve there is.
* The scope is a free speed-up over the old predictor path, bit for bit (the predictor-scope line above).
* **The predictor is not free elsewhere, and it stays opt-in.** On the analytic kernels it changes the convergence flag or the iteration count on
  a few pairs (`oral_with_lagtime_additive` start 2, `warfarin_ss_prehistory` starts 0 and 2, `oral_with_lagtime` start 2, `one_cpt_infusion`
  start 2); all are behaviours of the existing predictor, which the scope leaves bit-identical. Off the two `generic_ode` cases the points sit on
  the line in the figure, so a default would not be earned.

**Verdict.** The recommended `generic_ode` configuration is `--rtr-curvature adaptive --eta-predictor accepted-step`, within a small factor of FeRx
on both cases at the cost of two opt-in flags (the gap table in section 1 has the arms; the predictor table the four combinations). Making either
the default is a separate decision this page does not take.

### 6.7 The jet right-hand sides: indexed leaves and a stack first-order carrier (commit `0211d8f3`, bit-identical)

* **Indexed leaves.** A tape's `Fixed` / `RandomEffect` / `State` ops used to look their value up in an id-keyed `BTreeMap` per op per call
  (a string comparison each). Each op now also carries its leaf's index, `ExecutableModelPlan::ode_tape_leaf_ids` lists the ids in that order,
  and `ode_tape_forward_indexed` takes the leaves as slices. The map entry stays (about 20 cold call sites use it) and reads the same value for
  the same op. Used by the fixed-width second-order right-hand side (`FixedWidthRhs`) and by the first-order sensitivity pass below. The leaf
  numbering is done after lowering, not during it: a first version counted at push time and was wrong for a `select`'s branches, which
  `indexed_tape_entry_matches_the_map_entry_and_reports_a_missing_leaf_the_same_way` caught.
* **A stack first-order carrier.** `FirstOrderFixed<W>` mirrors `ForwardValue`'s operations with the derivatives in `[f64; W]`. It runs
  `FirstOrderSensColumns`' one tape pass per distinct state (the pass stage 3 made the hot first-order tape work). Widths 2 to 12 are
  instantiated; a wider pass, or a tape with a `sin` / `cos` / `tan` op, stays on `ForwardValue`. The reason for the trigonometry exception is a
  finding worth keeping: `sin_outer` returns `[sin x, cos x, ...]` from one function, and when the optimizer inlines it into a carrier the result
  can differ from the stand-alone `sin` by one unit in the last place (macOS libm, `x = 0.6690603093755458`). `FirstOrderFixed` therefore computes
  its own sine and cosine as separate calls, and the guard keeps a trigonometric tape on the carrier whose bits every other path is held to.
* **Not built: `compose_scalar_owned`.** It is a small share of the *jet product* time in the profiles, and the product kernel is a fraction of self
  time, so the whole function is a bound of a percent or two of wall before any improvement of it (a bound from the profile shares, not a measurement).

`generic_ode_jet_rhs_256.py` rebuilds `reports/jet_rhs_256_tables.md` and `jet_rhs_256.png` from the committed reports
(`first_order_fixed_bench_<case>.json`, `fixed_jet_tape_bench_indexed_<case>.json`, `jet_rhs_AC_256.json`, `jet_rhs_256_invariance.json`). One tape
pass (best of 5, one thread, ns), fits before and after (`generic_ode_verified_modes_256.py --name jet_rhs_AC_256`: before is `0211d8f3^`, after is
`0211d8f3`; every case `rtr` can fit, start points 0 and 2, exact and `adaptive`; median of 3 on the two `generic_ode` cases) and the `lbfgs` / `rtr`
start-point comparison:

![jet right-hand sides: one tape pass and whole fits](jet_rhs_256.png)

<!-- jet-rhs:start -->
| case | pass | today (id-keyed maps) | indexed leaves | stack carrier + indexed leaves | total |
|---|---|---|---|---|---|
| warfarin_ode_laplace | first order, width 1 (`ForwardValue`) | 287 | 264 | 55 | 5.20x |
| warfarin_ode_laplace | first order, width 8 (`ForwardValue`) | 324 | 299 | 225 | 1.44x |
| warfarin_ode_laplace | second order, width 3 (`SecondOrderFixed`, already the carrier) | 352 | 337 | (not applicable) | 1.05x |
| mm_oral_ode | first order, width 1 (`ForwardValue`) | 255 | 237 | 50 | 5.06x |
| mm_oral_ode | first order, width 8 (`ForwardValue`) | 293 | 281 | 208 | 1.41x |
| mm_oral_ode | second order, width 2 (`SecondOrderFixed`, already the carrier) | 218 | 207 | (not applicable) | 1.05x |

| case | start | arm | before s | after s | change | trace and model bit-equal | solves per order equal |
|---|---|---|---|---|---|---|---|
| mm_oral_ode | 0 | exact | 7.87 | 7.57 | -4% | True | True |
| mm_oral_ode | 0 | adaptive | 4.65 | 4.39 | -6% | True | True |
| mm_oral_ode | 2 | exact | 7.77 | 7.48 | -4% | True | True |
| mm_oral_ode | 2 | adaptive | 4.63 | 4.38 | -5% | True | True |
| warfarin_ode_laplace | 0 | exact | 5.27 | 5.10 | -3% | True | True |
| warfarin_ode_laplace | 0 | adaptive | 2.86 | 2.77 | -3% | True | True |
| warfarin_ode_laplace | 2 | exact | 7.55 | 7.36 | -3% | True | True |
| warfarin_ode_laplace | 2 | adaptive | 4.02 | 3.80 | -6% | True | True |

Bit-identical objective trace and fitted model on 81 of 81 fitted case / start / arm combinations.
`generic_ode` cases, `exact` arm: 28.5 s to 27.5 s (-3%) over 4 fits.
`generic_ode` cases, `adaptive` arm: 16.2 s to 15.3 s (-5%) over 4 fits.

| case | optimizer | iterations | trace, model, counts bit-equal | median s before | after | change |
|---|---|---|---|---|---|---|
| warfarin_ode_laplace | lbfgs | 39 | True | 3.25 | 3.12 | -3.9% |
| warfarin_ode_laplace | rtr | 28 | True | 5.24 | 5.15 | -1.8% |
| mm_oral_ode | lbfgs | 42 | True | 9.13 | 8.65 | -5.3% |
| mm_oral_ode | rtr | 21 | True | 7.8 | 7.51 | -3.8% |
<!-- jet-rhs:end -->

The width-1 pass is the fallback for a direction that is not a unit vector, which stage 4 made rare, so its speedup is not what moves the fits.
The plan's bar was at least 3% of wall on the `adaptive` arm of both cases or on default `rtr`.

### 6.8 Measured negatives

**A quasi-Newton conditional-mode search** (`experiments/mode_search_quasi_newton.patch`, not in the tree; `MANTRA_EXPERIMENT_QN_MODE=1` on the
full-dimension `DampedNewton` search; `validation/scripts/generic_ode_qn_mode.py`) copies FeRx's inner search: one exact gradient and Hessian at
the warm seed, then first-order gradients with a BFGS inverse update (same Armijo search and noise-floor step), and the exact Hessian once at the
end. Same optimum where the fit converges; slower everywhere:

<!-- qn:start -->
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
<!-- qn:end -->

* Warm-started Newton is already short: it needs about two iterations per search. The many second-order solves per subject per iteration are many
  searches per outer iteration (line search trials, gradient and Hessian evaluations), not many iterations per search. With a good seed the exact
  Hessian is needed at the start and the end anyway, so the quasi-Newton search removes few second-order solves and adds first-order and value-only
  ones.
* The first-order solve was the legacy path and cost more than a second-order one at the time (diffsol's native sensitivity closure, which built a
  `BTreeMap` of state values on every call), whereas the second-order path was the tape jet with the slot plans and buffer reuse of #254; stage 3
  of section 6.2 later batched it. The attribution was an inference from timings.
* With the default `bdf` first order the gradients are poor: the search needs several times more iterations per search and `lbfgs` has more
  unconverged searches. On `mm_oral_ode` the outer `rtr` fit does not converge although every mode search converges; why the outer path changes
  was not diagnosed.
* Break-even: the second-order solves saved must pay for the added first-order and value-only solves, so a first-order solve would have to cost
  under a quarter of a second-order one; a rough estimate, not a measurement. Likely a loss at 2-3 etas even with a fast first-order path.
* Not run: the mode-level oracle (`generic_ode_mode_accuracy.py`) on the quasi-Newton modes, and `lbfgs` with a non-`bdf` first-order stepper (the
  checkpointed adjoint requires `bdf` at first order).

**Gate B, a finite-difference third-order term.** In the exact closure the log-determinant gradient is `0.5 tr(H^-1 dH/dtheta_c)` with
`dH/dtheta_c = d3[eta,eta,theta_c] + sum_m d3[eta,eta,eta_m] x_mc`, where `x = d eta_hat / d theta` comes from the second-order pass. That is the
derivative of the eta-Hessian `H` along `(e_c, x_c)`, so it can be had from eta-only second-order solves at `(eta_hat +- h x_c, theta_c +- h)`
instead of the Gradient-graded third-order jet. `fd_third_order_bench` (`crates/mantra-api/examples`) does it at every subject's converged mode at
the benchmark start point (one thread, best of 5), for every free fixed and residual coordinate, with plan rebuilds counted in the time
(`reports/fd_third_order_<case>.json`, script `generic_ode_fd_third_order_256.py`):

![fd third order](fd_third_order_256.png)

<!-- fd:start -->
| case | subjects | free theta | jet ms/subject | eta-only 2nd-order solve ms | central FD | central, solves only | forward FD | forward, solves only | exact directional jets |
|---|---|---|---|---|---|---|---|---|---|
| warfarin_ode_laplace | 10 | 4 | 3.09 | 0.41 | 1.31 | 1.09 | 0.65 | 0.54 | 2.74 |
| mm_oral_ode | 20 | 5 | 2.94 | 0.30 | 1.32 | 1.01 | 0.65 | 0.51 | 2.99 |

**Error of the finite-difference log-determinant gradient against the exact jet (at each subject's mode, benchmark start point)**

| case | step h | central: worst subject abs | central: population error / closure gradient norm | forward: worst subject abs | forward: population error / closure gradient norm |
|---|---|---|---|---|---|
| warfarin_ode_laplace | 0.01 | 1.99e-04 | 2.00e-05 | 2.97e-02 | 2.98e-03 |
| warfarin_ode_laplace | 0.001 | 2.14e-06 | 2.07e-07 | 2.99e-03 | 3.00e-04 |
| warfarin_ode_laplace | 0.0001 | 1.67e-07 | 8.82e-09 | 2.99e-04 | 3.00e-05 |
| warfarin_ode_laplace | 1e-05 | 1.47e-07 | 6.83e-09 | 2.98e-05 | 3.00e-06 |
| warfarin_ode_laplace | 1e-06 | 1.51e-07 | 6.86e-09 | 2.97e-06 | 2.94e-07 |
| warfarin_ode_laplace | 1e-07 | 1.77e-07 | 7.51e-09 | 3.77e-07 | 2.44e-08 |
| warfarin_ode_laplace | 1e-08 | 1.08e-06 | 1.65e-08 | 2.08e-06 | 6.98e-08 |
| mm_oral_ode | 0.01 | 8.63e-04 | 1.07e-06 | 9.83e-02 | 1.52e-04 |
| mm_oral_ode | 0.001 | 9.59e-06 | 1.78e-08 | 9.77e-03 | 1.53e-05 |
| mm_oral_ode | 0.0001 | 8.29e-06 | 1.34e-08 | 9.76e-04 | 1.52e-06 |
| mm_oral_ode | 1e-05 | 8.28e-06 | 1.34e-08 | 9.78e-05 | 1.51e-07 |
| mm_oral_ode | 1e-06 | 8.28e-06 | 1.34e-08 | 9.98e-06 | 1.85e-08 |
| mm_oral_ode | 1e-07 | 8.31e-06 | 1.34e-08 | 8.11e-06 | 1.27e-08 |
| mm_oral_ode | 1e-08 | 7.35e-06 | 1.31e-08 | 7.17e-06 | 8.79e-09 |

Narrow directional slots against the full jet's contracted slots: worst relative difference 1.4e-07.
<!-- fd:end -->

* **Accuracy is not the obstacle.** The central difference matches the exact jet's log-determinant gradient to the solver-tolerance floor over
  the step range of the error table (flat in `h` below that, so not finite-difference noise), about four orders of magnitude below the ~1e-4
  relative noise that FeRx's documented finite difference carries.
* **Cost is.** One eta-only second-order solve is far cheaper than the jet, but a central difference over the free coordinates costs about as
  much as the jet before any plan rebuild, and the best variant (a forward difference with the rebuilds engineered away, an engine entry that
  shifts the fixed-effect seeds instead of recompiling the plan, not built) would sit at about half the jet's cost: at the plan's bar of 0.5x, on
  the edge of its accuracy floor.
* **The exact directional alternative is worse.** A jet over `[t; eps_1..eps_q]` seeded with the direction `(e_c, x_c)`
  (`experiments/gate_b_directional_jet.patch`, applies to `a6087aa2`: `seed_joint_third_order_narrow_direction`, an engine wrapper, and
  `directional_jet_price_bench`) carries `dH/dtheta_c` in its `(eps_k, eps_l, t)` slots and agrees with the full jet's contracted slots to the
  solver tolerance, but needs one solve per free coordinate and costs about three times the one shared jet (the directional column of the cost
  table). A third-order jet's cost is dominated by the solve itself and not by its derivative-slot count, so an exact approach cannot beat the
  shared jet by narrowing it. Why a second-order solve is so much cheaper than a third-order one is not measured; the second-order path uses the
  `Auto` stepper while the higher-order path stays on `bdf`, which may be most of it.
* **Verdict (no production change).** What a finite-difference third-order term can save is the jet's share of an `rtr` fit's wall time times at
  most about a half (forward difference, rebuilds avoided), and that share is the higher-order solves' share of the `adaptive` arm only before its
  switch and not at all in the exact arm (an upper bound, not measured as a fit), for a gradient that is no longer the exact one, a new engine
  entry and an explicit-rejection matrix. That is below the bar the plan set (at least 5% wall for a landing, a time at most 0.5x the jet), so
  nothing was built beyond the measurement. No fit was run with a finite-difference gradient; `lbfgs` + adjoint was not measured; the bench ran at
  the benchmark start point only.

**The early hypotheses (#253).** The initial ranking found, on warfarin at the original code: value-only solves most of the solves and a minor
share of time; the 290 higher-order solves over half of wall time, with `leibniz_sum` index arithmetic most of that; a looser tolerance and a
looser derivative error norm each only helping once (`H3`, `H6`); a different stepper never helping speed (`H5`; accuracy is #251's
question). Those profiles are of code since changed; see History.

## 7. Decisions and what is open

* Landed by default: the noise-floor line search and stop (inner and outer), the `auto` gradient backend, `SecondOrderDual` flat storage, the
  tolerance as a policy field (defaults unchanged), slot plans and buffer reuse, product and jet reuse in `rtr` + adjoint, the bit-identical
  interpreter stages, the dense-Jacobian first-order products (gate E), and the derivative-slot factor of 100 (gate C).
* Landed opt-in: `--rtr-curvature adaptive` and `--eta-predictor accepted-step`, production-supported and documented in
  `docs/architecture.md`; their cost (not bit-identical to the defaults, a few analytic-kernel convergence changes) is a per-model choice, not a
  default. The FeRx comparison harness (`validation/scripts/bench_optimizers.py`) has an independent MANTRA row, `rtr@adaptive+predictor`, run on
  the ODE cases only. `bindings/r` exposes neither field; that is an R-parity item for the binding repo.
* Measured and not built: a quasi-Newton mode search, a finite-difference third-order term, an exact directional jet, `compose_scalar_owned`,
  the eta-zero metric first-order solve (a different linearization point, so nothing to reuse), a looser default tolerance.
* Hand-off to issue #23: remeasure the FeRx rows with the new arm, and add a parallel-efficiency comparison (speedup and efficiency of MANTRA and
  FeRx at 1, an intermediate and the physical-core thread count on the same cases, per-subject work imbalance, and MANTRA's bitwise thread
  invariance). The 1-thread numbers are the baseline for the single-core part.

## Regenerating

`just generic-ode-speed-profile` (a `profiling` binary, samples one fit with macOS `sample(1)`) and `just generic-ode-speed-plots` build the
profiles and plots; `just generic-ode-mode-search BASELINE_BINARY` the noise-floor studies. The #256 studies are the `generic_ode_*_256.py`
scripts named above, each of which writes its `reports/*_tables.md`. All are on demand and none is part of `just validation`.
`python3 validation/scripts/render_generic_ode_speed.py .` renders this page's tables from the committed reports.

## History

Runs and states since superseded; the reports and plots they wrote are kept in `reports/` and the directory.

* 2026-10-02 (`411f1bf9`, `60a68c29`, `fad877ee`, `bfc01fbe`, #253): the ranking of hypotheses on the original code: sampled profile of a
  warfarin fit by solve order and self-time family (`profile_warfarin_ode_laplace.json`, `profile_warfarin_ode_laplace.png`), the higher-order
  solve's inclusive split and the `leibniz_sum` self-time attribution, `H1` a static `binomial` table (`binomial_table_experiment.json`), `H2` the
  width sweep (`higher_order_width_sweep.json`, `higher_order_width.png`: cost per step grew superlinearly in jet width, and the
  `hessian_vector` grading lost once its `d` solves were counted), `H3` a value-only error norm (`h3_value_only_error_norm.json`: faster per
  iteration, more iterations, no net gain), `H5` the stepper policy (`stepper_policy_warfarin_ode_laplace.json`, `stepper_policy.png`: `bdf`
  everywhere fastest) and `H6` a tolerance sweep (`tolerance_sweep_warfarin_ode_laplace.json`, `tolerance_sweep.png`: loosening past 1e-6 broke the
  fit, before the noise-aware mode search); superseded by the gap table and profiles in sections 1 and 6.
* 2026-10-02 (`995574e7`, #253): the first finding, that the conditional-mode line search spent most of its solves failing at the ODE noise floor,
  from a trace of every line search in the first eight `lbfgs` iterations from an experiment patch (`experiments/mode_search_noise_step.patch`, not
  in the tree): a large share of the searches failed all 20 halvings at a predicted decrease far below the objective's resolution; two
  simpler variants (stop at the first failed search, declare convergence at the stall) left the outer `lbfgs` struggling. The patch's runs
  (`mode_search_<case>.json`, `mode_search_warfarin_ode_laplace_mimalloc.json`, `mode_search_tolerance_warfarin_ode_laplace.json`) are the source of
  the stage 1 claims; superseded by the landed code of section 2. A throwaway swap of the global allocator for `mimalloc` (bitwise-identical
  objectives and solve counts) gave a further speedup on the experiment's arms and prompted the flat storage below (`bf9b93b2`).
* 2026-10-02 (`532628e4`, #253 stage 3): `SecondOrderDual::hessian` stored as `FlatSquare` (`mantra-model/src/flat_square.rs`), one row-major buffer
  whose `Index<usize>` returns a row slice, instead of a `Vec<Vec<f64>>` (`n + 1` allocations per tape operation); boundary types that expose
  `Vec<Vec<f64>>` convert once with `to_rows()`. Objectives and solve counts bit-for-bit identical, so a pure storage change
  (`noise_floor_flat_warfarin_ode_laplace.json`, `profile_warfarin_ode_laplace_lbfgs_adjoint_flat.json`); superseded by sections 5 and 6.2.
* 2026-10-03 (`41fcddee`, `50c478ba`, #256 section 5.1-5.4): the gap to FeRx measured under instrumentation, a looser derivative tolerance
  through an environment variable (`derivative_atol_<case>.json`, `derivative_atol_256.png`), the phase timers for the "fixed per-fit cost" and the
  post-#254 self-time families (`profile_*_post256_*.json`); superseded by gate C's landed factor (section 6.4) and the profile in section 1.
  The phase timers (`experiments/fixed_cost_phase_timers.patch`, read from a fit's output, no report) showed the "fixed per-fit cost" of
  `bench_optimizers.py` to be mostly one iteration's work: `finalize_result` and the CLI added little and nothing there was worth trimming.
* 2026-10-03 (`561a4643`, #256 stage 2c): the order-1 and order-2 product unrolling (`product_order1` / `product_order2`) did not pay in its own
  before/after fit run (fits moved by -0.2% to -2.0%; no report) and was kept for being shorter than the loop.
* 2026-10-03 (`a6087aa2`, #256): a start-point scope for `rtr`'s verified modes (the modes of `initial` used at the start, where the closure's model
  is one ulp off the file's) saved a little more but moved the whole trajectory (most pairs no longer bit-equal, some hard cases ended elsewhere),
  the iterate's sensitivity to a one-ulp change in its start rather than an error; removed, with no report.
* 2026-10-03 (`3d8a5a39`, `b59e8fb1`, `30d15b77`, `6e3be3fe`, #256 stages 1 to 3): per-stage self-time family tables before and after each
  change (`profile_*_stage<N>_256_*.json`, `stage<N>_256_tables.md`); superseded by the stage record of section 6.2 and the profile of section 1.
* 2026-10-04 (`3971cf9b`, #256): close-out gates for the opt-in policies: `just schemas-check` (no drift), `just check-heavy` (release, exit 0),
  and `just validation` (exit 0, every verifier passed; it regenerated tracked files that were not committed); a thread-invariance check of
  `rtr --rtr-curvature adaptive --eta-predictor accepted-step` at 1 and 4 threads on both cases (no differing non-timing value in the fit report)
  and a harness smoke of the new FeRx row; console output of those gates, no report.
* The per-run profile figures (`profile_*.png`, `*_stage<N>_256.png`) in this directory are plots of the runs above and of the profiles in
  `reports/profile_*.json`; each is a snapshot of the code at its stage.
