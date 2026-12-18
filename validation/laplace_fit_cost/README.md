# The cost of a LaplaceContinuous fit on the FeRx cases (issue #434)

Issue #434 asked where a MANTRA `LaplaceContinuous` fit spends its time on the six cases of the
FeRx comparison ([`validation/ferx`](../ferx)), where MANTRA took about half FeRx's outer
iterations and lost by 4x to 120x on cost per iteration. This layer times the fit stage by stage,
single-threaded, on the cases' own start (each case's first point), with the comparable optimizers
paired: MANTRA's `lbfgs` with FeRx's `nlopt_lbfgs`, `bfgs` with `bfgs`, and `rtr` and `rtr`'s
conventional step (issue #413) beside them. FeRx's `trust_region` has no row: it refuses the Laplace
objective by name (`E_OPTIMIZER_AGQ`: its gradient is the FOCE closed form).

Each stage's commit is checked out under `target/`, its `mantra` binary built there, and every
stage runs the same command lines in one sitting. The stages change the cost of a fit and never its
result, so every stage must write every arm's fit with the same bytes; the renderer fails otherwise.

At the last stage the declared realizations of issue #434 run beside the default: the factored joint
pass (`--joint-pass factored`), under which `auto` gives `lbfgs` and `bfgs` the adjoint gradient
contracted in the individual values, the same pass with the full closure held, and the adjoint on
the direct pass. They are not the default's bits, so they stand outside the same-bytes gate and are
compared with the last stage's default arm by objective.

On demand: `just on-demand laplace-fit-cost` (it builds each stage; about two hours for seven).

<!-- provenance:start -->
Run at `44546af7`, every stage on 1 thread in one sitting on arm64 Darwin (load average 4.20 at the start). FeRx's rows are `validation/ferx/reports/optimizer_benchmark.json`.
<!-- provenance:end -->

## Stages

<!-- stages:start -->
| stage | commit | change |
|---|---|---|
| baseline | `8648ee83` | before issue #434 (#425's kernel programs merged, #433 and #435 landed) |
| one write per point | `03d3b0ce` | a fit's trial point written once (`with_free_population_values`, issue #304's path) where each block's setter compiled the package again |
| value pass with no tangent | `c5510aa8` | the matrix-exponential value pass seeded at no tangent width, where it carried and discarded a first-order tangent |
| planned offsets | `e46df69d` | an embedded jet copied by a cached offset plan, a log-determinant's latent third order read once, and mammillary amounts stepped without a copy per term |
| infusion convolution left unformed | `4708e120` | a mammillary step's infusion convolution left unformed where no input runs and a bound on its operands shows it finite |
| warm searches answered, slot values | `c1d70088` | a warm mode search that would stop at once answered from its stored gradient, a mode search's individual values read from slots on a fixed-width carrier, retained indices cached by grading |
| value pass from slots | `070d0de6` | a trial's value pass reads its individual values from slots, Omega's second inverse derivatives formed on first read, the moving basis's mixed entries read through a dense offset map |
| exponential on flat matrices | `8cad6397` | the matrix exponential's value pass on a stack carrier, its operands held in flat matrices and its exponentials memoized within a solve; the factored pass extended to generic_ode (declared) |
| doubled intervals squared | `ba0e7920` | an interval twice a remembered one (its scaling power one more) takes the remembered exponential squared, and the stack carriers answer the exact-zero test without forming a vector |
<!-- stages:end -->

## Where a fit went (hand profiles at the baseline)

Sampled with macOS `sample` on the release binary, the process held at its start on a FIFO progress
file so that a fit of a few tens of milliseconds is sampled whole; the per-case attribution is on
issue #434. In short:

- **Every trial point compiled the package three times.** `mantra_fit::chart::apply_coordinates`
  wrote fixed effects, residual parameters and Omega through three setters, each a full
  compilation of the model. The posterior samplers had already stopped doing so (issue #304,
  `ExecutableModelPlan::with_free_population_values`, held equal to the recompiled plan on every
  fixture); the fitters now take the same one write. Under `lbfgs` this was about a fifth of a fit
  on `warfarin_laplace` and an eighth on `two_cpt_iv`.
- **The affine `generic_ode`'s value pass carried a tangent it discarded.** On its own backend,
  the matrix exponential, the mode searches' value pass seeded every parameter and effect with a
  first-order tangent and threw it away, about half of an `lbfgs` fit on `warfarin_ode_laplace`.
  It now runs at no tangent width (`ExecutableModelPlan::seed_value`), whose value parts are the
  same bits.
- **What is left is the exact gradient.** An `lbfgs` iteration is about 1.6 objectives and one
  gradient, and the gradient is the Laplace closure at third order (issue #425's gradient read
  alone): about 70% of a `two_cpt_iv` fit, in the generic higher-order carrier. The kernel JIT does
  not reach it in a fit this short: compiling `two_cpt_iv`'s three step programs took 0.86 s, four
  times the fit. The implicit adjoint, a declared alternative, costs the same or more here.
- **`rtr`'s iteration is a fourth-order closure.** Its Hessian is the fit's metric, so each
  iteration pays for the fourth-order jet; the conventional step needs about half the iterations.
- **Warm starts hold.** A subject's mode search takes 2.9 Newton steps per evaluation on average
  in a warfarin fit (`--solver-telemetry`).

## Where the later stages went (hand profiles)

- **The mammillary step.** A per-subject probe at the mode put 90% of a third-order joint pass on
  `two_cpt_iv` in the kernel, a large share of it forming an infusion convolution on steps where no
  infusion runs (leaving it unformed took a hand-timed `lbfgs` fit from 177 to 126 ms). It is now
  left unformed where a bound on its operands shows it finite.
- **The joint coordinate is the cost.** The kernel carried every amount at the joint width
  `[fixed; residual; eta]`, where every record reads it only through the kernel's few individual
  values and the residual parameters. The declared factored pass runs the kernel over those values
  on a fixed-width stack jet and composes once per subject; it is not the default's bits, so the
  owner decides whether it becomes the default from this page.
- **Mode searches were the rest.** With the factored pass, the trial evaluations were 45% of an
  `lbfgs` fit on `two_cpt_iv`: about half of that the mode searches' eta pass on the mammillary
  kernel, about a tenth walking each individual-value expression by name. The landed stages read
  those values from slots and answer a warm search that would stop at once from its stored
  gradient.
- **The adjoint adds what the closure composes and drops.** The full closure composes the subject's
  third-order joint jet and contracts it; the adjoint contracts it in the individual values instead,
  which the factored pass makes cheap, and `auto` takes it there for the gradient-only optimizers.

## Cost by arm

Median wall time of a whole fit (process start, compilation, fit, writing the result), the first
and last stages; "ms per iteration" is the last stage's wall time over its iterations, fixed cost
included.

<!-- cost:start -->
| case | optimizer | baseline: ms | doubled intervals squared: ms | speed-up | iterations | ms per iteration | objective / gradient / metric evaluations | FeRx ms | MANTRA / FeRx |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_cpt_iv_bolus` | `lbfgs` | 42.7 | 23.7 | 1.80x | 23 | 1.03 | 33 / 23 / 0 | 24.6 (`nlopt_lbfgs`, 31 it) | 0.96 |
| `one_cpt_iv_bolus` | `bfgs` | 38.6 | 22.3 | 1.73x | 22 | 1.02 | 24 / 22 / 0 | 21.9 (`bfgs`, 31 it) | 1.02 |
| `one_cpt_iv_bolus` | `rtr` | 54.1 | 36.6 | 1.48x | 20 | 1.83 | 21 / 19 / 19 |  |  |
| `one_cpt_iv_bolus` | `rtr conventional` | 37.8 | 26.8 | 1.41x | 11 | 2.43 | 12 / 11 / 11 |  |  |
| `warfarin_laplace` | `lbfgs` | 107.9 | 58.0 | 1.86x | 39 | 1.49 | 63 / 39 / 0 | 41.3 (`nlopt_lbfgs`, 47 it) | 1.40 |
| `warfarin_laplace` | `bfgs` | 101.7 | 56.6 | 1.80x | 41 | 1.38 | 44 / 41 / 0 | 41.5 (`bfgs`, 47 it) | 1.36 |
| `warfarin_laplace` | `rtr` | 192.3 | 131.8 | 1.46x | 28 | 4.71 | 29 / 29 / 29 |  |  |
| `warfarin_laplace` | `rtr conventional` | 91.8 | 65.2 | 1.41x | 12 | 5.44 | 13 / 12 / 12 |  |  |
| `warfarin_block_omega_laplace` | `lbfgs` | 98.3 | 53.1 | 1.85x | 35 | 1.52 | 55 / 35 / 0 | 40.8 (`nlopt_lbfgs`, 50 it) | 1.30 |
| `warfarin_block_omega_laplace` | `bfgs` | 113.1 | 62.1 | 1.82x | 48 | 1.29 | 50 / 48 / 0 | 40.8 (`bfgs`, 50 it) | 1.52 |
| `warfarin_block_omega_laplace` | `rtr` | 186.6 | 128.2 | 1.46x | 28 | 4.58 | 29 / 28 / 28 |  |  |
| `warfarin_block_omega_laplace` | `rtr conventional` | 79.7 | 56.8 | 1.40x | 11 | 5.16 | 12 / 10 / 10 |  |  |
| `two_cpt_iv` | `lbfgs` | 202.8 | 107.8 | 1.88x | 21 | 5.13 | 30 / 21 / 0 | 66.9 (`nlopt_lbfgs`, 46 it) | 1.61 |
| `two_cpt_iv` | `bfgs` | 181.7 | 97.9 | 1.86x | 19 | 5.15 | 21 / 19 / 0 | 65.9 (`bfgs`, 46 it) | 1.49 |
| `two_cpt_iv` | `rtr` | 750.8 | 421.8 | 1.78x | 20 | 21.09 | 21 / 21 / 21 |  |  |
| `two_cpt_iv` | `rtr conventional` | 375.2 | 216.9 | 1.73x | 10 | 21.69 | 11 / 10 / 10 |  |  |
| `warfarin_ode_laplace` | `lbfgs` | 752.7 | 144.9 | 5.20x | 39 | 3.71 | 63 / 39 / 0 | 76.2 (`nlopt_lbfgs`, 47 it) | 1.90 |
| `warfarin_ode_laplace` | `bfgs` | 688.7 | 139.9 | 4.92x | 41 | 3.41 | 44 / 41 / 0 | 68.6 (`bfgs`, 47 it) | 2.04 |
| `warfarin_ode_laplace` | `rtr` | 955.2 | 264.4 | 3.61x | 28 | 9.44 | 29 / 29 / 29 |  |  |
| `warfarin_ode_laplace` | `rtr conventional` | 500.0 | 126.7 | 3.95x | 12 | 10.56 | 13 / 12 / 12 |  |  |
| `warfarin_ode_laplace` (integrator) | `lbfgs` | 1420.4 | 1296.8 | 1.10x | 33 | 39.30 | 39 / 33 / 0 |  |  |
| `warfarin_ode_laplace` (integrator) | `bfgs` | 1601.8 | 1450.5 | 1.10x | 41 | 35.38 | 44 / 41 / 0 |  |  |
| `warfarin_ode_laplace` (integrator) | `rtr` | 3472.4 | 3408.9 | 1.02x | 28 | 121.75 | 29 / 29 / 29 |  |  |
| `warfarin_ode_laplace` (integrator) | `rtr conventional` | 1657.3 | 1627.6 | 1.02x | 12 | 135.64 | 13 / 12 / 12 |  |  |
| `mm_oral_ode` | `lbfgs` | 3276.8 | 3029.8 | 1.08x | 47 | 64.46 | 61 / 47 / 0 | 1630.1 (`nlopt_lbfgs`, 39 it) | 1.86 |
| `mm_oral_ode` | `bfgs` | 3247.3 | 3003.0 | 1.08x | 49 | 61.28 | 53 / 49 / 0 | 1615.2 (`bfgs`, 39 it) | 1.86 |
| `mm_oral_ode` | `rtr` | 4042.2 | 3994.9 | 1.01x | 21 | 190.23 | 22 / 22 / 22 |  |  |
| `mm_oral_ode` | `rtr conventional` | 1795.7 | 1772.9 | 1.01x | 8 | 221.62 | 9 / 8 / 8 |  |  |
<!-- cost:end -->

![Wall time per fit by stage](assets/laplace_fit_cost.png)

## Declared realizations at the last stage

Median wall time of a whole fit, its speed-up over the last stage's default arm and its iterations;
the last column is the largest difference from the default arm's objective among the realizations
that ran.

<!-- declared:start -->
| case | optimizer | doubled intervals squared: default ms | factored: ms | factored closure: ms | adjoint: ms | tsit45_jet: ms | factored tsit45_jet: ms | factored tsit45_jet predictor: ms | factored tsit45_jet adaptive predictor: ms | largest objective difference (nats) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_cpt_iv_bolus` | `lbfgs` | 23.7 (23 it) | 17.2 (1.38x, 23 it) | 18.2 (1.30x, 23 it) | 22.0 (1.08x, 23 it) |  |  |  |  | 4.3e-14 |
| `one_cpt_iv_bolus` | `bfgs` | 22.3 (22 it) | 15.9 (1.40x, 22 it) | 17.2 (1.30x, 22 it) | 20.5 (1.09x, 22 it) |  |  |  |  | 2.8e-14 |
| `one_cpt_iv_bolus` | `rtr` | 36.6 (20 it) | 28.8 (1.27x, 20 it) |  |  |  |  |  |  | 1.4e-14 |
| `one_cpt_iv_bolus` | `rtr conventional` | 26.8 (11 it) | 21.3 (1.26x, 11 it) |  |  |  |  |  |  | 2.8e-14 |
| `warfarin_laplace` | `lbfgs` | 58.0 (39 it) | 32.6 (1.78x, 39 it) | 36.7 (1.58x, 39 it) | 53.4 (1.09x, 39 it) |  |  |  |  | 9.9e-14 |
| `warfarin_laplace` | `bfgs` | 56.6 (41 it) | 30.1 (1.88x, 41 it) | 34.1 (1.66x, 41 it) | 51.7 (1.10x, 41 it) |  |  |  |  | 1.2e-13 |
| `warfarin_laplace` | `rtr` | 131.8 (28 it) | 73.7 (1.79x, 28 it) |  |  |  |  |  |  | 3.6e-14 |
| `warfarin_laplace` | `rtr conventional` | 65.2 (12 it) | 39.5 (1.65x, 12 it) |  |  |  |  |  |  | 7.1e-14 |
| `warfarin_block_omega_laplace` | `lbfgs` | 53.1 (35 it) | 30.2 (1.76x, 35 it) | 33.6 (1.58x, 35 it) | 48.9 (1.09x, 35 it) |  |  |  |  | 1.1e-13 |
| `warfarin_block_omega_laplace` | `bfgs` | 62.1 (48 it) | 32.0 (1.94x, 48 it) | 36.5 (1.70x, 48 it) | 56.8 (1.09x, 48 it) |  |  |  |  | 9.9e-14 |
| `warfarin_block_omega_laplace` | `rtr` | 128.2 (28 it) | 71.5 (1.79x, 28 it) |  |  |  |  |  |  | 1.6e-13 |
| `warfarin_block_omega_laplace` | `rtr conventional` | 56.8 (11 it) | 35.2 (1.61x, 11 it) |  |  |  |  |  |  | 3.6e-14 |
| `two_cpt_iv` | `lbfgs` | 107.8 (21 it) | 49.6 (2.17x, 21 it) | 55.7 (1.94x, 21 it) | 118.6 (0.91x, 21 it) |  |  |  |  | 1.1e-13 |
| `two_cpt_iv` | `bfgs` | 97.9 (19 it) | 45.1 (2.17x, 19 it) | 50.4 (1.94x, 19 it) | 107.1 (0.91x, 19 it) |  |  |  |  | 3.4e-13 |
| `two_cpt_iv` | `rtr` | 421.8 (20 it) | 183.9 (2.29x, 20 it) |  |  |  |  |  |  | 1.1e-13 |
| `two_cpt_iv` | `rtr conventional` | 216.9 (10 it) | 105.0 (2.07x, 10 it) |  |  |  |  |  |  | 1.7e-13 |
| `warfarin_ode_laplace` | `lbfgs` | 144.9 (39 it) | 72.3 (2.00x, 39 it) | 75.1 (1.93x, 39 it) | 171.1 (0.85x, 39 it) |  |  |  |  | 4.3e-12 |
| `warfarin_ode_laplace` | `bfgs` | 139.9 (41 it) | 63.0 (2.22x, 41 it) | 67.1 (2.08x, 41 it) | 167.5 (0.84x, 41 it) |  |  |  |  | 1.4e-12 |
| `warfarin_ode_laplace` | `rtr` | 264.4 (28 it) | 116.2 (2.27x, 28 it) |  |  |  |  |  |  | 5.0e-13 |
| `warfarin_ode_laplace` | `rtr conventional` | 126.7 (12 it) | 65.3 (1.94x, 12 it) |  |  |  |  |  |  | 5.2e-13 |
| `mm_oral_ode` | `lbfgs` | 3029.8 (47 it) | refused | refused | 3046.4 (0.99x, 47 it) | 3090.6 (0.98x, 52 it) | 2749.8 (1.10x, 53 it) |  |  | 9.9e-05 |
| `mm_oral_ode` | `bfgs` | 3003.0 (49 it) | refused | refused | 3025.1 (0.99x, 49 it) | 2974.9 (1.01x, 51 it) | 2588.4 (1.16x, 51 it) |  |  | 6.3e-05 |
| `mm_oral_ode` | `rtr` | 3994.9 (21 it) | refused |  |  | 2740.7 (1.46x, 21 it) | 1693.1 (2.36x, 21 it) |  | 1161.6 (3.44x, 21 it) | 3.5e-06 |
| `mm_oral_ode` | `rtr conventional` | 1772.9 (8 it) | refused |  |  | 1297.3 (1.37x, 8 it) | 891.3 (1.99x, 8 it) | 797.3 (2.22x, 8 it) |  | 3.5e-06 |

Refused by name, before any evaluation: `mm_oral_ode` (Error: unsupported feature: the factored joint pass (--joint-pass factored, issue #434) does not cover this plan: the integrator's higher-order method solves a generic_ode's third- and fourth-order system augmented by every derivative it ).
<!-- declared:end -->

## Fixed cost

An `lbfgs` fit capped at one iteration: process start, compiling the package, one iteration, the
closing evaluations (two starts per subject, the conditional-Hessian audit), the diagnostics and
writing the result.

<!-- fixed:start -->
| case | baseline: ms | one write per point: ms | value pass with no tangent: ms | planned offsets: ms | infusion convolution left unformed: ms | warm searches answered, slot values: ms | value pass from slots: ms | exponential on flat matrices: ms | doubled intervals squared: ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `one_cpt_iv_bolus` | 12.5 | 11.6 | 11.5 | 11.4 | 11.3 | 11.0 | 11.1 | 11.0 | 11.9 |
| `warfarin_laplace` | 16.8 | 14.8 | 14.9 | 14.8 | 14.7 | 14.0 | 13.9 | 13.8 | 14.0 |
| `warfarin_block_omega_laplace` | 16.6 | 15.0 | 14.7 | 14.9 | 14.7 | 13.9 | 13.9 | 14.3 | 14.5 |
| `two_cpt_iv` | 36.8 | 35.3 | 35.6 | 35.2 | 28.0 | 27.2 | 25.9 | 26.2 | 26.4 |
| `warfarin_ode_laplace` | 84.4 | 81.1 | 47.9 | 47.4 | 47.9 | 46.6 | 46.8 | 31.1 | 23.5 |
| `mm_oral_ode` | 431.0 | 426.8 | 427.1 | 424.7 | 425.2 | 428.1 | 422.0 | 422.9 | 423.6 |
<!-- fixed:end -->

## Same results

<!-- bits:start -->
Every stage gives each of the 28 arms the same output bytes (the fit's whole JSON result, hashed), which this page's renderer checks, and every repeat of an arm gave the same bytes as its first run.
<!-- bits:end -->

## Reading

<!-- reading:start -->
On the four closed-form cases the landed stages make an `lbfgs` fit 1.80x to 1.88x faster, and the affine `warfarin_ode_laplace` on its own (matrix-exponential) backend 5.20x. Against FeRx's `nlopt_lbfgs` from the committed benchmark, MANTRA's `lbfgs` now takes 0.96 to 1.90 times FeRx's wall time. The conventional trust-region step takes 1.8 to 2.5 times fewer iterations than `rtr`'s own step on the closed-form cases, at the same result.

On the integrated `mm_oral_ode`, where the factored pass refuses the default integrator by name, the declared `tsit45_jet` stepper at every derivative order (steps read from the state alone, so every order takes the value pass's steps) is covered, and with the factored pass it gives `lbfgs` 2750 ms (53 iterations, 1.69 times FeRx), `bfgs` 2588 ms (51 iterations, 1.59 times FeRx), `rtr` 1693 ms (21 iterations, 1.04 times FeRx), `rtr conventional` 891 ms (8 iterations, 0.55 times FeRx), against FeRx's `nlopt_lbfgs` at 1630 ms (39 iterations). These are fits of another solve of the same ODE, not the default's bits; the table above gives each one's objective difference. With the declared eta predictor as well, `rtr` (`factored tsit45_jet adaptive predictor`) takes 1162 ms (0.71 times FeRx), `rtr conventional` (`factored tsit45_jet predictor`) takes 797 ms (0.49 times FeRx).

On the affine `warfarin_ode_laplace`, on its own (matrix-exponential) backend under the factored pass, `lbfgs` takes 72.3 ms against FeRx's `nlopt_lbfgs` 76.2 ms, `bfgs` takes 63.0 ms against FeRx's `bfgs` 68.6 ms.

Under the declared factored joint pass, a realization whose derivatives are the default's to rounding and whose fits are not its bits, an `lbfgs` fit on the closed-form cases is 1.38x to 2.17x faster than the last stage's default and an `rtr` fit 1.27x to 2.29x. Within it the adjoint gradient, which `auto` takes there, makes `lbfgs` 1.06x to 1.13x faster than the factored closure. Factored `lbfgs` takes 0.70 to 0.79 times FeRx's `nlopt_lbfgs` wall time.
<!-- reading:end -->

`verify_laplace_fit_cost.py` asserts each claim above that the report can show: every arm converged
at every stage, no arm is slower at the last stage than at the baseline by more than 10%, writing a
point once makes every closed-form case's `lbfgs` fit faster, the tangent-free value pass makes
`warfarin_ode_laplace` faster on its own backend under every optimizer, and the conventional step
reaches `rtr`'s objective within `1e-6` nats on every case.

<!-- evidence-tier: full -->
