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

On demand: `just on-demand laplace-fit-cost` (it builds each stage, about fifteen minutes a stage).

<!-- provenance:start -->
<!-- provenance:end -->

## Stages

<!-- stages:start -->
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

## Cost by arm

Median wall time of a whole fit (process start, compilation, fit, writing the result), the first
and last stages; "ms per iteration" is the last stage's wall time over its iterations, fixed cost
included.

<!-- cost:start -->
<!-- cost:end -->

![Wall time per fit by stage](assets/laplace_fit_cost.png)

## Fixed cost

An `lbfgs` fit capped at one iteration: process start, compiling the package, one iteration, the
closing evaluations (two starts per subject, the conditional-Hessian audit), the diagnostics and
writing the result.

<!-- fixed:start -->
<!-- fixed:end -->

## Same results

<!-- bits:start -->
<!-- bits:end -->

## Reading

<!-- reading:start -->
<!-- reading:end -->

`verify_laplace_fit_cost.py` asserts each claim above that the report can show: every arm converged
at every stage, no arm is slower at the last stage than at the baseline by more than 10%, writing a
point once makes every closed-form case's `lbfgs` fit faster, the tangent-free value pass makes
`warfarin_ode_laplace` faster on its own backend under every optimizer, and the conventional step
reaches `rtr`'s objective within `1e-6` nats on every case.
