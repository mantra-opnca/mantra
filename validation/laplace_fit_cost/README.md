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
<!-- cost:end -->

![Wall time per fit by stage](assets/laplace_fit_cost.png)

## Declared realizations at the last stage

Median wall time of a whole fit, its speed-up over the last stage's default arm and its iterations;
the last column is the largest difference from the default arm's objective among the realizations
that ran.

<!-- declared:start -->
<!-- declared:end -->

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
